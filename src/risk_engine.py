import time
import supervision as sv
from enum import Enum

class RiskLevel(Enum):
    SAFE = 0
    WARNING = 1
    DANGER = 2

class RiskMonitor:
    def __init__(self, time_to_warning=3.0, time_to_danger=5.0):
        # More lenient tracker settings for better tracking
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.4,  # Lower threshold
            lost_track_buffer=60,  # Keep tracks longer
            minimum_matching_threshold=0.8,  # IoU threshold
            frame_rate=30
        )
        self.time_to_warning = time_to_warning
        self.time_to_danger = time_to_danger
        
        # Dictionary to store state: {tracker_id: {'entry_time': float, 'zone_name': str, 'risk': RiskLevel}}
        self.object_states = {}

    def update(self, detections, zones):
        """
        detections: sv.Detections object
        zones: List of DangerZone objects
        """
        # 1. Update Tracker
        detections = self.tracker.update_with_detections(detections)
        
        current_frame_ids = []
        if detections.tracker_id is not None:
             current_frame_ids = detections.tracker_id.tolist()

        # 2. Check Zones
        # active_risks maps tracker_id -> RiskLevel
        active_risks = {}
        
        for i, tracker_id in enumerate(current_frame_ids):
            # Check if this object is in any zone
            in_any_zone = False
            
            # Create a single detection object for checking
            # We can't easily slice detections to a single item and keep it as Detections object for zone.trigger
            # So we check the whole batch against zones, then look up by index.
            # But zone.trigger takes all detections.
            
            current_risk = RiskLevel.SAFE
            
            for zone in zones:
                # This is a bit inefficient to run trigger for all zones for all objects every time 
                # but fine for MVP
                mask = zone.trigger(detections)
                is_in_zone = mask[i]
                
                if is_in_zone:
                    in_any_zone = True
                    now = time.time()
                    
                    if tracker_id not in self.object_states:
                        # New entry
                        self.object_states[tracker_id] = {
                            'entry_time': now,
                            'zone_name': zone.name,
                            'risk': RiskLevel.SAFE
                        }
                    else:
                        # Existing, check duration
                        state = self.object_states[tracker_id]
                        # If switched zones, reset time (optional choice, but safe for now)
                        if state['zone_name'] != zone.name:
                             state['entry_time'] = now
                             state['zone_name'] = zone.name
                        
                        duration = now - state['entry_time']
                        
                        if duration >= self.time_to_danger:
                            current_risk = RiskLevel.DANGER
                        elif duration >= self.time_to_warning:
                            current_risk = RiskLevel.WARNING
                        else:
                            current_risk = RiskLevel.SAFE
                            
                        state['risk'] = current_risk
                    
                    # We prioritize the highest risk if overlapping zones (not common but possible)
                    # For MVP, just take the first one or the highest
                    active_risks[tracker_id] = current_risk
                    break # Stop checking other zones for this person
            
            if not in_any_zone:
                # Remove from state if not in any zone
                if tracker_id in self.object_states:
                    del self.object_states[tracker_id]

        # Cleanup: Remove IDs that are no longer tracked
        # (Already handled partially by 'not in any zone', but if track is lost, ByteTrack handles it. 
        # We should also clean up object_states for IDs not in current_frame_ids to prevent memory leak)
        known_ids = list(self.object_states.keys())
        for tid in known_ids:
            if tid not in current_frame_ids:
                del self.object_states[tid]

        return detections, active_risks
