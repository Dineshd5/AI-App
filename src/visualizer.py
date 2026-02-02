import cv2
import supervision as sv
from src.risk_engine import RiskLevel

class Visualizer:
    def __init__(self):
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        # manual drawing used instead of PolygonZoneAnnotator

    def draw(self, frame, detections, zones, risks, no_helmet_indices=[]):
        """
        frame: The image
        detections: sv.Detections
        zones: List of DangerZone
        risks: Dictionary {tracker_id: RiskLevel}
        no_helmet_indices: List of detection indices for riders without helmets
        """
        
        # 1. Draw Zones
        for zone in zones:
            # We construct a temporary zone annotator or just draw lines
            # SV's PolygonZoneAnnotator is tied to a specific zone instance
            # Simplified: Use cv2.polylines
            cv2.polylines(frame, [zone.polygon], True, (0, 255, 0), 2)
            
            # Label the zone
            # center = np.mean(zone.polygon, axis=0).astype(int)
            # cv2.putText(frame, zone.name, tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if len(detections) == 0:
            return frame

        # 2. Prepare labels and colors
        labels = []
        # SV detection colors are usually automatic, but we want to override based on Risk
        
        # We can't easily override color per box in BoxAnnotator in older SV versions without a custom ColorPalette.
        # But we can create separate detections groups for each risk level if we want distinct colors.
        # Or just add the risk to the label.
        
        for i in range(len(detections)):
            tracker_id = detections.tracker_id[i] if detections.tracker_id is not None else -1
            class_id = detections.class_id[i]
            
            risk = risks.get(tracker_id, RiskLevel.SAFE)
            
            risk_text = ""
            if risk == RiskLevel.WARNING:
                risk_text = "WARNING!"
            elif risk == RiskLevel.DANGER:
                risk_text = "DANGER!!"
            
            # Check for helmet violation
            helmet_text = ""
            if i in no_helmet_indices:
                helmet_text = " NO HELMET!"
            
            # Get class name
            class_names = {0: "Person", 1: "Bicycle", 3: "Motorcycle"}
            class_name = class_names.get(class_id, f"Class{class_id}")
            
            labels.append(f"{class_name} #{tracker_id} {risk_text}{helmet_text}")

        # 3. Draw Boxes and Labels
        frame = self.box_annotator.annotate(scene=frame, detections=detections)
        frame = self.label_annotator.annotate(scene=frame, detections=detections, labels=labels)

        # 4. Draw Big Alert if Danger or Helmet Violation
        alert_shown = False
        for risk in risks.values():
            if risk == RiskLevel.DANGER:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
                cv2.putText(frame, "DANGER DETECTED", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                alert_shown = True
                break
        
        if not alert_shown and len(no_helmet_indices) > 0:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 140, 255), -1)
            cv2.putText(frame, "NO HELMET DETECTED!", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
        return frame
