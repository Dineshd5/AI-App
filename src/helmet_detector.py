import cv2
import numpy as np
from ultralytics import YOLO

class HelmetDetector:
    """
    Detects riders on motorcycles/bicycles without helmets.
    
    Logic:
    1. Detect person + motorcycle/bicycle in same frame
    2. Check if person's bounding box overlaps with vehicle (riding)
    3. Extract head region from person
    4. Check for helmet (using color/shape heuristics or a trained model)
    """
    
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        
        # COCO class IDs
        self.CLASS_PERSON = 0
        self.CLASS_BICYCLE = 1
        self.CLASS_MOTORCYCLE = 3
        
    def detect_no_helmet_riders(self, frame, detections):
        """
        Returns list of detection indices that are riders without helmets.
        
        Args:
            frame: The image
            detections: sv.Detections object from main detector
            
        Returns:
            List of indices of people without helmets on vehicles
        """
        no_helmet_indices = []
        
        if len(detections) == 0:
            return no_helmet_indices
            
        # Separate people and vehicles
        people_indices = []
        vehicle_indices = []
        
        for i, class_id in enumerate(detections.class_id):
            if class_id == self.CLASS_PERSON:
                people_indices.append(i)
            elif class_id in [self.CLASS_BICYCLE, self.CLASS_MOTORCYCLE]:
                vehicle_indices.append(i)
        
        # For each vehicle, check if there's a person on it
        for v_idx in vehicle_indices:
            vehicle_box = detections.xyxy[v_idx]
            
            for p_idx in people_indices:
                person_box = detections.xyxy[p_idx]
                
                # Check if person overlaps with vehicle (simple IoU or containment)
                if self._is_riding(person_box, vehicle_box):
                    # Extract head region and check for helmet
                    if not self._has_helmet(frame, person_box):
                        no_helmet_indices.append(p_idx)
        
        return no_helmet_indices
    
    def _is_riding(self, person_box, vehicle_box):
        """
        Check if person is on the vehicle.
        Simple heuristic: person's bottom should be near vehicle's top/middle.
        """
        px1, py1, px2, py2 = person_box
        vx1, vy1, vx2, vy2 = vehicle_box
        
        # Person center
        person_center_x = (px1 + px2) / 2
        person_bottom = py2
        
        # Vehicle region
        vehicle_top = vy1
        vehicle_bottom = vy2
        vehicle_left = vx1
        vehicle_right = vx2
        
        # Check horizontal overlap
        if person_center_x < vehicle_left or person_center_x > vehicle_right:
            return False
        
        # Check vertical overlap (person should be above or on vehicle)
        if person_bottom < vehicle_top or person_bottom > vehicle_bottom + 50:
            return False
            
        return True
    
    def _has_helmet(self, frame, person_box):
        """
        Check if person has a helmet.
        
        Simple heuristic for MVP:
        - Extract top 30% of person bounding box (head region)
        - Check for dark/bright colored object (helmets are usually solid colors)
        - This is a ROUGH approximation. A real system would use a trained helmet classifier.
        
        Returns:
            True if helmet detected, False otherwise
        """
        x1, y1, x2, y2 = map(int, person_box)
        
        # Extract head region (top 30% of bounding box)
        head_height = int((y2 - y1) * 0.3)
        head_region = frame[y1:y1+head_height, x1:x2]
        
        if head_region.size == 0:
            return False
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        
        # Helmet detection heuristic:
        # Helmets are usually solid, saturated colors (red, black, white, yellow)
        # We'll check for high saturation OR very low saturation (black/white)
        
        # Get average saturation
        avg_saturation = np.mean(hsv[:, :, 1])
        
        # High saturation (colored helmet) or very low (black/white helmet)
        if avg_saturation > 100 or avg_saturation < 30:
            return True  # Likely has helmet
        
        return False  # Likely no helmet (skin tone, hair)
