from ultralytics import YOLO
import supervision as sv
import numpy as np

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.5, classes=None):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.classes = classes  # List of class IDs to filter

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # Filter by confidence
        detections = detections[detections.confidence > self.confidence]
        
        # Filter by class (if specified)
        if self.classes is not None:
             detections = detections[np.isin(detections.class_id, self.classes)]
             
        return detections
