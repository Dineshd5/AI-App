import numpy as np
import cv2
import supervision as sv

class DangerZone:
    def __init__(self, name, polygon_points, frame_resolution):
        """
        polygon_points: List of (x, y) tuples or numpy array
        frame_resolution: (width, height) tuple
        """
        self.name = name
        self.polygon = np.array(polygon_points, np.int32)
        self.zone = sv.PolygonZone(polygon=self.polygon)
        
    def trigger(self, detections):
        """
        Returns a boolean mask of detections inside the zone
        """
        is_in_zone = self.zone.trigger(detections=detections)
        return is_in_zone
