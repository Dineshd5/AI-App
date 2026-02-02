import cv2
import numpy as np
import config
from src.camera import VideoSource
from src.detector import ObjectDetector
from src.zones import DangerZone
from src.risk_engine import RiskMonitor
from src.visualizer import Visualizer
from src.helmet_detector import HelmetDetector

def main():
    # 1. Initialize Components
    print("Initializing Camera...")
    # Use config.CAMERA_INDEX. If it's a string, it's a file path. If int, it's a webcam.
    video = VideoSource(source=config.CAMERA_INDEX, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT)
    
    print(f"Loading Model: {config.MODEL_PATH}...")
    # Detect Person (0), Bicycle (1), Motorcycle (3)
    detector = ObjectDetector(model_path=config.MODEL_PATH, confidence=config.CONFIDENCE_THRESHOLD, classes=[0, 1, 3])
    
    print("Initializing Zones...")
    # Create a test zone: Right half of the screen
    # Polygon format: [[x1, y1], [x2, y2], ...]
    h, w = config.FRAME_HEIGHT, config.FRAME_WIDTH
    points = [
        [w // 2, 0],
        [w, 0],
        [w, h],
        [w // 2, h]
    ]
    zone1 = DangerZone(name="Right Side Danger", polygon_points=points, frame_resolution=(w, h))
    zones = [zone1]
    
    risk_monitor = RiskMonitor(time_to_warning=config.TIME_TO_WARNING, time_to_danger=config.TIME_TO_DANGER)
    visualizer = Visualizer()
    helmet_detector = HelmetDetector(model_path=config.MODEL_PATH)

    print("System Ready. Press 'q' to exit.")

    frame_count = 0
    last_detections = None
    last_no_helmet_indices = []
    risks = {}

    try:
        while True:
            # 2. Capture Loop
            valid, frame = video.read()
            if not valid:
                print("End of stream.")
                break

            frame_count += 1
            
            # Process every N frames for performance
            if frame_count % config.PROCESS_EVERY_N_FRAMES == 0:
                # Resize for faster inference
                small_frame = cv2.resize(frame, (config.INFERENCE_WIDTH, config.INFERENCE_HEIGHT))
                
                # 3. Detect
                detections = detector.detect(small_frame)
                
                # Scale detections back to original frame size
                if len(detections) > 0:
                    scale_x = frame.shape[1] / config.INFERENCE_WIDTH
                    scale_y = frame.shape[0] / config.INFERENCE_HEIGHT
                    detections.xyxy[:, [0, 2]] *= scale_x
                    detections.xyxy[:, [1, 3]] *= scale_y

                # 4. Check for helmet violations
                no_helmet_indices = helmet_detector.detect_no_helmet_riders(frame, detections)

                # 5. Update Logic (Zone-based risk)
                tracked_detections, risks = risk_monitor.update(detections, zones)
                
                # Cache results
                last_detections = tracked_detections
                last_no_helmet_indices = no_helmet_indices
            else:
                # Use cached detections for skipped frames
                if last_detections is not None:
                    tracked_detections = last_detections
                    no_helmet_indices = last_no_helmet_indices
                else:
                    continue  # Skip this frame if we don't have cached data yet

            # 6. Visualize (always draw, even on skipped frames)
            if last_detections is not None:
                frame = visualizer.draw(frame, tracked_detections, zones, risks, no_helmet_indices)

            # 7. Display
            cv2.imshow("Danger Detection System", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Stopped by user.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        video.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
