import cv2

# Camera Settings
# OPTION 1: USB Webcam (or DroidCam/Iriun via USB)
# CAMERA_INDEX = 0 

# OPTION 2: IP Webcam (Phone over Wi-Fi)
# Replace with the URL shown in your IP Webcam app (e.g., "http://192.168.1.5:8080/video")
# CAMERA_INDEX = "http://192.168.x.x:8080/video" 

# OPTION 2: IP Webcam (Phone over Wi-Fi)
# Replace with the URL shown in your IP Webcam app (e.g., "http://192.168.1.5:8080/video")
CAMERA_INDEX = "http://192.168.1.106:8080/video"

# OPTION 3: ADB Port Forwarding (USB Fast Mode)

# Default fallback - Using Webcam
# CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# Performance Settings
PROCESS_EVERY_N_FRAMES = 2  # Process every 2nd frame (doubles speed)
INFERENCE_WIDTH = 800  # Increased from 640 for better accuracy
INFERENCE_HEIGHT = 600  # Increased from 480 for better accuracy

# Detection Settings
MODEL_PATH = "yolov8n.pt"  # Nano model for speed
CONFIDENCE_THRESHOLD = 0.35  # Lowered from 0.5 for better detection
CLASS_ID_PERSON = 0  # COCO class ID for person

# Tracker Settings
TRACK_THRESH = 0.4  # Lower = more lenient tracking
TRACK_BUFFER = 60  # Frames to keep lost tracks (increased from default 30)
MATCH_THRESH = 0.8  # IoU threshold for matching

# Risk Settings
# Time in seconds a person must be in zone to trigger warning/danger
TIME_TO_WARNING = 3.0 
TIME_TO_DANGER = 5.0

# Zone Colors (BGR)
COLOR_SAFE = (0, 255, 0)
COLOR_WARNING = (0, 255, 255)
COLOR_DANGER = (0, 0, 255)
