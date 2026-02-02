import cv2
url = "http://192.168.1.106:8080/video"
cap = cv2.VideoCapture(url)
if cap.isOpened():
    print("SUCCESS: Stream is open")
    ret, frame = cap.read()
    if ret:
        print("SUCCESS: Read frame successfully")
    else:
        print("ERROR: Could not read frame")
else:
    print("ERROR: Could not open stream")
cap.release()
