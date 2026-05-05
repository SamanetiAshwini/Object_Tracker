import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort

# Load YOLOv8 model (pre-trained)
model = YOLO("yolov8n.pt")

# Initialize SORT tracker
tracker = Sort()

# Webcam input (use 0) OR replace with video file path
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame, stream=True)

    detections = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append([x1, y1, x2, y2])

    detections = np.array(detections)

    # Tracking
    tracked_objects = tracker.update(detections)

    # Draw bounding boxes + IDs
    for obj in tracked_objects:
        x1, y1, x2, y2, track_id = obj
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Object Detection and Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
