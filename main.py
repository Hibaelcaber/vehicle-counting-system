print("RUNNING THIS MAIN.PY FILE")

import cv2
import numpy as np
import argparse
import torch
import sys
import os

# Make sure project root is in path
sys.path.append(os.getcwd())

# Import SORT correctly
from sort_tracking.sort import Sort

# Store previous positions
track_history = {}

# ------------------ ARGUMENTS ------------------
parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, default=None, help="Path to video file")
parser.add_argument("--camera", type=int, default=None, help="Camera index")
args = parser.parse_args()

# ------------------ LOAD YOLOv5 ------------------
model = torch.hub.load(
    "ultralytics/yolov5",
    "yolov5s",
    pretrained=True
)

model.conf = 0.4
model.classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# ------------------ SORT TRACKER ------------------
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# ------------------ VIDEO SOURCE ------------------
if args.video:
    cap = cv2.VideoCapture(args.video)
elif args.camera is not None:
    cap = cv2.VideoCapture(args.camera)
else:
    print("ERROR: Provide --video or --camera")
    exit()

# ------------------ COUNTING SETUP ------------------
LINE_Y = 300
counted_ids = set()
vehicle_count = 0

# ------------------ MAIN LOOP ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detections = []

    for *box, conf, cls in results.xyxy[0]:
        x1, y1, x2, y2 = map(int, box)
        detections.append([x1, y1, x2, y2, float(conf)])

    detections = np.array(detections)

    tracks = tracker.update(detections)

    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        cy = int((y1 + y2) / 2)

        # Draw bounding box & ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # ---- LINE CROSSING LOGIC ----
        prev_cy = track_history.get(track_id, cy)

        if prev_cy < LINE_Y and cy >= LINE_Y and track_id not in counted_ids:
            vehicle_count += 1
            counted_ids.add(track_id)

        track_history[track_id] = cy

    # Draw counting line
    cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (0, 0, 255), 2)

    # Display count
    cv2.putText(frame, f"Count: {vehicle_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("Vehicle Counting System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()


