import os
import cv2
import time

from datetime import datetime
from hand_tracker import HandTracker

from common_configs import RESULTS_PATH


cap = cv2.VideoCapture(1)
video_hand_tracker = HandTracker()
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
now = datetime.now()
date_string = now.strftime("%Y-%m-%d_%H-%M-%S")
out = cv2.VideoWriter(os.path.join(RESULTS_PATH, f"hand_tracking_{date_string}.mp4"), fourcc, 20.0, (frame_width, frame_height))

time_previous = 0
time_current = 0
while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break
    current_frame_timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
    time_current = time.time()
    fps = 1 / (time_current - time_previous)
    time_previous = time_current
    result = video_hand_tracker.track_frame(frame, current_frame_timestamp, True, fps)
    out.write(frame)
    cv2.imshow("Hand Tracker", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
