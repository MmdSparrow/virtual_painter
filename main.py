
import cv2
import time
from hand_tracker import HandTracker

cap = cv2.VideoCapture(1)
video_hand_tracker= HandTracker()
time_start = 0
time_end = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    current_frame_timestamp= cap.get(cv2.CAP_PROP_POS_MSEC)
    time_end = time.time()
    fps = 1 / (time_end - time_start)
    time_start = time_end
    result= video_hand_tracker.track_frame(frame, current_frame_timestamp, False, fps)
    cv2.imshow("Hand Tracker", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

del video_hand_tracker