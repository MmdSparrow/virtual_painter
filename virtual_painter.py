import os
import cv2
import time
import numpy as np

from datetime import datetime
from hand_tracker import HandTracker
from virtual_painter_utils import (
    index_and_middle_fingers_are_up,
    index_and_thumb_are_close,
)

from common_configs import VIRTUAL_PAINTER_NAVBARS_PATH, RESULTS_PATH
from virtual_painter_configs import THICKNESS_EARASE, THICKNESS_PAINTER


cap = cv2.VideoCapture(1)
video_hand_tracker = HandTracker()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
now = datetime.now()
date_string = now.strftime("%Y-%m-%d_%H-%M-%S")
out = cv2.VideoWriter(
    os.path.join(RESULTS_PATH, f"hand_tracking_{date_string}.mp4"),
    fourcc,
    20.0,
    (frame_width, frame_height),
)


time_previous = 0
time_current = 0
navbar_list = [
    cv2.imread(os.path.join(VIRTUAL_PAINTER_NAVBARS_PATH, "0.png")),
    cv2.imread(os.path.join(VIRTUAL_PAINTER_NAVBARS_PATH, "1.png")),
    cv2.imread(os.path.join(VIRTUAL_PAINTER_NAVBARS_PATH, "2.png")),
    cv2.imread(os.path.join(VIRTUAL_PAINTER_NAVBARS_PATH, "3.png")),
    cv2.imread(os.path.join(VIRTUAL_PAINTER_NAVBARS_PATH, "4.png")),
]
colors_list = [
    (255, 0, 0),  # blue
    (0, 0, 255),  # red
    (0, 255, 255),  # yellow
    (0, 0, 0),
]
current_thickness = None
selected_color = colors_list[3]
current_navbar = navbar_list[0]
current_navbar_h, current_navbar_w, _ = current_navbar.shape
painter_previous_x, painter_previous_y = None, None
frame_black = np.zeros((720, 1280, 3), np.uint8)

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break
    current_frame_timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
    time_current = time.time()
    fps = 1 / (time_current - time_previous)
    time_previous = time_current

    frame[0:current_navbar_h, 0:current_navbar_w] = current_navbar
    frame_h, frame_w, _ = frame.shape

    result = video_hand_tracker.track_frame(frame, current_frame_timestamp, True)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        if index_and_middle_fingers_are_up(result.hand_world_landmarks[0]):
            x1, y1 = int(hand[8].x * frame_w), int(hand[8].y * frame_h)
            x2, y2 = int(hand[12].x * frame_w), int(hand[12].y * frame_h)
            cv2.rectangle(
                frame,
                (x1, y1 - 20),
                (x2, y2 + 20),
                selected_color,
                20,
                cv2.FILLED,
            )
            if y2 < 140:
                if 159 < x1 < 259:
                    current_navbar = navbar_list[1]
                    selected_color = colors_list[0]
                    current_thickness = THICKNESS_PAINTER
                if 380 < x1 < 480:
                    current_navbar = navbar_list[2]
                    selected_color = colors_list[1]
                    current_thickness = THICKNESS_PAINTER
                if 601 < x1 < 701:
                    current_navbar = navbar_list[3]
                    selected_color = colors_list[2]
                    current_thickness = THICKNESS_PAINTER
                if 965 < x1 < 1092:
                    current_navbar = navbar_list[4]
                    selected_color = colors_list[3]
                    current_thickness = THICKNESS_EARASE

        if index_and_thumb_are_close(result.hand_world_landmarks[0]):
            x1, y1 = int(hand[4].x * frame_w), int(hand[4].y * frame_h)
            x2, y2 = int(hand[8].x * frame_w), int(hand[8].y * frame_h)
            x_center = int((x1 + x2) / 2)
            y_center = int((y1 + y2) / 2)
            cv2.circle(
                img=frame,
                center=(x_center, y_center),
                radius=10,
                color=selected_color,
                thickness=THICKNESS_PAINTER,
                lineType=cv2.FILLED,
            )
            if painter_previous_x is None and painter_previous_y is None:
                painter_previous_x, painter_previous_y = x_center, y_center

            cv2.line(
                frame,
                (painter_previous_x, painter_previous_y),
                (x_center, y_center),
                selected_color,
                current_thickness,
            )
            cv2.line(
                frame_black,
                (painter_previous_x, painter_previous_y),
                (x_center, y_center),
                selected_color,
                current_thickness,
            )

            painter_previous_x, painter_previous_y = x_center, y_center
        else:
            painter_previous_x, painter_previous_y = None, None

    frame_gray = cv2.cvtColor(frame_black, cv2.COLOR_BGR2GRAY)
    _, frame_inv = cv2.threshold(frame_gray, 20, 255, cv2.THRESH_BINARY_INV)
    frame_inv = cv2.cvtColor(frame_inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, frame_inv)
    frame = cv2.bitwise_or(frame, frame_black)
    out.write(frame)
    cv2.imshow("Virtual Painter", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
