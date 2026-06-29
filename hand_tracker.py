import cv2 as cv2
import mediapipe as mp

from config import RESOURCE_PATH
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles


# def draw_landmarks_on_image(rgb_image, detection_result):
#   pose_landmarks_list = detection_result.pose_landmarks
#   annotated_image = np.copy(rgb_image)

#   pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
#   pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

#   for pose_landmarks in pose_landmarks_list:
#     drawing_utils.draw_landmarks(
#         image=annotated_image,
#         landmark_list=pose_landmarks,
#         connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
#         landmark_drawing_spec=pose_landmark_style,
#         connection_drawing_spec=pose_connection_style)

#   return annotated_image


class HandTracker:
    def __init__(
        self,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        num_hands=1,
        model_asset_path=RESOURCE_PATH,
    ):
        base_options = python.BaseOptions(
            model_asset_path=model_asset_path,  # load model from file
            model_asset_buffer=None,  # load model from memory
            delegate=None,  # CPU, GPU, specialized accelerators (depending on the platform)
        )
        VisionRunningMode = mp.tasks.vision.RunningMode
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,  # confidence that hands that exists in previous frames now also exists in current frame
            num_hands=num_hands,
            result_callback=None,  # just used for LIVE_STREAM mode
            running_mode=VisionRunningMode.VIDEO,  # IMAGE, LIVE_STREAM, VIDEO
        )
        self.landmarker_detector = vision.HandLandmarker.create_from_options(options)

    def track_frame(
        self, frame, current_frame_timestamp, draw_landamrks=False, fps=None
    ):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.landmarker_detector.detect_for_video(
            mp_image, int(current_frame_timestamp)
        )
        if fps is not None:
            self.__draw_fps(frame, fps)
        if result.hand_landmarks:
            if draw_landamrks:
                self.draw_landmarks_on_image(frame, result.hand_landmarks)
            return result.hand_landmarks

    def __draw_fps(self, frame, fps):
        cv2.putText(
            img=frame,
            text=f"FPS: {int(fps)}",
            org=(5, 30),
            fontFace=cv2.FONT_HERSHEY_COMPLEX,
            fontScale=1,
            color=(255, 0, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    def draw_landmarks_on_image(self, rgb_image, resutl_hand_landmarks):
        hand_landmark_style = drawing_styles.get_default_hand_landmarks_style()
        hand_connection_style = drawing_utils.DrawingSpec(
            color=(0, 255, 0),
            thickness=2,
            circle_radius=2,
        )
        for hand_landmark in resutl_hand_landmarks:
            drawing_utils.draw_landmarks(
                image=rgb_image,
                landmark_list=hand_landmark,
                connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec=hand_landmark_style,
                connection_drawing_spec=hand_connection_style,
                is_drawing_landmarks= True
            )

    def draw_landmarks_on_image_custom(self, frame, result_hand_landmark):
        HAND_CONNECTIONS = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (9, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (13, 17),
            (17, 18),
            (18, 19),
            (19, 20),
            (0, 17),
        ]

        h, w, _ = frame.shape
        for hand in result_hand_landmark:
            for start, end in HAND_CONNECTIONS:
                p1 = hand[start]
                p2 = hand[end]

                x1, y1 = int(p1.x * w), int(p1.y * h)
                x2, y2 = int(p2.x * w), int(p2.y * h)

                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            for i, landmark in enumerate(hand):
                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    img=frame,
                    center=(x, y),
                    radius=5,
                    color=(0, 255, 0),
                    thickness=2,
                )

                cv2.putText(
                    img=frame,
                    text=str(i),
                    org=(x + 8, y - 8),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.5,
                    color=(0, 0, 255),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
