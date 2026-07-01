import numpy as np


def index_and_middle_fingers_are_up(one_hand_landmark):
    if (  # index finger is up
        one_hand_landmark[8].y < one_hand_landmark[7].y
        and one_hand_landmark[7].y < one_hand_landmark[6].y
        and one_hand_landmark[6].y < one_hand_landmark[5].y
        and
        # middle finger is up
        one_hand_landmark[12].y < one_hand_landmark[11].y
        and one_hand_landmark[11].y < one_hand_landmark[10].y
        and one_hand_landmark[10].y < one_hand_landmark[9].y
        and
        # two other is donw
        one_hand_landmark[16].y > one_hand_landmark[14].y
        and one_hand_landmark[20].y > one_hand_landmark[18].y
    ):
        return True
    return False


def __dist_3d_point(p1, p2):
    p1 = np.array([p1.x, p1.y, p1.z])
    p2 = np.array([p2.x, p2.y, p2.z])

    squared_dist = np.sum((p1 - p2) ** 2, axis=0)
    return np.sqrt(squared_dist)


def index_and_thumb_are_close(one_hand_landmark):
    if __dist_3d_point(one_hand_landmark[4], one_hand_landmark[8]) < 0.054:
        return True
    return False
