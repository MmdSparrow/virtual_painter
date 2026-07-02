import numpy as np


def index_and_middle_fingers_are_up(one_hand_landmark):
    up_fingers_list = __up_fingers(one_hand_landmark)
    if (
        up_fingers_list[0]
        and up_fingers_list[1]
        and not (up_fingers_list[2] or up_fingers_list[3])
    ):
        return True
    return False


def __up_fingers(one_hand_landmark):
    fingers_tip = [8, 12, 16, 20]  # not include thumb
    result = []
    for i in fingers_tip:
        result.append(
            one_hand_landmark[i].y < one_hand_landmark[i - 1].y
            and one_hand_landmark[i - 1].y < one_hand_landmark[i - 2].y
            and one_hand_landmark[i - 2].y < one_hand_landmark[i - 3].y
        )
    return result


def __dist_3d_point(p1, p2):
    p1 = np.array([p1.x, p1.y])
    p2 = np.array([p2.x, p2.y])

    squared_dist = np.sum((p1 - p2) ** 2, axis=0)
    return np.sqrt(squared_dist)


def index_and_thumb_are_close(one_hand_landmark):
    if __dist_3d_point(one_hand_landmark[4], one_hand_landmark[8]) < 0.018:
        return True
    return False
