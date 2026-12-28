"""Cut a hand out of a photo, so that it can hold something in our practice pictures.

Uses GrabCut from OpenCV. It gets a rough guess of the hand (the skin-colored pixels) and
then finds the border where the colors change. Claude looked at the results and listed only
photos where this worked, see background_photos.csv.
"""

import cv2
import numpy as np

HAND_SIZE = 300  # longest side of a saved hand
MARGIN = 0.12  # of the hand, kept around it so that GrabCut sees the background


def cut_out_hand(photo: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Return an RGBA picture. box is (left, right, top, bottom), from 0 to 1."""
    rows, columns = photo.shape[:2]
    left, right, top, bottom = box[0] * columns, box[1] * columns, box[2] * rows, box[3] * rows
    margin = MARGIN * max(right - left, bottom - top)
    photo = photo[
        int(max(0, top - margin)) : int(min(rows, bottom + margin)),
        int(max(0, left - margin)) : int(min(columns, right + margin)),
    ]
    scale = min(1.0, HAND_SIZE / max(photo.shape[:2]))
    photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, red, blue = cv2.split(cv2.cvtColor(photo, cv2.COLOR_RGB2YCrCb))
    skin = (red > 137) & (red < 180) & (blue > 80) & (blue < 128)
    border = max(3, int(0.09 * max(photo.shape[:2])))
    guess = np.full(skin.shape, cv2.GC_PR_BGD, np.uint8)  # "probably background"
    inner = np.s_[border:-border, border:-border]
    guess[inner][skin[inner]] = cv2.GC_PR_FGD  # "probably the hand"
    guess[:3], guess[-3:], guess[:, :3], guess[:, -3:] = (cv2.GC_BGD,) * 4
    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    memory = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(bgr, guess, None, *memory, 5, cv2.GC_INIT_WITH_MASK)

    hand = np.isin(guess, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    brush = np.ones((5, 5), np.uint8)
    hand = cv2.morphologyEx(hand, cv2.MORPH_OPEN, brush)
    count, numbers, facts, _ = cv2.connectedComponentsWithStats(hand)
    if count < 2:
        raise ValueError("no hand found")
    largest = 1 + int(facts[1:, cv2.CC_STAT_AREA].argmax())
    hand = cv2.morphologyEx((numbers == largest).astype(np.uint8), cv2.MORPH_CLOSE, brush)
    soft = cv2.GaussianBlur(hand * 255, (0, 0), 1)
    return np.dstack([photo, soft])
