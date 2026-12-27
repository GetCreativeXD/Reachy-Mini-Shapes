"""Find line drawings, wherever they are in the picture.

This only decides where to look. It never says which shape it is: that stays the job of
the CNN. A pen drawing on paper has two signs that a busy room rarely has together:

1. It is made of thin lines, darker than what is around them.
2. The area inside and around it is even and empty, because it is paper.

We do not search for the page itself. A lamp, a window or a pale wall can be just as
bright as paper, and a page held against a window looks dark.
"""

import cv2
import numpy as np

# The search runs on a small copy, so it takes only milliseconds.
SEARCH_SIZE = 480

LINE_MIN_CONTRAST = 0.09  # a line is at least 9% darker than the paper next to it
MIN_SIDE = 0.04  # of the picture; smaller marks are dots, dirt or letters
MAX_SIDE = 0.60  # of the picture; the first look already sees large drawings well
MIN_NARROW_SIDE = 0.35  # of the long side; a thinner box is a single stroke or a fold
MARGIN = 0.20  # how far around the drawing the paper must be empty
MAX_OTHER_LINES = 0.06  # share of that area that other lines may cover
MAX_UNEVEN = 0.21  # how much the brightness of the paper may vary, because of shadows

# The drawing gets this share of the square, about as large as in the training pictures.
DRAWING_SHARE = 0.45


def cut_drawings(image: np.ndarray, most: int) -> list[np.ndarray]:
    """Return a square around each of the largest drawings, or an empty list."""
    scale = min(1.0, SEARCH_SIZE / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    squares = []
    for left, top, width, height in find_drawings(small)[:most]:
        x, y = (left + width / 2) / scale, (top + height / 2) / scale
        side = max(width, height) / scale / DRAWING_SHARE
        squares.append(cut_square(image, x, y, side))
    return squares


def find_drawings(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return a box (left, top, width, height) for each drawing, the largest first."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Closing removes thin dark lines, so this is the paper without the drawing.
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    lines = cv2.subtract(paper, gray) >= LINE_MIN_CONTRAST * np.maximum(paper, 30)
    # Thicken the lines, so small gaps do not break a drawing into pieces.
    lines = cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8))

    count, numbers, boxes, _ = cv2.connectedComponentsWithStats(lines)
    found = []
    for number in range(1, count):  # number 0 is the background
        left, top, width, height = (int(value) for value in boxes[number][:4])
        side = max(width, height)
        if not MIN_SIDE <= side / max(gray.shape) <= MAX_SIDE:
            continue
        if min(width, height) < MIN_NARROW_SIDE * side:
            continue
        edge = round(MARGIN * side)
        around = np.s_[max(0, top - edge) : top + height + edge,
                       max(0, left - edge) : left + width + edge]
        other_lines = (numbers[around] != 0) & (numbers[around] != number)
        if other_lines.mean() > MAX_OTHER_LINES:
            continue
        if paper[around].std() > MAX_UNEVEN * paper[around].mean():
            continue
        found.append((left, top, width, height))
    return sorted(found, key=lambda box: box[2] * box[3], reverse=True)


def cut_square(image: np.ndarray, x: float, y: float, side: float) -> np.ndarray:
    """Cut a square around (x, y). It is moved inward if it would leave the picture."""
    height, width = image.shape[:2]
    side = max(1, min(round(side), height, width))
    left = min(max(0, round(x - side / 2)), width - side)
    top = min(max(0, round(y - side / 2)), height - side)
    return image[top : top + side, left : left + side]
