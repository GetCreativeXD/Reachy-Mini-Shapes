"""Find pen drawings, wherever they are in the picture, and copy them onto clean paper.

This never says which shape a drawing is: that stays the job of the CNN. It works in three
steps, all with plain OpenCV:

1. Find the lines: thin parts that are darker than the paper around them.
2. Drop the faint lines. In a notebook, drawings from the page behind shine through. They
   are much fainter than the pen lines on top.
3. Keep the lines that have even, empty paper around them. That is rare in a busy room.

We do not search for the page itself. A lamp, a window or a pale wall can be just as
bright as paper, and a page held against a window looks dark.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# The search runs on a small copy, so it takes only milliseconds.
SEARCH_SIZE = 480

LINE_MIN_CONTRAST = 0.09  # a line is at least 9% darker than the paper next to it
FAINT_LINES = 0.45  # lines less than 45% as dark as the drawing's pen line are dropped
MIN_SIDE = 0.04  # of the picture; smaller marks are dots, dirt or letters
MAX_SIDE = 0.60  # of the picture; the look at the whole picture sees large drawings well
MIN_NARROW_SIDE = 0.35  # of the long side; a thinner box is a single stroke or a fold
MARGIN = 0.20  # how far around the drawing the paper must be empty
MAX_OTHER_LINES = 0.06  # share of that area that other lines may cover
MAX_UNEVEN = 0.21  # how much the brightness of the paper may vary, because of shadows

# The clean copy: a square of light gray paper, with the drawing in the middle.
COPY_SIZE = 320
PAPER_GRAY = 215
DRAWING_SHARE = 0.45  # about as large as in the training pictures


@dataclass(frozen=True)
class Drawing:
    """Where a drawing is, in pixels of the small copy, and which pixels are its lines."""

    left: int
    top: int
    width: int
    height: int
    lines: np.ndarray  # True where the drawing is; as large as the small copy


def copy_largest_drawing(image: np.ndarray) -> np.ndarray | None:
    """Return the largest pen drawing on clean paper, or None if there is none."""
    scale = min(1.0, SEARCH_SIZE / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    drawings = find_drawings(small)
    if not drawings:
        return None
    return copy_to_clean_paper(image, drawings[0], scale)


def find_drawings(image: np.ndarray) -> list[Drawing]:
    """Return all drawings in a small RGB picture, the largest first."""
    darkness, paper = split_lines_from_paper(image, line_width=9)
    lines = thicken(darkness >= LINE_MIN_CONTRAST)
    count, numbers, boxes, _ = cv2.connectedComponentsWithStats(lines)
    found = []
    for number in range(1, count):  # number 0 is the background
        if max(boxes[number][2:4]) < MIN_SIDE * max(paper.shape):
            continue
        drawing = drop_faint_lines(numbers == number, darkness)
        if drawing is not None and stands_alone(drawing, numbers, number, paper):
            found.append(drawing)
    return sorted(found, key=lambda item: item.width * item.height, reverse=True)


def split_lines_from_paper(image: np.ndarray, line_width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return how dark each line is (0 = like the paper, 1 = black), and the bare paper."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Closing removes dark lines up to this width, but keeps shadows.
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((line_width, line_width), np.uint8))
    return cv2.subtract(paper, gray) / np.maximum(paper, 30), paper


def thicken(lines: np.ndarray) -> np.ndarray:
    """Make lines two pixels wider on each side, so that small gaps close."""
    return cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8))


def drop_faint_lines(area: np.ndarray, darkness: np.ndarray) -> Drawing | None:
    """Keep the largest connected piece of the dark lines in this area."""
    values = darkness[area & (darkness >= LINE_MIN_CONTRAST)]
    pen = np.percentile(values, 90)
    dark = area & (darkness >= max(LINE_MIN_CONTRAST, FAINT_LINES * pen))
    count, numbers, boxes, _ = cv2.connectedComponentsWithStats(thicken(dark))
    if count < 2:
        return None
    largest = 1 + int(np.argmax(boxes[1:, 2] * boxes[1:, 3]))
    left, top, width, height = (int(value) for value in boxes[largest][:4])
    return Drawing(left, top, width, height, numbers == largest)


def stands_alone(
    drawing: Drawing, numbers: np.ndarray, number: int, paper: np.ndarray
) -> bool:
    """Check the size of a drawing, and that the paper around it is even and empty."""
    side = max(drawing.width, drawing.height)
    if not MIN_SIDE <= side / max(paper.shape) <= MAX_SIDE:
        return False
    if min(drawing.width, drawing.height) < MIN_NARROW_SIDE * side:
        return False
    edge = round(MARGIN * side)
    around = np.s_[
        max(0, drawing.top - edge) : drawing.top + drawing.height + edge,
        max(0, drawing.left - edge) : drawing.left + drawing.width + edge,
    ]
    other_lines = (numbers[around] != 0) & (numbers[around] != number)
    if other_lines.mean() > MAX_OTHER_LINES:
        return False
    return paper[around].std() <= MAX_UNEVEN * paper[around].mean()


def copy_to_clean_paper(image: np.ndarray, drawing: Drawing, scale: float) -> np.ndarray:
    """Cut the drawing out of the full picture and leave out everything that is not a line."""
    side = max(drawing.width, drawing.height) / DRAWING_SHARE
    # This moves the middle of the drawing to the middle of the copy, and resizes it.
    zoom = COPY_SIZE / side
    x, y = drawing.left + drawing.width / 2, drawing.top + drawing.height / 2
    move = np.array([[zoom, 0, COPY_SIZE / 2 - zoom * x], [0, zoom, COPY_SIZE / 2 - zoom * y]])
    from_full = move.copy()
    from_full[:, :2] *= scale  # the full picture has more pixels than the small copy
    size = (COPY_SIZE, COPY_SIZE)
    # Shrink first if needed: warpAffine would skip pixels and break thin lines.
    shrink = min(1.0, zoom * scale)
    if shrink < 1:
        image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        from_full[:, :2] /= shrink
    cut = cv2.warpAffine(image, from_full, size, borderMode=cv2.BORDER_REPLICATE)
    lines = cv2.warpAffine(drawing.lines.astype(np.uint8), move, size)

    darkness, _ = split_lines_from_paper(cut, line_width=11)
    gray = (PAPER_GRAY * (1 - darkness * lines)).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
