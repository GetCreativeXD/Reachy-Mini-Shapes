"""Find where the thing is that people ask about: a pen drawing, a drawn shape or an object."""

from dataclasses import dataclass

import cv2
import numpy as np

from shape_ai.baseline.opencv_shapes import classify_shape
from shape_ai.data.preprocess import center_square
from shape_ai.model.drawing_finder import find_drawings
from shape_ai.model.outline_finder import (
    OutlineFinder, find_object, keep_main_body, looks_like_paper, shrink_view,
)

SIDE = 480  # we measure in the middle square of the picture, at this size
MIN_CERTAINTY = 0.8  # below this, the outline is probably a piece of the room or a sleeve
JUMP = 6  # brightness levels from one pixel to the next that count as an edge
EMPTY = 0.02  # a background with fewer edges than this was drawn by our own generator
MAX_PAGE_EDGES = 0.08  # a page may have more: folds, and lines shining through
MIN_DRAWING = 0.08  # of the view; smaller "drawings" are often a logo on a box


@dataclass(frozen=True)
class Thing:
    view: np.ndarray  # the middle square of the picture, SIDE x SIDE, RGB
    mask: np.ndarray  # True where the thing is; for a drawing, only its pen lines
    is_drawing: bool = False  # drawn with a pen on paper
    is_flat_picture: bool = False  # one of our clean pictures from step 01, not a photo

    @property
    def box(self) -> tuple[int, int, int, int]:
        """left, top, right, bottom"""
        rows, columns = np.nonzero(self.mask)
        return columns.min(), rows.min(), columns.max() + 1, rows.max() + 1

    def close_up(self, room: float) -> np.ndarray:
        """Cut the thing out as a square. room=0.2 leaves 20% extra on every side."""
        left, top, right, bottom = self.box
        half = max(right - left, bottom - top) * (0.5 + room)
        x, y = (left + right) / 2, (top + bottom) / 2
        x1, x2, y1, y2 = (int(np.clip(v, 0, SIDE)) for v in (x - half, x + half, y - half, y + half))
        return self.view[y1:y2, x1:x2]


def locate(image: np.ndarray, shape: str | None, outlines: OutlineFinder | None) -> Thing | None:
    """Find the thing in an RGB picture, or return None.

    shape is the answer of ShapeCNN. The simple OpenCV rules from step 03 are good at clean
    drawn pictures and bad at real ones, so they only count when they agree with it.
    """
    view = cv2.resize(center_square(image), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    simple = classify_shape(view)
    if shape is not None and simple.label == shape:
        filled = cv2.drawContours(np.zeros((SIDE, SIDE), np.uint8), [simple.contour], -1, 1, -1)
        # Blur away the noise that our generator adds. A real room keeps its edges.
        smooth = cv2.GaussianBlur(view, (9, 9), 0)
        around = cv2.dilate(filled, np.ones((25, 25), np.uint8)) == 0
        if edge_share(smooth, around) < EMPTY:
            return Thing(view, filled > 0, is_flat_picture=True)

    held, is_answer = _find_held(image, view, shape, outlines) if outlines else (None, False)
    if held is None and shape is None:  # no page and no known shape: it is probably a fold
        return None
    # With a drawing on a page, people ask about the drawing and not about the page.
    for drawing in find_drawings(view):
        large_enough = max(drawing.width, drawing.height) >= MIN_DRAWING * SIDE
        # A plate can have thin lines too. But if the plate itself is the circle that ShapeCNN
        # saw, the lines are only its decoration.
        if large_enough and (
            held is None or _is_on_page(drawing.lines, held, is_answer)
        ):
            return Thing(view, drawing.lines, is_drawing=True)
    return held


def _find_held(
    image: np.ndarray, view: np.ndarray, shape: str | None, outlines: OutlineFinder
) -> tuple[Thing | None, bool]:
    """The object that is held up, and whether ShapeCNN's answer is about its outline."""
    small = shrink_view(image)
    found = find_object(outlines.net, small)
    if found is None:
        return None, False
    certainty, mask = found
    body = keep_main_body(mask)
    if certainty[body].mean() < MIN_CERTAINTY:
        return None, False
    is_answer = (
        shape is not None
        and not looks_like_paper(small, mask)
        and outlines.name_outline(certainty, mask) == shape
    )
    large = cv2.resize(body.astype(np.float32), (SIDE, SIDE)) > 0.5
    return Thing(view, large), is_answer


def _is_on_page(lines: np.ndarray, held: Thing, is_answer: bool) -> bool:
    """Are these pen lines a drawing on the held thing, with otherwise empty paper around?"""
    near = cv2.dilate(held.mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    if near[lines].mean() < 0.9:
        return False  # they are on the wall behind it
    # The outline finder sometimes takes the inside of a drawn circle for the thing.
    drawn_area = cv2.boundingRect(lines.astype(np.uint8))
    held_area = cv2.boundingRect(held.mask.astype(np.uint8))
    if drawn_area[2] * drawn_area[3] > 0.7 * held_area[2] * held_area[3]:
        return True
    margin = cv2.erode(held.mask.astype(np.uint8), np.ones((25, 25), np.uint8), borderValue=0) > 0
    return not is_answer and edge_share(held.view, margin & ~lines) < MAX_PAGE_EDGES


def edge_share(view: np.ndarray, area: np.ndarray) -> float:
    """The share of the area where the brightness jumps. Smooth surfaces are near 0."""
    if not area.any():
        return 0.0
    gray = cv2.cvtColor(cv2.GaussianBlur(view, (5, 5), 0), cv2.COLOR_RGB2GRAY)
    jumps = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8
    return float((jumps[area] > JUMP).mean())
