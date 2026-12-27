"""Check that a drawing is found wherever the page is. See docs/cnn.md."""

import cv2
import numpy as np
import pytest

from shape_ai.model.drawing_finder import DRAWING_SHARE, cut_drawings, find_drawings


def room_with_page(left: int, top: int) -> np.ndarray:
    """A brown room with a page, and a thin blue triangle in the middle of the page."""
    image = np.full((480, 480, 3), (110, 75, 45), dtype=np.uint8)
    cv2.rectangle(image, (left, top), (left + 200, top + 260), (205, 200, 190), cv2.FILLED)
    corners = np.array([[100, 100], [65, 160], [135, 160]]) + (left, top)
    cv2.polylines(image, [corners], True, (50, 60, 140), 2, cv2.LINE_AA)
    return image


@pytest.mark.parametrize("left, top", [(140, 110), (0, 0), (270, 10), (10, 210), (270, 210)])
def test_finds_the_drawing_wherever_the_page_is(left: int, top: int):
    box_left, box_top, width, height = find_drawings(room_with_page(left, top))[0]
    # The box may be a few pixels larger than the 70x60 triangle, because lines are thickened.
    assert abs(box_left + width / 2 - (left + 100)) <= 3
    assert abs(box_top + height / 2 - (top + 130)) <= 3
    assert 70 <= width <= 80 and 60 <= height <= 70


def test_an_empty_page_has_no_drawing():
    image = room_with_page(140, 110)
    image[200:280, 195:285] = (205, 200, 190)  # erase the triangle
    assert cut_drawings(image, most=1) == []


def test_the_cut_is_square_and_shows_paper_around_the_drawing():
    (square,) = cut_drawings(room_with_page(140, 110), most=1)
    height, width = square.shape[:2]
    assert height == width
    assert 70 / DRAWING_SHARE <= width <= 80 / DRAWING_SHARE


def test_the_cut_stays_inside_the_picture():
    image = room_with_page(-60, -60)  # the drawing is close to the corner
    (square,) = cut_drawings(image, most=1)
    assert square.shape[0] == square.shape[1] > 0
