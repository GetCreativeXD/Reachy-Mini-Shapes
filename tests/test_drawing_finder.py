"""Check that a drawing is found and copied wherever the page is. See docs/cnn.md."""

import cv2
import numpy as np
import pytest

from shape_ai.model.drawing_finder import (
    COPY_SIZE,
    DRAWING_SHARE,
    PAPER_GRAY,
    copy_largest_drawing,
    find_drawings,
)

PAPER = (205, 200, 190)
PEN = (50, 60, 140)
SHINING_THROUGH = (182, 178, 170)  # a line on the page behind


def room_with_page(left: int, top: int, draw_triangle: bool = True) -> np.ndarray:
    """A brown room with a page, and a thin blue triangle in the middle of the page."""
    image = np.full((480, 480, 3), (110, 75, 45), dtype=np.uint8)
    cv2.rectangle(image, (left, top), (left + 200, top + 260), PAPER, cv2.FILLED)
    if draw_triangle:
        corners = np.array([[100, 100], [65, 160], [135, 160]]) + (left, top)
        cv2.polylines(image, [corners], True, PEN, 2, cv2.LINE_AA)
    return image


@pytest.mark.parametrize("left, top", [(140, 110), (0, 0), (270, 10), (10, 210), (270, 210)])
def test_finds_the_drawing_wherever_the_page_is(left: int, top: int):
    drawing = find_drawings(room_with_page(left, top))[0]
    # The box may be a few pixels larger than the 70x60 triangle, because lines are thickened.
    assert abs(drawing.left + drawing.width / 2 - (left + 100)) <= 3
    assert abs(drawing.top + drawing.height / 2 - (top + 130)) <= 3
    assert 70 <= drawing.width <= 80 and 60 <= drawing.height <= 70


def test_an_empty_page_has_no_drawing():
    assert copy_largest_drawing(room_with_page(140, 110, draw_triangle=False)) is None


def test_the_copy_is_centered_on_clean_paper():
    copy = copy_largest_drawing(room_with_page(270, 10))
    assert copy.shape == (COPY_SIZE, COPY_SIZE, 3)
    rows, columns = np.nonzero(copy[:, :, 0] < PAPER_GRAY - 40)
    assert (columns.min() + columns.max()) / 2 == pytest.approx(COPY_SIZE / 2, abs=8)
    assert np.ptp(columns) == pytest.approx(COPY_SIZE * DRAWING_SHARE, abs=20)
    assert (copy[:40] == PAPER_GRAY).all()  # nothing of the room is left


def test_lines_from_the_page_behind_are_left_out():
    clean = room_with_page(140, 110)
    behind = room_with_page(140, 110, draw_triangle=False)
    cv2.circle(behind, (240, 245), 45, SHINING_THROUGH, 2, cv2.LINE_AA)
    assert find_drawings(behind)  # dark enough to count as a drawing when it is alone
    corners = np.array([[240, 210], [205, 270], [275, 270]])
    cv2.polylines(behind, [corners], True, PEN, 2, cv2.LINE_AA)
    # The circle is larger than the triangle, but only the triangle is found.
    assert find_drawings(behind)[0].width == pytest.approx(find_drawings(clean)[0].width, abs=3)


def test_works_on_pictures_larger_than_the_search_copy():
    large = cv2.resize(room_with_page(10, 210), (1440, 1440))
    copy = copy_largest_drawing(large)
    assert (copy[:, :, 0] < PAPER_GRAY - 40).sum() > 200
