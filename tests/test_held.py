"""Check the pictures of held objects, with made-up photos."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from shape_ai.data.held import (
    HELD_KINDS,
    MIN_HELD_RATIO,
    NOTHING_HELD,
    _held_corners,
    load_photos,
    make_held,
)
from shape_ai.data.scenes import SIZE

NOISE = np.random.default_rng(1)
ROOMS = [NOISE.integers(0, 256, (120, 160, 3), dtype=np.uint8) for _ in range(3)]
COVERS = [NOISE.integers(0, 256, (150, 90, 3), dtype=np.uint8) for _ in range(3)]


@pytest.mark.parametrize("kind", ["circle", "triangle", "square", "rectangle", *HELD_KINDS])
def test_the_same_numbers_give_the_same_picture(kind: str):
    picture = make_held(kind, "train", 3, ROOMS, COVERS)
    assert picture.shape == (SIZE, SIZE, 3) and picture.dtype == np.uint8
    assert np.array_equal(picture, make_held(kind, "train", 3, ROOMS, COVERS))
    assert not np.array_equal(picture, make_held(kind, "train", 4, ROOMS, COVERS))


def side_ratio(corners: np.ndarray) -> float:
    (width, height) = cv2.minAreaRect(corners.astype(np.float32))[1]
    return max(width, height) / min(width, height)


def test_squares_stay_clearly_squarer_than_rectangles():
    rng = np.random.default_rng(5)
    squares = [side_ratio(_held_corners(rng, "square", 80)) for _ in range(300)]
    rectangles = [side_ratio(_held_corners(rng, "rectangle", 80)) for _ in range(300)]
    assert max(squares) < 1.1
    assert np.percentile(rectangles, 5) > MIN_HELD_RATIO - 0.05


def test_missing_photos_are_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="room"):
        load_photos(tmp_path)


def test_nothing_held_is_unknown():
    assert NOTHING_HELD in HELD_KINDS
