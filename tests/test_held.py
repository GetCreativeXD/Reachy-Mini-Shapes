"""Check the pictures of held objects, with made-up photos."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from shape_ai.data.held import (
    HELD_KINDS,
    LONG_THING,
    MIN_HELD_RATIO,
    NOTHING_HELD,
    _held_corners,
    load_photos,
    make_held,
    make_held_and_mask,
)
from shape_ai.data.hands import cut_out_hand
from shape_ai.data.scenes import SIZE

NOISE = np.random.default_rng(1)
PHOTOS = {use: [NOISE.integers(0, 256, (120, 160, 3), dtype=np.uint8) for _ in range(3)]
          for use in ("room", "face", "cover")}
HAND = np.zeros((90, 70, 4), dtype=np.uint8)
HAND[20:80, 10:60] = (200, 150, 120, 255)
PHOTOS["hand"] = [HAND]


@pytest.mark.parametrize("kind", ["circle", "triangle", "square", "rectangle", *HELD_KINDS, LONG_THING])
def test_the_same_numbers_give_the_same_picture(kind: str):
    picture = make_held(kind, "train", 3, PHOTOS)
    assert picture.shape == (SIZE, SIZE, 3) and picture.dtype == np.uint8
    assert np.array_equal(picture, make_held(kind, "train", 3, PHOTOS))
    assert not np.array_equal(picture, make_held(kind, "train", 4, PHOTOS))


def side_ratio(corners: np.ndarray) -> float:
    (width, height) = cv2.minAreaRect(corners.astype(np.float32))[1]
    return max(width, height) / min(width, height)


def test_squares_stay_clearly_squarer_than_rectangles():
    rng = np.random.default_rng(5)
    squares = [side_ratio(_held_corners(rng, "square", 80)) for _ in range(300)]
    rectangles = [side_ratio(_held_corners(rng, "rectangle", 80)) for _ in range(300)]
    assert max(squares) < 1.18
    assert np.percentile(rectangles, 5) > MIN_HELD_RATIO - 0.05


def test_missing_photos_are_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="room"):
        load_photos(tmp_path)


def test_nothing_held_is_unknown():
    assert NOTHING_HELD in HELD_KINDS


def test_the_mask_leaves_out_the_hand():
    for index in range(10):
        _, mask = make_held_and_mask("circle", "train", index, PHOTOS)
        contours, _ = cv2.findContours((mask > 127).astype(np.uint8), 0, 2)
        assert len(contours) == 1
        _, radius = cv2.minEnclosingCircle(contours[0])
        assert cv2.contourArea(contours[0]) > 0.6 * np.pi * radius**2  # tilted, but round


def test_a_hand_is_cut_out_of_its_photo():
    photo = np.full((200, 200, 3), (40, 90, 160), dtype=np.uint8)
    cv2.circle(photo, (100, 100), 50, (215, 160, 130), -1)
    hand = cut_out_hand(photo, (0.25, 0.75, 0.25, 0.75))
    middle = hand.shape[0] // 2
    assert hand.shape[2] == 4
    assert hand[middle, middle, 3] == 255 and hand[2, 2, 3] == 0
