"""Tests for the OpenCV baseline, using shapes drawn on the spot.

These check the rules. The accuracy on the dataset is measured separately by
scripts/run_opencv_baseline.py.
"""

import cv2
import numpy as np
import pytest

from shape_ai.baseline.evaluate import confusion_matrix, score
from shape_ai.baseline.opencv_shapes import UNKNOWN, classify_shape

DARK, LIGHT = (40, 50, 60), (210, 200, 190)


def draw_polygon(points, angle=0, shape_colour=LIGHT, background=DARK):
    """Draw a filled polygon, given around (0, 0), rotated at the image centre."""
    image = np.full((120, 160, 3), background, dtype=np.uint8)
    turn = np.deg2rad(angle)
    rotation = np.array(
        [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    )
    corners = np.array(points) @ rotation.T + (80, 60)
    cv2.fillPoly(image, [np.round(corners).astype(np.int32)], shape_colour)
    return image


def box(width, height):
    x, y = width / 2, height / 2
    return [(-x, -y), (x, -y), (x, y), (-x, y)]


def regular_polygon(sides, radius=35):
    angles = np.arange(sides) * 2 * np.pi / sides
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)


@pytest.mark.parametrize("angle", range(0, 180, 15))
@pytest.mark.parametrize(
    "points, expected",
    [
        (regular_polygon(3), "triangle"),
        (box(50, 50), "square"),
        (box(70, 40), "rectangle"),
    ],
)
def test_rotation_does_not_change_the_answer(points, expected, angle):
    assert classify_shape(draw_polygon(points, angle)).label == expected


@pytest.mark.parametrize("radius", [12, 20, 35, 50])
def test_circle(radius):
    image = np.full((120, 160, 3), DARK, dtype=np.uint8)
    cv2.circle(image, (80, 60), radius, LIGHT, -1)
    assert classify_shape(image).label == "circle"


def test_dark_shape_on_light_background():
    image = draw_polygon(box(50, 50), 20, shape_colour=DARK, background=LIGHT)
    assert classify_shape(image).label == "square"


def test_graded_background():
    ramp = np.linspace(20, 120, 160).astype(np.uint8)
    image = np.repeat(np.tile(ramp, (120, 1))[:, :, None], 3, axis=2)
    cv2.rectangle(image, (55, 35), (105, 85), (230, 230, 230), -1)
    assert classify_shape(image).label == "square"


def test_blank_image_is_unknown():
    assert classify_shape(np.full((120, 160, 3), 128, np.uint8)).label == UNKNOWN


def test_noise_is_unknown():
    noise = np.random.default_rng(0).normal(128, 12, (120, 160, 3))
    assert classify_shape(noise.clip(0, 255).astype(np.uint8)).label == UNKNOWN


@pytest.mark.parametrize("sides", [5, 6])
def test_other_polygons_are_unknown(sides):
    assert classify_shape(draw_polygon(regular_polygon(sides))).label == UNKNOWN


def test_star_is_unknown():
    star = regular_polygon(10) * np.where(np.arange(10) % 2, 0.45, 1.0)[:, None]
    assert classify_shape(draw_polygon(star)).label == UNKNOWN


def test_tiny_speck_is_unknown():
    assert classify_shape(draw_polygon(box(6, 6))).label == UNKNOWN


def test_wrong_image_type_is_rejected():
    with pytest.raises(ValueError):
        classify_shape(np.zeros((120, 160), dtype=np.uint8))


def test_scores_match_a_hand_worked_example():
    actual = ["circle", "circle", "square", "square"]
    predicted = ["circle", UNKNOWN, "square", "circle"]
    names = ["circle", "square"]

    matrix = confusion_matrix(actual, predicted, names)
    assert matrix.tolist() == [[1, 0, 1], [1, 1, 0]]

    result = score(matrix, names)
    assert result["accuracy"] == 0.5
    assert result["per_class"]["circle"] == {"precision": 0.5, "recall": 0.5}
    assert result["per_class"]["square"] == {"precision": 1.0, "recall": 0.5}
