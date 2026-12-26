"""Draw one random, labeled shape image at a time.

make_sample(config, label, index) is the entry point. It returns the image and
the facts used to draw it. Nothing here reads or writes files.
"""

from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    CLASS_NAMES,
    MAX_RECTANGLE_RATIO,
    MIN_RECTANGLE_RATIO,
    SQUARE_RATIO,
    DatasetConfig,
)

# Draw the outline at 4x size and shrink it, which gives smooth edges.
SUPERSAMPLE = 4

# How bright each of red, green and blue looks to a person.
LUMA = np.array([0.299, 0.587, 0.114])


@dataclass(frozen=True)
class Sample:
    """One image plus the known truth about it."""

    image: np.ndarray  # height x width x 3, uint8, RGB
    label: str
    index: int
    size: float  # square root of the area, in pixels
    side_ratio: float | None  # only squares and rectangles have one
    rotation: float  # degrees
    center_x: float
    center_y: float
    shape_color: tuple[int, int, int]
    background_color: tuple[int, int, int]
    noise: float


def make_sample(config: DatasetConfig, label: str, index: int) -> Sample:
    """Create image number `index` of class `label`.

    Each image gets its own random generator, seeded from three numbers. So
    circle 7 is always the same picture, even if you generate more images.
    """
    rng = np.random.default_rng([config.seed, CLASS_NAMES.index(label), index])

    size = float(rng.uniform(config.min_size, config.max_size))
    rotation = float(rng.uniform(0, 360))
    outline, side_ratio = _outline(rng, label, config)
    points = _rotate(outline * size, rotation)
    points, (center_x, center_y) = _place(rng, points, config)

    background, shape_color = _pick_colors(rng, config.min_contrast)
    noise = float(rng.uniform(0, config.max_noise))

    canvas = _background(rng, background, config)
    mask = _draw_mask(points, config)[..., None]  # 1 inside the shape, 0 outside
    canvas = canvas * (1 - mask) + shape_color * mask
    canvas = canvas + rng.normal(0, 1, canvas.shape) * noise

    return Sample(
        image=np.clip(np.rint(canvas), 0, 255).astype(np.uint8),
        label=label,
        index=index,
        size=size,
        side_ratio=side_ratio,
        rotation=rotation,
        center_x=center_x,
        center_y=center_y,
        shape_color=tuple(int(c) for c in shape_color),
        background_color=tuple(int(c) for c in background),
        noise=noise,
    )


def _outline(
    rng: np.random.Generator, label: str, config: DatasetConfig
) -> tuple[np.ndarray, float | None]:
    """Return the shape's outline points, scaled so its area is exactly 1."""
    if label == "circle":
        # A polygon with 180 corners looks like a circle at this image size.
        angles = np.linspace(0, 2 * math.pi, 180, endpoint=False)
        points = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        return points / math.sqrt(_area(points)), None

    if label == "triangle":
        points = _triangle(rng, config.min_triangle_angle)
        return points / math.sqrt(_area(points)), None

    if label == "square":
        ratio = SQUARE_RATIO
    elif label == "rectangle":
        ratio = float(rng.uniform(MIN_RECTANGLE_RATIO, MAX_RECTANGLE_RATIO))
    else:
        raise ValueError(f"unknown label {label!r}; expected one of {CLASS_NAMES}")

    # width / height = ratio, and width * height = 1.
    half_width = math.sqrt(ratio) / 2
    half_height = 1 / math.sqrt(ratio) / 2
    points = np.array(
        [
            [-half_width, -half_height],
            [half_width, -half_height],
            [half_width, half_height],
            [-half_width, half_height],
        ]
    )
    return points, ratio


def _triangle(rng: np.random.Generator, min_angle: float) -> np.ndarray:
    """Pick three corner angles that add to 180, each at least `min_angle`."""
    spare = 180 - 3 * min_angle
    cut_1, cut_2 = np.sort(rng.uniform(0, spare, 2))
    angle_a = min_angle + cut_1
    angle_b = min_angle + cut_2 - cut_1
    # Points on a circle: the arc between two corners is twice the angle opposite.
    arcs = np.radians([0, 2 * angle_a, 2 * (angle_a + angle_b)])
    return np.stack([np.cos(arcs), np.sin(arcs)], axis=1)


def _area(points: np.ndarray) -> float:
    """Area of any polygon from its corners (the shoelace formula)."""
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _rotate(points: np.ndarray, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return points @ np.array([[cos, sin], [-sin, cos]])


def _place(
    rng: np.random.Generator, points: np.ndarray, config: DatasetConfig
) -> tuple[np.ndarray, tuple[float, float]]:
    """Move the shape to a random position where all of it is visible."""
    low = points.min(axis=0)
    high = points.max(axis=0)
    frame = np.array([config.width, config.height], dtype=float)
    smallest_shift = config.margin - low
    largest_shift = frame - config.margin - high
    if np.any(largest_shift < smallest_shift):
        raise ValueError("shape does not fit in the image; lower max_size")
    shift = rng.uniform(smallest_shift, largest_shift)
    center = (low + high) / 2 + shift  # middle of the box around the shape
    return points + shift, (float(center[0]), float(center[1]))


def _pick_colors(
    rng: np.random.Generator, min_contrast: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pick background and shape colors that differ clearly in brightness."""
    while True:
        background, shape = rng.integers(0, 256, size=(2, 3)).astype(float)
        if abs(float((background - shape) @ LUMA)) >= min_contrast:
            return background, shape


def _background(
    rng: np.random.Generator, color: np.ndarray, config: DatasetConfig
) -> np.ndarray:
    """A plain color with a soft light-to-dark slope, like uneven room light."""
    direction = rng.uniform(0, 2 * math.pi)
    strength = rng.uniform(0, 20)
    y, x = np.mgrid[-1 : 1 : config.height * 1j, -1 : 1 : config.width * 1j]
    slope = (x * math.cos(direction) + y * math.sin(direction)) * strength
    return color + slope[..., None]


def _draw_mask(points: np.ndarray, config: DatasetConfig) -> np.ndarray:
    big = Image.new("L", (config.width * SUPERSAMPLE, config.height * SUPERSAMPLE), 0)
    corners = [(float(x), float(y)) for x, y in points * SUPERSAMPLE]
    ImageDraw.Draw(big).polygon(corners, fill=255)
    small = big.resize((config.width, config.height), Image.Resampling.BOX)
    return np.asarray(small, dtype=float) / 255
