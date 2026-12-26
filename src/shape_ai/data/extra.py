"""Draw the extra training images: outlined shapes, and things that are not our shapes.

They live in their own folder, data/extra. The original dataset in data/shapes is
never changed, so scores measured on it stay comparable.
"""

from collections.abc import Iterator
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import CLASS_NAMES, SPLIT_NAMES, UNKNOWN_NAME, DatasetConfig
from .generator import (
    _area,
    _background,
    _draw_mask,
    _outline,
    _pick_colors,
    _place,
    _rotate,
)

EXTRA_SEED = 1042  # different from the main dataset, so no picture appears in both

# Things the model should answer "I'm not sure" to. It trains on these...
TRAINED_KINDS: tuple[str, ...] = (
    "pentagon", "hexagon", "star", "cross", "half_circle", "l_shape", "ellipse",
    "blob", "empty",
)
# ...but never sees these. They appear in the test images only, and show whether it
# learned "not one of my four shapes" or just memorized the list above.
HELD_OUT_KINDS: tuple[str, ...] = ("heart", "arrow", "crescent", "trapezoid")

# Images per kind in each split.
OUTLINED_COUNTS = {"train": 120, "validation": 30, "test": 30}
UNKNOWN_COUNTS = {"train": 50, "validation": 12, "test": 30}
OUTLINED_UNKNOWN_SHARE = 0.3  # otherwise "is only an outline" would mean "known"


def draw_extra(kind: str, split: str, index: int, outlined: bool | None = None) -> np.ndarray:
    """Draw picture number `index` of this kind and split. Same input, same picture."""
    kinds = (*CLASS_NAMES, *TRAINED_KINDS, *HELD_OUT_KINDS)
    rng = np.random.default_rng(
        [EXTRA_SEED, SPLIT_NAMES.index(split), kinds.index(kind), index]
    )
    config = DatasetConfig()
    background, color = _pick_colors(rng, config.min_contrast)
    canvas = _background(rng, background, config)

    if kind != "empty":
        points = _outline(rng, kind, config)[0] if kind in CLASS_NAMES else _unknown(rng, kind)
        points = (points - points.mean(axis=0)) / math.sqrt(_area(points))  # area 1
        points = _rotate(
            points * rng.uniform(config.min_size, config.max_size), rng.uniform(0, 360)
        )
        points = _shrink_to_fit(points, config)
        mask = _draw_mask(_place(rng, points, config)[0], config)
        if outlined is None:
            outlined = kind not in CLASS_NAMES and rng.random() < OUTLINED_UNKNOWN_SHARE
        if outlined:
            mask = _keep_outline(mask, thickness=int(rng.integers(2, 6)))
        canvas = canvas * (1 - mask[..., None]) + color * mask[..., None]

    canvas = canvas + rng.normal(0, 1, canvas.shape) * rng.uniform(0, config.max_noise)
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def _keep_outline(mask: np.ndarray, thickness: int) -> np.ndarray:
    """Remove the inside of a filled shape, like a pen drawing on paper."""
    size = 2 * thickness + 1
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return mask - cv2.erode(mask, brush)


def _shrink_to_fit(points: np.ndarray, config: DatasetConfig) -> np.ndarray:
    """Long, thin shapes can be larger than the image. Make those smaller."""
    room = np.array([config.width, config.height]) - 2 * config.margin - 2
    return points * min(1.0, float((room / np.ptp(points, axis=0)).min()))


def _unknown(rng: np.random.Generator, kind: str) -> np.ndarray:
    """Corner points of a shape that is none of our four. Size does not matter here."""
    if kind == "pentagon":
        return _ring(5)
    if kind == "hexagon":
        return _ring(6)
    if kind == "star":
        tips = int(rng.integers(4, 8))
        radii = np.where(np.arange(2 * tips) % 2, rng.uniform(0.35, 0.6), 1.0)
        return _ring(2 * tips) * radii[:, None]
    if kind == "blob":  # a random wobbly outline
        angles = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        radii = np.ones_like(angles)
        for waves in range(2, 6):
            radii += rng.uniform(0.08, 0.2) * np.sin(waves * angles + rng.uniform(0, 6.28))
        return _ring(120) * radii[:, None]
    if kind == "ellipse":
        return _ring(120) * [rng.uniform(1.5, 2.5), 1]
    if kind == "half_circle":
        angles = np.linspace(0, math.pi, 60)
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if kind == "crescent":
        angles = np.linspace(0, math.pi, 60)
        outer = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        inner = outer[::-1] * [1, rng.uniform(0.3, 0.6)]
        return np.concatenate([outer, inner[1:-1]])
    if kind == "heart":
        t = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return np.stack([16 * np.sin(t) ** 3, y], axis=1)
    if kind == "trapezoid":  # the short side is clearly shorter than the long one
        top = rng.uniform(0.3, 0.6)
        return np.array([[-1, 0], [1, 0], [top, 1.2], [-top, 1.2]])

    arm = rng.uniform(0.25, 0.4)  # thickness of the arms of the remaining shapes
    if kind == "cross":
        a = arm
        return np.array(
            [[a, 1], [a, a], [1, a], [1, -a], [a, -a], [a, -1],
             [-a, -1], [-a, -a], [-1, -a], [-1, a], [-a, a], [-a, 1]]
        )
    if kind == "l_shape":
        a = 2 * arm
        return np.array([[0, 0], [2, 0], [2, a], [a, a], [a, 2], [0, 2]])
    if kind == "arrow":
        return np.array(
            [[-1, -arm], [0.2, -arm], [0.2, -0.8], [1.2, 0], [0.2, 0.8], [0.2, arm], [-1, arm]]
        )
    raise ValueError(f"unknown kind {kind!r}")


def _ring(count: int) -> np.ndarray:
    """`count` points spread evenly on a circle."""
    angles = np.linspace(0, 2 * math.pi, count, endpoint=False)
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def iter_extra() -> Iterator[tuple[str, np.ndarray]]:
    """Yield (relative path, image). The folder is the label, the file name the kind."""
    for split in SPLIT_NAMES:
        for name in CLASS_NAMES:
            for index in range(OUTLINED_COUNTS[split]):
                image = draw_extra(name, split, index, outlined=True)
                yield f"{split}/{name}/outlined_{name}_{index:04d}.png", image
        kinds = TRAINED_KINDS + (HELD_OUT_KINDS if split == "test" else ())
        for kind in kinds:
            for index in range(UNKNOWN_COUNTS[split]):
                image = draw_extra(kind, split, index)
                yield f"{split}/{UNKNOWN_NAME}/{kind}_{index:04d}.png", image


def kind_of(path: Path) -> str:
    """ "star_0003.png" -> "star" """
    return path.stem.rsplit("_", 1)[0]


def write_extra(output: Path) -> tuple[int, str]:
    """Write all extra images. Returns how many, and a code identifying the set."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose another folder")
    digest, count = hashlib.sha256(), 0
    for path, image in iter_extra():
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(output / path)
        digest.update(path.encode())
        digest.update(image.tobytes())
        count += 1
    info = {"seed": EXTRA_SEED, "images": count, "fingerprint": digest.hexdigest()}
    (output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    return count, info["fingerprint"]


def write_extra_preview(path: Path, columns: int = 8) -> None:
    """Draw a grid with one row per kind."""
    rows = [(name, True) for name in CLASS_NAMES]
    rows += [(kind, None) for kind in TRAINED_KINDS + HELD_OUT_KINDS]
    lines = [
        np.hstack([draw_extra(kind, "test", i, outlined)[::2, ::2] for i in range(columns)])
        for kind, outlined in rows
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(lines)).save(path)
