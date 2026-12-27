"""Turn an image of any size into the fixed size a model needs.

Use the same functions for training images, webcam frames and, later, the
robot's camera. If training and prediction prepare images differently, the
model sees something at prediction time that it never learned from.
"""

import numpy as np
from PIL import Image

# Large enough that a thin pen line on a page is still visible.
DEFAULT_SIZE = 160


def letterbox(image: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Fit an RGB uint8 image inside a size x size square without stretching.

    Squashing 160x120 straight to 160x160 would shrink the width more than the
    height, and a square would turn into a rectangle. Instead we shrink both
    sides by the same factor and fill the empty strips. The fill is the typical
    color of the image border, so the strips do not add strong fake edges.
    """
    _check(image)
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = Image.fromarray(image).resize(
        (new_width, new_height), Image.Resampling.BILINEAR
    )

    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    fill = np.median(border, axis=0).astype(np.uint8)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = np.asarray(resized)
    return canvas


def center_square(image: np.ndarray) -> np.ndarray:
    """Cut the largest square out of the middle of a camera picture.

    A webcam picture is much wider than tall. Fitted into 160x160 as a whole, it would be
    only 90 pixels tall, and a held-up shape would get very few of them. The sides of
    the picture mostly show the room, so we leave them out.
    """
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return image[top : top + side, left : left + side]


def to_model_input(image: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Letterbox, scale 0-255 to 0-1, and reorder to (channels, height, width).

    PyTorch expects the color channel first. torch.from_numpy(result) works.
    """
    scaled = letterbox(image, size).astype(np.float32) / 255
    return np.ascontiguousarray(scaled.transpose(2, 0, 1))


def _check(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            "expected an RGB uint8 image of shape (height, width, 3), "
            f"got shape {image.shape} and type {image.dtype}"
        )
