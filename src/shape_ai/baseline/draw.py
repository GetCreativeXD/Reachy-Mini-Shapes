"""Draw what the baseline found on top of the picture."""

from __future__ import annotations

import cv2
import numpy as np

from shape_ai.baseline.opencv_shapes import ShapeResult

OUTLINE = (255, 0, 255)  # magenta, rarely found in real scenes
BOX = (255, 255, 255)


def annotate(image: np.ndarray, result: ShapeResult) -> np.ndarray:
    """Return a copy with the outline, bounding box and label drawn on it.

    The label goes in a strip above the picture so it never hides the shape.
    """
    height, width = image.shape[:2]
    # Enlarge small pictures so the text is readable.
    zoom = max(1, round(480 / width))
    size = (width * zoom, height * zoom)
    picture = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)

    if result.contour is not None and result.box is not None:
        x, y, box_width, box_height = (value * zoom for value in result.box)
        cv2.rectangle(picture, (x, y), (x + box_width, y + box_height), BOX, 1)
        cv2.drawContours(picture, [result.contour * zoom], -1, OUTLINE, 2)

    strip = np.full((36, picture.shape[1], 3), 255, dtype=np.uint8)
    text = f"{result.label}: {result.reason}"
    cv2.putText(
        strip, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
    )
    return np.vstack([strip, picture])
