"""Recognise one shape in an image by outlining it and counting its corners.

The steps, in order:

    image -> mask -> contour -> corners and side ratio -> label

This is the "baseline": a simple method whose score a trained model must beat.
A person wrote every rule and number below. In the PyTorch step, the model will
work out its own rules from labelled examples instead.

Images are NumPy arrays in RGB order with shape (height, width, 3) and values
0 to 255. OpenCV's own cv2.imread returns BGR, so convert after using it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN = "unknown"


@dataclass(frozen=True)
class BaselineSettings:
    """Every hand-picked number, kept in one place so it is easy to experiment."""

    # Blur strength. Smooths away speckle, but too much blur rounds off corners.
    blur_size: int = 5
    # The shape must differ from the background by this many colour levels.
    min_contrast: float = 12.0
    # The shape must cover at least / at most this share of the image.
    min_area_fraction: float = 0.01
    max_area_fraction: float = 0.90
    # Contour area / hull area. Low values mean dents, as in a star or a blob.
    min_solidity: float = 0.90
    # How far (as a share of the perimeter) the outline may be simplified.
    # Bigger removes more corners, smaller keeps more wobbles.
    corner_tolerance: float = 0.03
    # 1.0 is a perfect circle. A square scores about 0.79, a hexagon about 0.91.
    min_circularity: float = 0.88
    # Share of the tightest rotated box a 4-cornered shape must fill. This
    # rejects slanted shapes such as a trapezium.
    min_box_fill: float = 0.85
    # Long side / short side. Below this a box is a square, above, a rectangle.
    square_ratio_limit: float = 1.2


@dataclass(frozen=True)
class ShapeResult:
    """The answer plus the measurements behind it, so mistakes can be explained."""

    label: str
    reason: str
    corners: int = 0
    side_ratio: float = 0.0
    circularity: float = 0.0
    contour: np.ndarray | None = None

    @property
    def box(self) -> tuple[int, int, int, int] | None:
        """Where the region is: left, top, width, height in pixels.

        This upright "bounding box" is the usual way to report a location. It
        is None when no region was found. x grows rightwards and y downwards.
        """
        if self.contour is None:
            return None
        left, top, width, height = cv2.boundingRect(self.contour)
        return left, top, width, height


def estimate_background(image: np.ndarray) -> np.ndarray:
    """Guess what the picture would look like with the shape removed.

    We assume the outer edge of the image shows only background. We then fit
    value = a*x + b*y + c to those edge pixels, separately for red, green and
    blue. That is linear regression, and it copes with a background that gets
    gradually brighter across the image.
    """
    height, width = image.shape[:2]
    rows, columns = np.mgrid[0:height, 0:width]
    # One row per pixel: its x, its y, and a 1 that lets the fit learn "c".
    positions = np.stack(
        [columns / width, rows / height, np.ones((height, width))], axis=-1
    )

    is_edge = np.ones((height, width), dtype=bool)
    is_edge[3:-3, 3:-3] = False

    weights, *_ = np.linalg.lstsq(
        positions[is_edge], image[is_edge].astype(np.float64), rcond=None
    )
    return positions @ weights


def make_mask(image: np.ndarray, settings: BaselineSettings) -> np.ndarray | None:
    """Return a black and white image with the shape in white, or None.

    Measuring distance from the background, not brightness, means the same code
    works for a light shape on dark and a dark shape on light.
    """
    blurred = cv2.GaussianBlur(image, (settings.blur_size, settings.blur_size), 0)
    difference = blurred.astype(np.float64) - estimate_background(blurred)
    distance = np.linalg.norm(difference, axis=2)

    # Otsu's method picks the cut-off that best splits pixels into two groups.
    distance_8bit = np.clip(distance, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(
        distance_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Otsu always finds two groups, even in pure noise, so check that the
    # groups really are different before trusting the mask.
    inside = mask > 0
    if not inside.any() or inside.all():
        return None
    contrast = distance[inside].mean() - distance[~inside].mean()
    return mask if contrast >= settings.min_contrast else None


def classify_shape(
    image: np.ndarray, settings: BaselineSettings = BaselineSettings()
) -> ShapeResult:
    """Label the largest shape in an RGB image, or return "unknown"."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image with shape (height, width, 3)")

    mask = make_mask(image, settings)
    if mask is None:
        return ShapeResult(UNKNOWN, "nothing stands out from the background")

    # A contour is the list of points along the border of a white region.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    area_fraction = area / mask.size
    if not settings.min_area_fraction <= area_fraction <= settings.max_area_fraction:
        return ShapeResult(UNKNOWN, "the region is too small or too large")

    # The hull is the outline a rubber band would make around the shape. All
    # four of our shapes have no dents, so their hull and contour nearly match.
    hull = cv2.convexHull(contour)
    if area / cv2.contourArea(hull) < settings.min_solidity:
        return ShapeResult(UNKNOWN, "the outline has dents", contour=contour)

    # Simplify the outline to a few straight lines, then count the corners.
    perimeter = cv2.arcLength(hull, True)
    polygon = cv2.approxPolyDP(hull, settings.corner_tolerance * perimeter, True)
    corners = len(polygon)

    # For a given perimeter a circle encloses the most area, giving 1.0 here.
    circularity = 4 * np.pi * cv2.contourArea(hull) / perimeter**2

    # The tightest box at any angle, so rotation does not change the side ratio.
    _, (side_a, side_b), _ = cv2.minAreaRect(hull)
    side_ratio = max(side_a, side_b) / max(min(side_a, side_b), 1e-6)
    box_fill = cv2.contourArea(hull) / max(side_a * side_b, 1e-6)

    if corners == 3:
        label, reason = "triangle", "3 corners"
    elif corners == 4 and box_fill < settings.min_box_fill:
        label, reason = UNKNOWN, "4 corners, but they are not square corners"
    elif corners == 4 and side_ratio < settings.square_ratio_limit:
        label, reason = "square", "4 corners and nearly equal sides"
    elif corners == 4:
        label, reason = "rectangle", "4 corners and one longer side"
    elif corners >= 7 and circularity >= settings.min_circularity:
        label, reason = "circle", "many corners on a round outline"
    else:
        label, reason = UNKNOWN, f"{corners} corners fit none of the four shapes"

    return ShapeResult(label, reason, corners, side_ratio, circularity, contour)
