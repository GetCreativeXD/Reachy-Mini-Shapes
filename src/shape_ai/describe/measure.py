"""Measure facts about the thing in the picture: colors, print, size, place and tilt.

Nothing is learned here. These are plain calculations with pixels, so they can be checked,
and the robot can state them as facts. What the networks say is only a guess.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .locate import SIDE, Thing, edge_share

MIN_SHARE = 0.12  # a color on less than 12% of the thing is not mentioned
MAX_COLORS = 3
MANY_EDGES = 0.20  # with more edge pixels than this, there is a busy print on the thing
FEW_EDGES = 0.04

# Colors by their place on the color wheel. OpenCV counts from 0 to 179, and red is at both ends.
WHEEL = [
    (7, "red"), (19, "orange"), (33, "yellow"), (85, "green"), (128, "blue"), (150, "purple"),
    (170, "pink"), (180, "red"),
]
COLORS = ["black", "gray", "white", "brown", "light brown", *dict.fromkeys(name for _, name in WHEEL)]


@dataclass(frozen=True)
class Facts:
    colors: tuple[tuple[str, float], ...]  # the colors with their share, largest first
    edges: float  # share of the surface where the brightness jumps: 0 is perfectly plain
    size: float  # share of the view that the thing covers
    x: float  # the middle of the thing: 0 is the left edge of the view, 1 the right edge
    y: float  # 0 is the top
    ratio: float  # long side divided by short side, however it is turned
    tall: bool  # the long side goes up and down
    tilt: float  # degrees from straight, between -45 and 45. Above 0: the top leans right

    @property
    def is_plain(self) -> bool:
        return self.edges < FEW_EDGES

    @property
    def is_busy(self) -> bool:
        return self.edges > MANY_EDGES


def remove_lamp_color(view: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Make up for warm lamps, which turn a white card into a light orange one.

    If the whole room looks orange, the light probably is. So we weaken the colors that the
    room has too much of. We only do that halfway: a wooden wall really is orange.
    """
    room = view.reshape(-1, 3).mean(axis=0) + 1
    if not room[0] > room[1] > room[2]:  # only lamp light: most red, least blue
        return pixels
    gains = np.clip((room.mean() / room) ** 0.5, 0.8, 1.2)
    return np.clip(pixels * gains, 0, 255).astype(np.uint8)


def color_names(pixels: np.ndarray) -> np.ndarray:
    """The place in COLORS for each RGB pixel. pixels has the shape (count, 3)."""
    hue, pure, bright = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2HSV)[0].astype(int).T
    names = np.array([COLORS.index(name) for _, name in WHEEL])
    result = names[np.searchsorted([end for end, _ in WHEEL], hue, side="right")]

    def rename(where: np.ndarray, name: str) -> None:
        result[where] = COLORS.index(name)

    # Brown is a dark or dusty orange, and pink is a light red.
    warm = (hue >= 7) & (hue < 26)
    rename(warm & ((bright < 170) | (pure < 120)), "brown")
    rename(warm & (bright >= 185) & (pure < 120), "light brown")
    red = (hue < 7) | (hue >= 170)
    rename(red & (pure < 140) & (bright > 170), "pink")
    rename((hue >= 150) & (hue < 170) & (bright < 120), "purple")  # there is no dark pink
    # pure: 0 is gray, 255 a pure color.
    pale = pure < 55
    rename(pale, "gray")
    rename(pale & (bright > 160), "white")
    rename((bright < 42) | (bright < 75) & (pure < 85), "black")
    return result


def measure(thing: Thing) -> Facts:
    mask = thing.mask.astype(np.uint8)
    left, top, right, bottom = thing.box
    # Stay away from the border of the thing: there are fingers and background.
    layer = max(1, int(0.05 * max(right - left, bottom - top)))
    inside = cv2.erode(mask, np.ones((layer, layer), np.uint8), borderValue=0) > 0
    if thing.is_drawing or not inside.any():
        inside = thing.mask
    pixels = cv2.GaussianBlur(thing.view, (5, 5), 0)[inside]
    if not thing.is_flat_picture:
        pixels = remove_lamp_color(thing.view, pixels)
    shares = np.bincount(color_names(pixels), minlength=len(COLORS)) / len(pixels)
    order = shares.argsort()[::-1][:MAX_COLORS]
    colors = tuple((COLORS[i], float(shares[i])) for i in order if shares[i] >= MIN_SHARE)

    outline, *_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = cv2.convexHull(np.vstack(outline))
    ratio, tall, tilt = _pose(outline)
    return Facts(
        colors=colors,
        edges=edge_share(thing.view, inside),
        size=float(cv2.contourArea(outline) / SIDE**2),
        x=(left + right) / 2 / SIDE,
        y=(top + bottom) / 2 / SIDE,
        ratio=ratio,
        tall=tall,
        tilt=tilt,
    )


def _pose(outline: np.ndarray) -> tuple[float, bool, float]:
    """Side ratio, whether it stands up, and tilt, from the tightest box around the outline."""
    corners = cv2.boxPoints(cv2.minAreaRect(outline))
    long, short = sorted(
        (corners[1] - corners[0], corners[2] - corners[1]), key=np.linalg.norm, reverse=True
    )
    ratio = np.linalg.norm(long) / max(np.linalg.norm(short), 1e-6)
    # A quarter turn makes a box look straight again, so the tilt starts over every 90 degrees.
    angle = np.degrees(np.arctan2(long[1], long[0]))
    return float(ratio), bool(abs(long[1]) > abs(long[0])), float((angle + 45) % 90 - 45)
