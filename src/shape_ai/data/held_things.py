"""Practice pictures for the sentence writer: a person holds something up to the camera.

The writer learned from everyday photos. Few of them look like a webcam picture, and it wrote
about video games when it should have seen a cup. So we make such pictures ourselves, with
scissors and glue as in held.py, and we know the true sentence because we made the picture:

    face or room + arm and hand + thing cut out of a COCO photo -> "a person holding a red cup"
    face or room + arm and hand + printed card, box or disc     -> "... with a dog on it"
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from shape_ai.describe.measure import COLORS, color_names

from .held import (
    Photos, _blend, _draw_fingers, _held_corners, _paste, _paste_fingertips,
    _paste_hand, _piece,
)
from .scenes import SIZE, _camera

# COCO's name for a thing, and what people call it.
THINGS = {
    "bottle": ("a bottle",), "wine glass": ("a wine glass", "a glass"),
    "cup": ("a cup", "a cup", "a mug"), "fork": ("a fork",), "knife": ("a knife",),
    "spoon": ("a spoon",), "bowl": ("a bowl",), "banana": ("a banana",), "apple": ("an apple",),
    "sandwich": ("a sandwich",), "orange": ("an orange",), "broccoli": ("a piece of broccoli",),
    "carrot": ("a carrot",), "hot dog": ("a hot dog",), "pizza": ("a pizza",),
    "donut": ("a donut",), "cake": ("a piece of cake",), "mouse": ("a computer mouse",),
    "remote": ("a remote control", "a remote"), "keyboard": ("a keyboard",),
    "cell phone": ("a cell phone", "a phone"), "book": ("a book",), "clock": ("a clock",),
    "vase": ("a vase",), "scissors": ("a pair of scissors",), "teddy bear": ("a teddy bear",),
    "toothbrush": ("a toothbrush",), "frisbee": ("a frisbee",), "sports ball": ("a ball",),
    "handbag": ("a bag",), "tie": ("a tie",), "stop sign": ("a stop sign",),
}
# Things that people print on cups, cards and boxes.
PRINTS = (
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "car", "airplane", "bus", "train", "truck", "boat", "motorcycle", "bicycle", "banana",
    "apple", "teddy bear", "umbrella", "pizza", "person",
)
PLURALS = {"sheep": "sheep", "bus": "buses", "person": "people"}  # the others only get an s
PRINTABLE = {"cup", "book", "bottle", "bowl", "vase"}  # a print on them looks natural
FLAT_THINGS = {
    "rectangle": ("a card", "a box", "a book", "a case"),
    "square": ("a square card", "a square box", "a coaster"),
    "circle": ("a round coaster", "a round object", "a disc"),
}
ENDINGS = ("", "", " in their hand", " up to the camera")


FACES = 0.7  # how many pictures have a person close behind the thing, as at a webcam


@dataclass(frozen=True)
class CutOut:
    kind: str  # COCO's name
    picture: np.ndarray  # RGBA


def make_held_thing(
    rng: np.random.Generator, photos: Photos, things: Sequence[CutOut], prints: Sequence[CutOut]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return a picture, the mask of the thing, and true sentences about it."""
    has_face = rng.random() < FACES
    picture = _piece(rng, photos["face" if has_face else "room"], SIZE, SIZE, smallest=0.55)
    size = rng.uniform(0.35, 0.68) * SIZE
    center = SIZE / 2 + rng.uniform(-0.1, 0.1, 2) * SIZE
    if rng.random() < 0.3:
        shape = str(rng.choice(list(FLAT_THINGS)))
        corners = _held_corners(rng, shape, size)
        name = str(rng.choice(FLAT_THINGS[shape]))
        cut = None
    else:
        cut = _turn(rng, things[int(rng.integers(len(things)))], size)
        rows, columns = cut.picture.shape[:2]
        x, y = columns / 2, rows / 2
        corners = np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
        name = str(rng.choice(THINGS[cut.kind]))
    low, high = corners.min(axis=0), corners.max(axis=0)
    center = np.clip(center, 2 - low, np.maximum(SIZE - 2 - high, 2 - low))

    real_hand = rng.random() < 0.85
    if real_hand:
        grip = _paste_hand(rng, picture, corners, center, size, photos)
    if cut is None:
        mask, has_photo = _paste_card(rng, picture, corners + center, photos)
    else:
        mask, has_photo = _stick(picture, cut.picture, center), False
    color = None if has_photo else main_color(picture[mask > 127])
    details = [*ENDINGS, " in front of their face"] if has_face else list(ENDINGS)
    if (cut is None or cut.kind in PRINTABLE) and not has_photo and rng.random() < 0.5:
        print_ = prints[int(rng.integers(len(prints)))]
        copies = _stick_prints(rng, picture, mask, print_, 1 if rng.random() < 0.6 else 4)
        if copies > 1:
            many = PLURALS.get(print_.kind, print_.kind + "s")
            details = [f" with {many} on it", f" with pictures of {many} on it"]
        elif copies == 1:
            article = "an" if print_.kind[0] in "aeiou" else "a"
            details = [f" with {article} {print_.kind} on it",
                       f" with a picture of {article} {print_.kind} on it"]
    elif has_photo:
        details = [" with a picture on it"]
    if real_hand and rng.random() < 0.7:
        _paste_fingertips(rng, picture, corners, center, *grip)
    elif not real_hand:
        _draw_fingers(rng, picture, corners + center, center)
    return _camera(rng, picture), mask, _sentences(rng, name, color, details)


def main_color(pixels: np.ndarray) -> str | None:
    """The color of most of these pixels, or None if there are several."""
    if not len(pixels):
        return None
    shares = np.bincount(color_names(pixels), minlength=len(COLORS)) / len(pixels)
    return COLORS[int(shares.argmax())] if shares.max() > 0.6 else None


def _sentences(
    rng: np.random.Generator, name: str, color: str | None, details: list[str]
) -> list[str]:
    article, _, thing = name.partition(" ")
    colored = name
    if color and color != thing and thing.split()[0] not in ("piece", "pair", "stop"):
        colored = f"{'an' if color[0] in 'aeiou' else 'a'} {color} {thing}"
    result = []
    for _ in range(3):
        called = colored if rng.random() < 0.7 else name
        start = str(rng.choice(["a person holding", "a person holding up", "a person is holding"]))
        detail = str(rng.choice(details))
        if "holding up" in start:
            detail = detail.replace(" up to the camera", " to the camera")
        result.append(f"{start} {called}{detail}")
    return list(dict.fromkeys(result))


def _turn(rng: np.random.Generator, cut: CutOut, size: float) -> CutOut:
    """Resize, mirror and tilt a cut-out."""
    rows, columns = cut.picture.shape[:2]
    scale = min(size / math.sqrt(rows * columns), 0.85 * SIZE / max(rows, columns))
    angle = math.radians(rng.normal(0, 14))
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    turn = turn * scale
    width, height = np.ceil(np.abs(turn) @ [columns, rows]).astype(int)
    move = np.column_stack([turn, [width / 2, height / 2] - turn @ [columns / 2, rows / 2]])
    small = cv2.warpAffine(cut.picture, move, (int(width), int(height)), flags=cv2.INTER_AREA)
    # Mirroring would turn letters around, so only half as often as not.
    return CutOut(cut.kind, small[:, ::-1].copy() if rng.random() < 0.33 else small)


def _stick(picture: np.ndarray, cut: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Lay an RGBA cut-out on the picture, and return where it is."""
    rows, columns = cut.shape[:2]
    move = np.float32([[1, 0, center[0] - columns / 2], [0, 1, center[1] - rows / 2]])
    placed = cv2.warpAffine(cut, move, (SIZE, SIZE))
    _blend(picture, placed[..., :3], placed[..., 3])
    return placed[..., 3].copy()


def _paste_card(
    rng: np.random.Generator, picture: np.ndarray, corners: np.ndarray, photos: Photos
) -> tuple[np.ndarray, bool]:
    """A card with a photo on it, or in one color. Also tells which of the two."""
    if rng.random() < 0.4:
        return _paste(rng, picture, corners, photos["cover"]), True
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(mask, [np.int32((corners * 16).round())], 255, cv2.LINE_AA, shift=4)
    _blend(picture, np.full_like(picture, rng.integers(0, 256, 3)), mask)
    return mask, False


def _stick_prints(
    rng: np.random.Generator, picture: np.ndarray, mask: np.ndarray, print_: CutOut, most: int
) -> int:
    """Print one large picture on the thing, or up to `most` small ones. Returns how many fit."""
    free = (mask > 127).astype(np.uint8)
    smallest = (0.09 if most == 1 else 0.05) * SIZE
    size = None
    count = 0
    while count < most:
        # The point that is the farthest from the edge and from the other prints.
        depth = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        row, column = np.unravel_index(int(depth.argmax()), depth.shape)
        if size is None:
            size = rng.uniform(1.3, 1.8) * float(depth.max()) * (1 if most == 1 else 0.55)
        if depth.max() < smallest or 1.8 * depth.max() < size:
            break
        scale = min(1.0, size / max(print_.picture.shape[:2]))
        small = cv2.resize(
            print_.picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        printed = _stick(picture, small, np.array([column, row], float))
        free[cv2.dilate(printed, np.ones((3, 3), np.uint8)) > 40] = 0
        count += 1
    return count
