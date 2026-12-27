"""Make practice pictures of printed objects held up in front of real rooms.

Ben's game case, card box and Blu-ray box all got "I'm not sure". They have busy covers,
fingers on their edges, and a person and a full room behind them. The drawn pictures in
data/scenes are much simpler, and in most photos of objects nobody holds the object.

So we combine two photos, as with scissors and glue:

    photo of a room -> shape cut out of another photo -> fingers -> light -> camera

We know the label and the exact outline, because we choose the shape that we cut. The photos
are listed in background_photos.csv. A photo is used in one split only. The pictures train
the outline finder, see docs/outline_finder.md.
"""

from collections.abc import Iterator, Sequence
import math
from pathlib import Path

import cv2
import numpy as np

from .config import CLASS_NAMES, SPLIT_NAMES, UNKNOWN_NAME, DatasetConfig
from .extra import TRAINED_KINDS, _unknown
from .generator import LUMA, _area, _outline, _rotate
from .scenes import SIZE, _camera, _draw_hand, _skin, _tilt

HELD_SEED = 3042  # different from the other sets
NOTHING_HELD = "nothing"  # a room and perhaps a hand; its label is unknown
HELD_KINDS: tuple[str, ...] = (*(k for k in TRAINED_KINDS if k != "empty"), NOTHING_HELD)

# Pictures per kind in data/held, the test pictures.
SHAPE_COUNT, UNKNOWN_COUNT, NOTHING_COUNT = 60, 6, 30

MIN_HELD_RATIO, MAX_HELD_RATIO = 1.18, 2.0  # card box, game case, phone
PLAIN_SHARE = 0.25  # how many objects have one color instead of a print
MIN_EDGE_CONTRAST = 14.0  # brightness gap between an object and the room around it


def make_held(
    kind: str,
    split: str,
    index: int,
    rooms: Sequence[np.ndarray],
    covers: Sequence[np.ndarray],
) -> np.ndarray:
    """Make picture number `index`. The same photos and numbers give the same picture."""
    return make_held_and_mask(kind, split, index, rooms, covers)[0]


def make_held_and_mask(
    kind: str,
    split: str,
    index: int,
    rooms: Sequence[np.ndarray],
    covers: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Also return the mask: 255 where the object is, 0 elsewhere.

    The mask covers the whole object, also the parts behind the fingers.
    """
    kinds = (*CLASS_NAMES, *HELD_KINDS)
    rng = np.random.default_rng([HELD_SEED, SPLIT_NAMES.index(split), kinds.index(kind), index])
    picture = _piece(rng, rooms, SIZE, SIZE, smallest=0.55)
    size = rng.uniform(0.3, 0.68) * SIZE
    center = SIZE / 2 + rng.uniform(-0.13, 0.13, 2) * SIZE
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    if kind != NOTHING_HELD:
        corners = _held_corners(rng, kind, size)
        # Move it back if a part would be outside the picture.
        low, high = corners.min(axis=0), corners.max(axis=0)
        center = np.clip(center, 4 - low, SIZE - 4 - high)
        # A cover shows a print. Sometimes it is a piece of any other photo.
        photos = covers if rng.random() < 0.7 else rooms
        mask = _paste(rng, picture, corners + center, photos)
        size = float(np.mean(high - low))
    if kind != NOTHING_HELD and rng.random() < 0.8:
        _draw_fingers(rng, picture, corners + center, center)
    elif rng.random() < 0.6:
        _draw_hand(rng, picture, center, size)
    return _camera(rng, picture), mask


def _held_corners(rng: np.random.Generator, kind: str, size: float) -> np.ndarray:
    """The outline around (0, 0): turned a little, tilted, and `size` pixels large."""
    if kind == "rectangle":
        ratio = rng.uniform(MIN_HELD_RATIO, MAX_HELD_RATIO)
        points = np.array([[-1, -ratio], [1, -ratio], [1, ratio], [-1, ratio]])
        points = points if rng.random() < 0.6 else points[:, ::-1]  # standing or lying
    elif kind == "square":
        points = np.array([[-1.0, -1], [1, -1], [1, 1], [-1, 1]])
    elif kind in CLASS_NAMES:
        points = _outline(rng, kind, DatasetConfig())[0]
    else:
        points = _unknown(rng, kind)
    points = (points - points.mean(axis=0)) / math.sqrt(_area(points))
    # People mostly hold a box upright, and a triangle or star any way round.
    upright = kind in ("rectangle", "square") and rng.random() < 0.75
    points = _rotate(points * size, rng.normal(0, 7) if upright else rng.uniform(0, 360))
    points *= min(1.0, 0.86 * SIZE / float(np.ptp(points, axis=0).max()))
    # Tilt squares less, so that they do not look like our shortest rectangles.
    most = 12 if kind == "square" else 24
    return _tilt(points, *rng.uniform(-most, most, 2))


def _piece(
    rng: np.random.Generator,
    photos: Sequence[np.ndarray],
    width: int,
    height: int,
    smallest: float,
) -> np.ndarray:
    """Cut a random piece out of a random photo, and make it this size."""
    photo = photos[int(rng.integers(len(photos)))]
    rows, columns = photo.shape[:2]
    fit = min(columns / width, rows / height) * rng.uniform(smallest, 1)
    cut_width, cut_height = max(8, int(width * fit)), max(8, int(height * fit))
    left = int(rng.integers(0, columns - cut_width + 1)) if columns > cut_width else 0
    top = int(rng.integers(0, rows - cut_height + 1)) if rows > cut_height else 0
    piece = photo[top : top + cut_height, left : left + cut_width]
    if rng.random() < 0.5:
        piece = piece[:, ::-1]
    return cv2.resize(piece, (width, height), interpolation=cv2.INTER_AREA).copy()


def _paste(
    rng: np.random.Generator,
    picture: np.ndarray,
    corners: np.ndarray,
    photos: Sequence[np.ndarray],
) -> np.ndarray:
    """Cover the outline with a print or one color, and stick it on the picture."""
    left, top = np.floor(corners.min(axis=0)).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int) + 1
    left, top = max(0, left), max(0, top)
    right, bottom = min(SIZE, right), min(SIZE, bottom)
    if rng.random() < PLAIN_SHARE:
        print_ = np.empty((bottom - top, right - left, 3), dtype=float)
        print_[:] = rng.uniform(0, 255, 3)
    else:
        print_ = _piece(rng, photos, right - left, bottom - top, smallest=0.7).astype(float)
        print_ = print_ * rng.uniform(0.6, 1.15)

    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    outline = np.int32((corners * 16).round())
    cv2.fillPoly(mask, [outline], 255, cv2.LINE_AA, shift=4)
    if rng.random() < 0.35:  # round corners
        radius = 2 * int(rng.integers(2, 6)) + 1
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
        )
    inside = mask[top:bottom, left:right] > 127
    if not inside.any():
        return mask
    # If the object has the same brightness as the room around it, even you would miss it.
    ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 127
    around = float((picture[ring & (mask < 128)] @ LUMA).mean())
    gap = float((print_[inside] @ LUMA).mean()) - around
    if abs(gap) < MIN_EDGE_CONTRAST:
        print_ += math.copysign(MIN_EDGE_CONTRAST * 2, gap)
    if rng.random() < 0.4:  # light shining on plastic
        rows, columns = np.mgrid[-1 : 1 : (bottom - top) * 1j, -1 : 1 : (right - left) * 1j]
        angle = rng.uniform(0, math.pi)
        distance = columns * math.cos(angle) + rows * math.sin(angle) - rng.uniform(-0.8, 0.8)
        shine = rng.uniform(20, 110) * np.exp(-((distance / rng.uniform(0.08, 0.4)) ** 2))
        print_ += shine[..., None]

    share = mask[top:bottom, left:right, None] / 255.0
    area = picture[top:bottom, left:right]
    area[:] = np.clip(area * (1 - share) + print_ * share, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:  # the border of a case or box
        cv2.polylines(picture, [outline], True, rng.uniform(0, 255, 3).tolist(),
                      int(rng.integers(1, 4)), cv2.LINE_AA, shift=4)
    return mask


def _draw_fingers(
    rng: np.random.Generator, picture: np.ndarray, corners: np.ndarray, center: np.ndarray
) -> None:
    """A hand from outside, with one to four fingers over the edge of the object."""
    skin = _skin(rng)
    side = rng.uniform(-0.25, 1.25) * math.pi  # hardly ever from above
    away = np.array([math.cos(side), math.sin(side)])
    across = np.array([-away[1], away[0]])
    # How far the edge is from the center in this direction.
    edge = float(((corners - center) @ away).max()) * rng.uniform(0.75, 1)
    width = rng.uniform(0.05, 0.09) * SIZE
    palm = center + away * (edge + 2.6 * width) + across * rng.uniform(-0.2, 0.2) * SIZE
    cv2.line(picture, np.intp(palm).tolist(), np.intp(palm + away * SIZE).tolist(),
             (skin * 0.92).tolist(), int(3.2 * width), cv2.LINE_AA)
    count = int(rng.integers(1, 5))
    for finger in range(count):
        offset = (finger - (count - 1) / 2) * 1.05 * width
        tip = palm - away * (2.6 + rng.uniform(0.2, 2.2)) * width + across * offset
        start = palm + across * offset
        for color, thick in ((skin * 0.72, width), (skin * rng.uniform(0.93, 1.03), 0.84 * width)):
            cv2.line(picture, np.intp(start).tolist(), np.intp(tip).tolist(),
                     np.clip(color, 0, 255).tolist(), max(2, int(thick)), cv2.LINE_AA)


def plan_held(shapes: int, unknown: int, nothing: int) -> list[tuple[str, int]]:
    """List (kind, index) for this many pictures of each shape, unknown kind and empty hand."""
    counts = dict.fromkeys(CLASS_NAMES, shapes) | dict.fromkeys(HELD_KINDS, unknown)
    counts[NOTHING_HELD] = nothing
    return [(kind, index) for kind, count in counts.items() for index in range(count)]


def iter_held(
    photos: dict[str, dict[str, list[np.ndarray]]],
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (relative path, image) of the test pictures. photos comes from load_photos."""
    rooms, covers = photos["test"]["room"], photos["test"]["cover"]
    for kind, index in plan_held(SHAPE_COUNT, UNKNOWN_COUNT, NOTHING_COUNT):
        label = kind if kind in CLASS_NAMES else UNKNOWN_NAME
        picture = make_held(kind, "test", index, rooms, covers)
        yield f"test/{label}/{kind}_{index:04d}.png", picture


def load_photos(folder: Path) -> dict[str, dict[str, list[np.ndarray]]]:
    """Read data/backgrounds/<split>/<room or cover>_0000.png."""
    photos: dict[str, dict[str, list[np.ndarray]]] = {}
    for split in SPLIT_NAMES:
        photos[split] = {}
        for use in ("room", "cover"):
            paths = sorted((folder / split).glob(f"{use}_*.png"))
            if not paths:
                raise FileNotFoundError(f"no {use} photos in {folder / split}")
            images = [cv2.imread(str(path)) for path in paths]
            photos[split][use] = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
    return photos
