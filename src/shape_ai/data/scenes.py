"""Draw practice pictures that look a bit like a webcam: a shape held up in a busy room.

The pictures in data/shapes have a plain background. A webcam also sees furniture, a
face, a hand and uneven light. Each picture here is built up in that order:

    room -> shape (cut out, or drawn on a sheet of paper) -> hand -> light -> camera

Some pictures show a room without a shape. Their label is "unknown", so the model learns
that a busy background is not a shape. See docs/webcam_photos.md.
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
from .extra import HELD_OUT_KINDS, TRAINED_KINDS, _unknown
from .generator import LUMA, _area, _outline, _rotate

SCENE_SEED = 2042  # different from the other two sets, so no picture is shared
SIZE = 192  # square, like the middle of a webcam picture; the model gets 96x96
MIN_CONTRAST = 45.0  # brightness gap between a shape and what is right behind it

# A room with nothing held up. "empty" in data/extra is a plain color instead.
ROOM_ONLY = "room"
SCENE_KINDS: tuple[str, ...] = (*(k for k in TRAINED_KINDS if k != "empty"), ROOM_ONLY)

# Pictures per kind in each split. HELD_OUT_KINDS appear in the test split only.
SHAPE_COUNTS = {"train": 500, "validation": 60, "test": 60}
UNKNOWN_COUNTS = {"train": 70, "validation": 10, "test": 15}
ROOM_COUNTS = {"train": 340, "validation": 40, "test": 40}


def draw_scene(kind: str, split: str, index: int) -> np.ndarray:
    """Draw picture number `index` of this kind and split. Same input, same picture."""
    kinds = (*CLASS_NAMES, *TRAINED_KINDS, *HELD_OUT_KINDS, ROOM_ONLY)
    rng = np.random.default_rng(
        [SCENE_SEED, SPLIT_NAMES.index(split), kinds.index(kind), index]
    )
    picture = _room(rng)
    # Without a shape we still pick a spot, so an empty hand can be held up there.
    size = rng.uniform(0.25, 0.55) * SIZE
    center = SIZE / 2 + rng.uniform(-0.14, 0.14, 2) * SIZE
    if kind != ROOM_ONLY:
        config = DatasetConfig()
        points = _outline(rng, kind, config)[0] if kind in CLASS_NAMES else _unknown(rng, kind)
        points = (points - points.mean(axis=0)) / math.sqrt(_area(points))  # area 1
        points = _rotate(points * size, rng.uniform(0, 360))
        # Keep the whole shape in view, also when it is long and thin.
        points *= min(1.0, 0.74 * SIZE / float(np.ptp(points, axis=0).max()))
        _draw_held_shape(rng, picture, points, center)
    if rng.random() < 0.6:  # a hand is no clue: rooms without a shape get one too
        _draw_hand(rng, picture, center, size)
    return _camera(rng, picture)


# --- The room ----------------------------------------------------------------


def _room(rng: np.random.Generator) -> np.ndarray:
    """A wall with random things on it, usually out of focus."""
    room = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    room[:] = _color(rng)
    for _ in range(int(rng.integers(4, 28))):
        _draw_thing(rng, room)
    if rng.random() < 0.4:
        _draw_person(rng, room)
    blur = rng.uniform(0, 4)
    if blur > 0.4:
        room = cv2.GaussianBlur(room, (0, 0), blur)
    return room


def _draw_thing(rng: np.random.Generator, room: np.ndarray) -> None:
    """Something in the background. It may well be round or square, like a real clock."""
    x, y = (int(v) for v in rng.uniform(0, SIZE, 2))
    width, height = (int(v) for v in rng.uniform(0.04, 0.5, 2) * SIZE)
    angle = float(rng.choice([0, 0, rng.uniform(0, 180)]))  # most furniture is upright
    color = _color(rng).tolist()
    thickness = int(rng.choice([-1, -1, 2, 5]))  # -1 means filled
    what = rng.integers(0, 5)
    if what == 0:  # a box, book, screen or window
        corners = np.intp(cv2.boxPoints(((x, y), (width, height), angle)))
        cv2.drawContours(room, [corners], 0, color, thickness, cv2.LINE_AA)
    elif what == 1:  # a plate, lamp or plant pot
        cv2.ellipse(room, (x, y), (width // 2, height // 2), angle, 0, 360, color,
                    thickness, cv2.LINE_AA)
    elif what == 2:  # a cable, shelf or door frame
        end = tuple(int(v) for v in rng.uniform(0, SIZE, 2))
        cv2.line(room, (x, y), end, color, int(rng.integers(1, 9)), cv2.LINE_AA)
    elif what == 3:  # something with a messy outline: clothes, leaves
        corners = np.intp([x, y] + rng.normal(0, 0.12 * SIZE, (int(rng.integers(3, 9)), 2)))
        cv2.fillPoly(room, [corners], color, cv2.LINE_AA)
    else:  # stripes: books on a shelf, blinds
        step = int(rng.integers(5, 14))
        for left in range(x, min(SIZE, x + width), step):
            cv2.rectangle(room, (left, y), (left + step - 2, y + height),
                          _color(rng).tolist(), -1)


def _draw_person(rng: np.random.Generator, room: np.ndarray) -> None:
    """You, sitting behind the shape: shoulders, a head and hair, very simplified."""
    x = int(rng.uniform(0.15, 0.85) * SIZE)
    y = int(rng.uniform(0.15, 0.5) * SIZE)
    head = int(rng.uniform(0.12, 0.24) * SIZE)
    cv2.ellipse(room, (x, y + int(3.2 * head)), (int(2.3 * head), 2 * head), 0, 0, 360,
                _color(rng).tolist(), -1, cv2.LINE_AA)
    cv2.ellipse(room, (x, y - head // 4), (int(0.9 * head), int(1.15 * head)), 0, 0, 360,
                _color(rng).tolist(), -1, cv2.LINE_AA)
    cv2.ellipse(room, (x, y), (int(0.75 * head), head), 0, 0, 360,
                _skin(rng).tolist(), -1, cv2.LINE_AA)


# --- The shape in front ------------------------------------------------------


def _draw_held_shape(
    rng: np.random.Generator, picture: np.ndarray, points: np.ndarray, center: np.ndarray
) -> None:
    """Paste the shape as a cut-out, or drawn on a sheet of paper."""
    turn, lean = rng.uniform(-25, 25, 2)
    on_paper = rng.random() < 0.55
    if on_paper:
        # The sheet is larger than the drawing. The label is still the drawn shape.
        half = np.ptp(points, axis=0) / 2 * rng.uniform(1.15, 1.7, 2)
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        sheet = middle + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        behind = rng.uniform(190, 255) + rng.uniform(-12, 12, 3)
        _fill(picture, _tilt(sheet, turn, lean) + center, behind)
    corners = _tilt(points, turn, lean) + center
    if not on_paper:
        behind = _color_around(picture, corners)

    color = _color(rng)
    while abs(float((color - behind) @ LUMA)) < MIN_CONTRAST:
        color = _color(rng)
    # A pen drawing is common on paper. A cut-out is always filled.
    if on_paper and rng.random() < 0.5:
        cv2.polylines(picture, [np.intp(corners.round())], True, color.tolist(),
                      int(rng.integers(3, 10)), cv2.LINE_AA)
    else:
        _fill(picture, corners, color)


def _tilt(points: np.ndarray, turn: float, lean: float) -> np.ndarray:
    """Turn a flat shape a little away from the camera, as nobody holds it perfectly.

    The far side then looks smaller. At 25 degrees a square looks about 1.1 times as
    long as wide, still clearly less than our smallest rectangle (1.4).
    """
    turn, lean = math.radians(turn), math.radians(lean)
    x, y = points[:, 0], points[:, 1]
    depth = x * math.sin(turn) + y * math.sin(lean)
    distance = 3 * SIZE  # from the camera to the shape
    nearer = distance / (distance + depth)
    return np.stack([x * math.cos(turn) * nearer, y * math.cos(lean) * nearer], axis=1)


def _color_around(picture: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Average color of what the shape is about to cover."""
    mask = np.zeros(picture.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.intp(corners.round())], 255)
    return np.array(cv2.mean(picture, mask)[:3])


def _fill(picture: np.ndarray, corners: np.ndarray, color: np.ndarray) -> None:
    cv2.fillPoly(picture, [np.intp(corners.round())], np.clip(color, 0, 255).tolist(),
                 cv2.LINE_AA)


def _draw_hand(
    rng: np.random.Generator, picture: np.ndarray, center: np.ndarray, size: float
) -> None:
    """An arm from the edge of the picture, with fingertips just over the shape's edge."""
    skin = _skin(rng)
    side = rng.uniform(0, math.pi)  # from the right, from below or from the left
    away = np.array([math.cos(side), math.sin(side)])
    across = np.array([-away[1], away[0]])
    width = 0.09 * SIZE * rng.uniform(0.7, 1.2)
    palm = center + away * (0.62 * size + 2.2 * width)
    cv2.line(picture, np.intp(palm).tolist(), np.intp(palm + away * 2 * SIZE).tolist(),
             skin.tolist(), int(2.6 * width), cv2.LINE_AA)
    for finger in range(int(rng.integers(1, 4))):
        tip = center + away * size * rng.uniform(0.38, 0.6) + across * (finger - 1) * width
        shade = np.clip(skin * rng.uniform(0.9, 1.05), 0, 255)
        cv2.line(picture, np.intp(palm).tolist(), np.intp(tip).tolist(), shade.tolist(),
                 max(2, int(0.8 * width)), cv2.LINE_AA)


# --- Light and camera --------------------------------------------------------


def _camera(rng: np.random.Generator, picture: np.ndarray) -> np.ndarray:
    """Uneven light, a color tint, slight blur, speckle and JPEG damage."""
    direction = rng.uniform(0, 2 * math.pi)
    y, x = np.mgrid[-1 : 1 : SIZE * 1j, -1 : 1 : SIZE * 1j]
    light = 1 + rng.uniform(0, 0.35) * (x * math.cos(direction) + y * math.sin(direction))
    tint = rng.uniform(0.6, 1.15) * rng.uniform(0.88, 1.12, 3)  # exposure and lamp color
    result = picture * light[..., None] * tint
    result = cv2.GaussianBlur(result, (0, 0), rng.uniform(0.3, 1.6))
    result += rng.normal(0, 1, result.shape) * rng.uniform(0, 12)
    result = np.clip(np.rint(result), 0, 255).astype(np.uint8)
    quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))]
    return cv2.imdecode(cv2.imencode(".jpg", result, quality)[1], cv2.IMREAD_COLOR)


def _color(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 256, 3).astype(float)


def _skin(rng: np.random.Generator) -> np.ndarray:
    """Any skin tone, from light to dark."""
    light, dark = np.array([245, 210, 185.0]), np.array([75, 45, 30.0])
    return light + (dark - light) * rng.random()


# --- Files -------------------------------------------------------------------


def iter_scenes() -> Iterator[tuple[str, np.ndarray]]:
    """Yield (relative path, image). The folder is the label, the file name the kind."""
    for split in SPLIT_NAMES:
        plan = [(name, name, SHAPE_COUNTS[split]) for name in CLASS_NAMES]
        kinds = SCENE_KINDS + (HELD_OUT_KINDS if split == "test" else ())
        for kind in kinds:
            count = ROOM_COUNTS[split] if kind == ROOM_ONLY else UNKNOWN_COUNTS[split]
            plan.append((kind, UNKNOWN_NAME, count))
        for kind, label, count in plan:
            for index in range(count):
                yield f"{split}/{label}/{kind}_{index:04d}.png", draw_scene(kind, split, index)


def write_scenes(output: Path) -> tuple[int, str]:
    """Write all scenes. Returns how many, and a code identifying the set."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose another folder")
    digest, count = hashlib.sha256(), 0
    for path, image in iter_scenes():
        (output / path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(output / path)
        digest.update(path.encode())
        digest.update(image.tobytes())
        count += 1
    info = {"seed": SCENE_SEED, "images": count, "fingerprint": digest.hexdigest()}
    (output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    return count, info["fingerprint"]


def write_scenes_preview(path: Path, columns: int = 8) -> None:
    """Draw a grid: one row per shape, then two unknown shapes and rooms without a shape."""
    rows = [
        np.hstack([draw_scene(kind, "train", i)[::2, ::2] for i in range(columns)])
        for kind in (*CLASS_NAMES, "star", "ellipse", ROOM_ONLY)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(path)
