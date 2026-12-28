"""Build data/objects and data/backgrounds from public photos. See docs/object_photos.md.

    python scripts/download_open_images.py

The list src/shape_ai/data/object_photos.csv names every photo, its shape, its split, its
photographer and its license. A person or Claude looked at each one before it went on the
list. Most come from Open Images, Google's collection of free photos. A few come from
Openverse; those are used if scripts/download_object_photos.py has saved them.

A second list, background_photos.csv, names photos of rooms, faces, hands and covers. They have no label:
scripts/generate_held.py makes practice pictures out of them.

Photos that are there already are skipped, so you can run this again after a lost connection.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import random
import sys
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.hands import cut_out_hand  # noqa: E402
from shape_ai.data.photos import SAVED_SIZE  # noqa: E402

LIST = PROJECT / "src" / "shape_ai" / "data" / "object_photos.csv"
BACKGROUNDS = LIST.with_name("background_photos.csv")
SERVER = "https://open-images-dataset.s3.amazonaws.com"
OPENVERSE = "candidates/circle"  # inside data/objects


def main() -> None:
    parser = argparse.ArgumentParser(description="Download photos of real objects.")
    parser.add_argument("--save-to", type=Path, default=PROJECT / "data" / "objects")
    parser.add_argument(
        "--backgrounds-to", type=Path, default=PROJECT / "data" / "backgrounds"
    )
    args = parser.parse_args()

    backgrounds = read_backgrounds(BACKGROUNDS)
    with ThreadPoolExecutor(8) as workers:
        saved = list(workers.map(lambda row: save_background(row, args.backgrounds_to), backgrounds))
    print(f"{sum(saved)} of {len(backgrounds)} background photos in {args.backgrounds_to}")

    rows = read_list(LIST)
    with ThreadPoolExecutor(8) as workers:  # eight downloads at the same time
        saved = list(workers.map(lambda row: save_photo(row, args.save_to), rows))
    print(f"{sum(saved)} of {len(rows)} photos in {args.save_to}")
    if not all(saved):
        print("Run this again to try the missing ones. Photos from Openverse need")
        print("scripts/download_object_photos.py first; training also works without them.")


def read_list(path: Path) -> list[dict[str, str]]:
    """Read the list and give each photo a file name, such as coin_0003.png."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    counts: dict[str, int] = {}
    for row in rows:
        number = counts.get(row["object"], 0)
        counts[row["object"]] = number + 1
        row["file"] = f"{row['split']}/{row['label']}/{row['object']}_{number:04d}.png"
    return rows


def read_backgrounds(path: Path) -> list[dict[str, str]]:
    """Read the list of rooms and covers. The number in the name is the row in the list."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for number, row in enumerate(rows):
        row["file"] = f"{row['split']}/{row['use']}_{number:04d}.png"
    return rows


def save_background(row: dict[str, str], root: Path) -> bool:
    """Save a room as it is, or cut the cover, face or hand out of its photo."""
    path = root / row["file"]
    if path.exists():
        return True
    try:
        photo = load_photo(row, root)
    except OSError as error:
        print(f"{row['use']} {row['image']}: {error}")
        return False
    left, right, top, bottom = (float(row[side]) for side in ("left", "right", "top", "bottom"))
    if row["use"] == "hand":
        hand = cut_out_hand(np.array(photo), (left, right, top, bottom))
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(hand).save(path)
        return True
    if row["use"] == "face":  # a square around the face, like a webcam picture
        side = min(photo.size)
        x = min(max(0, (left + right) / 2 * photo.width - side / 2), photo.width - side)
        y = min(max(0, (top + bottom) / 2 * photo.height - side / 2), photo.height - side)
        photo = photo.crop((int(x), int(y), int(x) + side, int(y) + side))
    else:
        photo = photo.crop((
            round(left * photo.width), round(top * photo.height),
            round(right * photo.width), round(bottom * photo.height),
        ))
    photo.thumbnail((SAVED_SIZE, SAVED_SIZE), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    photo.save(path, icc_profile=None)  # some photos carry a broken color profile
    return True


def save_photo(row: dict[str, str], root: Path) -> bool:
    path = root / row["file"]
    if path.exists():
        return True
    try:
        photo = load_photo(row, root)
    except OSError as error:  # no connection, or no such photo
        print(f"{row['object']} {row['image']}: {error}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    box = tuple(float(row[side]) for side in ("left", "right", "top", "bottom"))
    # The photo's own name decides how close we cut, so every run gives the same picture.
    share = random.Random(row["image"]).uniform(0.55, 0.85)
    square = Image.fromarray(cut_object(np.asarray(photo), box, share))
    square.resize((SAVED_SIZE, SAVED_SIZE), Image.Resampling.LANCZOS).save(path)
    return True


def load_photo(row: dict[str, str], root: Path) -> Image.Image:
    if row["collection"] == "openverse":
        return Image.open(root / OPENVERSE / row["image"]).convert("RGB")
    part = row["collection"].removeprefix("open-images-")  # train, validation or test
    request = Request(f"{SERVER}/{part}/{row['image']}.jpg")
    with urlopen(request, timeout=60) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


def cut_object(
    photo: np.ndarray, box: tuple[float, float, float, float], share: float
) -> np.ndarray:
    """Cut a square in which the object fills `share` of the side, if the photo allows it.

    The box is (left, right, top, bottom), as shares of the photo's width and height.
    """
    height, width = photo.shape[:2]
    left, right = box[0] * width, box[1] * width
    top, bottom = box[2] * height, box[3] * height
    side = round(min(max(right - left, bottom - top) / share, width, height))
    x = round(min(max(0, (left + right - side) / 2), width - side))
    y = round(min(max(0, (top + bottom - side) / 2), height - side))
    return photo[y : y + side, x : x + side]


if __name__ == "__main__":
    main()
