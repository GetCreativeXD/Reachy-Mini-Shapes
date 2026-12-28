"""Store photos of many objects, for the search in "Describe the object".

    python scripts/build_photo_store.py

The list src/shape_ai/describe/named_photos.csv.gz names 17,000 public photos from Open Images,
with the object on each, its place, the photographer and the license. People gave these names.
CLIP turns every object into 512 numbers. The numbers and a small copy of each photo go to
models/photo_store. After that, searching needs no internet. See docs/descriptions.md.

About one photo in twelve is kept out of the store. The script uses those to measure how often
the name is right, with and without the search: reports/photo_store.json.

It also writes data/lessons/objects, extra lessons for scripts/train_writer.py.
Downloading and looking takes about 20 minutes. What was done before is kept.
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys
from urllib.request import urlopen
import zipfile

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.describe.clip_file import FINGERPRINT  # noqa: E402
from shape_ai.describe.describer import CLOSE, WIDE  # noqa: E402
from shape_ai.describe.eyes import load_clip, prepare  # noqa: E402
from shape_ai.describe.names import NameGuesser, read_names  # noqa: E402
from shape_ai.describe.object_search import PHOTO_KIND, ObjectSearch  # noqa: E402
from shape_ai.describe.pieces import WordCutter  # noqa: E402
from shape_ai.describe.wording import SURE_NAME  # noqa: E402
from shape_ai.search.store import EmbeddingStore, Example  # noqa: E402

LIST = PROJECT / "src" / "shape_ai" / "describe" / "named_photos.csv.gz"
SERVER = "https://open-images-dataset.s3.amazonaws.com/train"
SMALL_COPY = 96  # pixels, the long side of the stored copy
BATCH = 24


@dataclass(frozen=True)
class NamedPhoto:
    name: str  # "a mug", with the same words as in object_names.txt
    held: bool  # does somebody hold it?
    image: str
    box: tuple[float, ...]  # left, right, top, bottom, as a share of the photo

    @property
    def is_test(self) -> bool:
        """The photo's own id decides, so a photo can never change sides."""
        return int(self.image[:6], 16) % 100 < 8


def read_list(file: Path) -> list[NamedPhoto]:
    with gzip.open(file, "rt", encoding="utf-8", newline="") as lines:
        return [
            NamedPhoto(
                row["name"], row["held"] == "1", row["image"],
                tuple(float(row[side]) for side in ("left", "right", "top", "bottom")),
            )
            for row in csv.DictReader(lines)
        ]


def download(photo: NamedPhoto) -> np.ndarray | None:
    try:
        with urlopen(f"{SERVER}/{photo.image}.jpg", timeout=30) as reply:
            data = np.frombuffer(reply.read(), np.uint8)
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    except (OSError, cv2.error):
        return None


def close_up(picture: np.ndarray, box: Sequence[float], room: float) -> np.ndarray:
    """The object with some room around it, just as Thing.close_up does with the webcam."""
    height, width = picture.shape[:2]
    left, right, top, bottom = box[0] * width, box[1] * width, box[2] * height, box[3] * height
    half = max(right - left, bottom - top) * (0.5 + room)
    x, y = (left + right) / 2, (top + bottom) / 2
    return picture[
        int(max(0, y - half)) : int(min(height, y + half)),
        int(max(0, x - half)) : int(min(width, x + half)),
    ]


def small_copy(picture: np.ndarray) -> bytes:
    scale = SMALL_COPY / max(picture.shape[:2])
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    quality = [cv2.IMWRITE_JPEG_QUALITY, 75]
    return cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), quality)[1].tobytes()


def look_at_all(photos: list[NamedPhoto], clip_file: Path, folder: Path) -> None:
    """Fill the folder: meanings.npy for the search, seen.npy for the writer, small copies."""
    clip = load_clip(clip_file)
    folder.mkdir(parents=True, exist_ok=True)
    meanings = np.zeros((len(photos), 512), np.float32)  # stays zero if the download fails
    seen = np.lib.format.open_memmap(
        folder / "seen.npy", "w+", np.float16, (len(photos), 50, 768)
    )
    with (
        ThreadPoolExecutor(BATCH) as workers,
        zipfile.ZipFile(folder / "photos.zip", "w") as copies,
    ):
        for start in tqdm(range(0, len(photos), BATCH), desc="looking"):
            some = photos[start : start + BATCH]
            pictures = workers.map(download, some)
            got = [
                (row, photo, picture)
                for row, photo, picture in zip(range(start, start + BATCH), some, pictures)
                if picture is not None
            ]
            if not got:
                continue
            views = [
                prepare(close_up(picture, photo.box, room))
                for _, photo, picture in got for room in (*CLOSE, WIDE)
            ]
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                found = clip.look(torch.stack(views))
            found = found.float()
            meaning = clip.picture_meaning(found).view(len(got), len(CLOSE) + 1, -1)
            rows = [row for row, _, _ in got]
            meanings[rows] = meaning[:, :-1].mean(dim=1).numpy()
            seen[rows] = found.view(len(got), len(CLOSE) + 1, *found.shape[1:])[:, -1].numpy()
            for _, photo, picture in got:
                copies.writestr(
                    f"{photo.image}.jpg", small_copy(close_up(picture, photo.box, CLOSE[-1]))
                )
    np.save(folder / "meanings.npy", meanings)  # last: it means that everything is done


def build_store(photos: list[NamedPhoto], meanings: np.ndarray, copies: Path, out: Path) -> None:
    rows = [
        row for row, photo in enumerate(photos) if meanings[row].any() and not photo.is_test
    ]
    vectors = meanings[rows] / np.linalg.norm(meanings[rows], axis=1, keepdims=True)
    examples = [
        Example(f"{photos[row].image}.jpg", photos[row].name, PHOTO_KIND) for row in rows
    ]
    EmbeddingStore(vectors, examples, FINGERPRINT).save(out)
    # Half the digits are enough here, and make the file half as large.
    np.save(out / "vectors.npy", vectors.astype(np.float16))
    with zipfile.ZipFile(copies) as source, zipfile.ZipFile(out / "photos.zip", "w") as target:
        for example in examples:
            target.writestr(example.path, source.read(example.path))
    print(f"{len(rows)} photos of {len({e.label for e in examples})} things in {out}")


def write_lessons(photos: list[NamedPhoto], meanings: np.ndarray, out: Path) -> None:
    """True sentences for the writer. seen.npy is already there."""
    sentences = [
        [] if photo.is_test or not meanings[row].any()
        else [f"a person holding {photo.name}", f"a person is holding {photo.name}"] if photo.held
        else [f"a close up of {photo.name}", f"a close up view of {photo.name}"]
        for row, photo in enumerate(photos)
    ]
    (out / "sentences.json").write_text(json.dumps(sentences))


def score(photos: list[NamedPhoto], meanings: np.ndarray, store: Path, clip_file: Path) -> dict:
    """How often is the name right on photos that are not in the store?"""
    guesser = NameGuesser(load_clip(clip_file), WordCutter(), read_names())
    search = ObjectSearch.load(store)
    right = {"without search": [], "with search": []}  # (said, right) for every photo
    right_when_sure = {"without search": [], "with search": []}
    rows = [row for row, photo in enumerate(photos) if meanings[row].any() and photo.is_test]
    for row in tqdm(rows, desc="scoring"):
        alone = guesser.guess_from_meaning(torch.from_numpy(meanings[row]))
        for way, guesses in (
            ("without search", alone),
            ("with search", search.find(meanings[row], alone).guesses),
        ):
            is_right = guesses[0].name == photos[row].name
            right[way].append(is_right)
            if guesses[0].probability >= SURE_NAME:
                right_when_sure[way].append(is_right)
    return {"photos": len(rows)} | {
        way: {
            "right": round(float(np.mean(right[way])), 3),
            "says 'it looks like'": round(len(right_when_sure[way]) / len(rows), 3),
            "right when it says so": round(float(np.mean(right_when_sure[way])), 3),
        }
        for way in right
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the photo store for descriptions.")
    parser.add_argument("--clip", type=Path, default=PROJECT / "models" / "clip" / "ViT-B-32.pt")
    parser.add_argument("--work", type=Path, default=PROJECT / "data" / "lessons" / "objects")
    parser.add_argument("--out", type=Path, default=PROJECT / "models" / "photo_store")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports" / "photo_store.json")
    parser.add_argument("--limit", type=int, help="use only this many photos, for a quick try")
    args = parser.parse_args()

    photos = read_list(LIST)[: args.limit]
    if not (args.work / "meanings.npy").exists():
        look_at_all(photos, args.clip, args.work)
    meanings = np.load(args.work / "meanings.npy")
    if len(meanings) != len(photos):
        raise SystemExit(f"{args.work} was made from another list. Remove that folder first.")
    build_store(photos, meanings, args.work / "photos.zip", args.out)
    write_lessons(photos, meanings, args.work)
    scores = score(photos, meanings, args.out, args.clip)
    print(json.dumps(scores, indent=2))
    args.report.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
