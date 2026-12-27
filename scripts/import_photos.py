"""Add photos from a phone or another camera to data/photos. See docs/webcam_photos.md.

    python scripts/import_photos.py ~/Downloads/shapes --split train --place phone
    python scripts/import_photos.py ~/Downloads/shapes --list photo_list.csv

In the first form the label is the start of each file name: circle.jpeg, circle2.jpeg.
The second form reads a table with the columns file, label, drawing and split. There, all
photos of one drawing or object form a group, and a group can only be in one split.

Like webcam pictures, photos are cut to their middle square. The originals are not changed.
Running it twice adds every photo twice.
"""

import argparse
from collections.abc import Iterator
import csv
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.config import ANSWER_NAMES, SPLIT_NAMES  # noqa: E402
from shape_ai.data.photos import PhotoAlbum  # noqa: E402
from shape_ai.data.preprocess import center_square  # noqa: E402
from shape_ai.sources.base import SourceError  # noqa: E402
from shape_ai.sources.file import IMAGE_SUFFIXES, load_rgb  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Add photos from a folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--list", type=Path, help="a table with the label of each photo")
    parser.add_argument("--split", choices=SPLIT_NAMES)
    parser.add_argument("--place", help="a name for this group of photos")
    parser.add_argument("--photos", type=Path, default=PROJECT / "data" / "photos")
    args = parser.parse_args()
    if not args.list and not (args.split and args.place):
        parser.error("use --list, or both --split and --place")

    plan = from_table(args.list) if args.list else from_names(args.folder, args.split, args.place)
    try:
        for file, label, group, split in plan:
            image = center_square(load_rgb(args.folder / file))
            saved = PhotoAlbum(args.photos, split, group).save(image, label)
            print(f"{file}: saved as {saved.relative_to(args.photos)}")
    except (SourceError, ValueError) as error:
        raise SystemExit(str(error))


def from_names(folder: Path, split: str, place: str) -> Iterator[tuple[str, str, str, str]]:
    """Yield (file, label, group, split), with the label taken from the file name."""
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = next((n for n in ANSWER_NAMES if path.name.lower().startswith(n)), None)
        if label:
            yield path.name, label, place, split
        else:
            print(f"{path.name}: skipped, the name does not start with a label")


def from_table(table: Path) -> Iterator[tuple[str, str, str, str]]:
    """The same, read from a CSV table, which any spreadsheet program can make."""
    with table.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            yield row["file"], row["label"], row["drawing"], row["split"]


if __name__ == "__main__":
    main()
