"""Take and label webcam photos for training. See docs/webcam_photos.md.

    python scripts/take_photos.py --split train --place desk
    python scripts/take_photos.py --count                      how many are there?

A window shows what the camera sees. Click it once, then use these keys:

    1 circle   2 triangle   3 square   4 rectangle   5 unknown (something else, or nothing)
    space      take a photo with the chosen label
    u          delete the photo you just took
    q          stop

Photos stay in data/photos on this computer. Git ignores that folder.
"""

import argparse
from pathlib import Path
import sys

import cv2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.config import ANSWER_NAMES, SPLIT_NAMES  # noqa: E402
from shape_ai.data.photos import GOALS, PhotoAlbum, summarize  # noqa: E402
from shape_ai.sources import ImageSource, SourceError, WebcamSource  # noqa: E402
from shape_ai.sources.preview import ESCAPE, draw_view, window_closed  # noqa: E402

WINDOW = "Take photos"


def main() -> int:
    parser = argparse.ArgumentParser(description="Take and label webcam photos.")
    parser.add_argument("--split", choices=SPLIT_NAMES, help="what the photos are for")
    parser.add_argument("--place", help="where you are, such as desk or kitchen")
    parser.add_argument("--camera", type=int, default=0, help="0 is the first camera")
    parser.add_argument("--photos", type=Path, default=PROJECT / "data" / "photos")
    parser.add_argument("--count", action="store_true", help="only count the photos")
    args = parser.parse_args()
    if not args.count:
        if not (args.split and args.place):
            parser.error("--split and --place are both needed")
        try:
            album = PhotoAlbum(args.photos, args.split, args.place)
            with WebcamSource(args.camera) as source:
                take_photos(source, album)
        except (SourceError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        finally:
            cv2.destroyAllWindows()
    print_counts(args.photos)
    return 0


def take_photos(source: ImageSource, album: PhotoAlbum) -> None:
    """Show the camera and react to keys, until you stop."""
    label = ANSWER_NAMES[0]
    note = "Press space to take a photo"
    for image in source:
        progress = f"{label}: {album.count(label)} of {GOALS[album.split]}"
        lines = (f"{progress}   ({album.split}, {album.place})", note)
        cv2.imshow(WINDOW, draw_view(image, lines))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ESCAPE) or window_closed(WINDOW):
            return
        if ord("1") <= key < ord("1") + len(ANSWER_NAMES):
            label = ANSWER_NAMES[key - ord("1")]
            note = f"Now taking: {label}"
        elif key == ord(" "):
            note = f"Saved {album.save(image, label).name}. Move the shape a little."
        elif key == ord("u"):
            removed = album.undo()
            note = f"Deleted {removed.parent.name}/{removed.name}" if removed else "Nothing to undo"


def print_counts(root: Path) -> None:
    print(f"Photos in {root}")
    print(" " * 12 + "".join(f"{label:>11}" for label in ANSWER_NAMES))
    for split, counts in summarize(root).items():
        print(f"{split:12}" + "".join(f"{count:11d}" for count in counts.values()))


if __name__ == "__main__":
    sys.exit(main())
