"""Load one image through the shared image source and describe it.

    python scripts/load_image.py data/shapes/test/triangle
    python scripts/load_image.py photo.png --save reports/seen.png
    python scripts/load_image.py --webcam --save reports/seen.png
    python scripts/load_image.py --robot

A folder gives its first image. --save writes a copy of what the program saw.
"""

import argparse
from pathlib import Path
import sys

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.sources import (  # noqa: E402
    FileSource,
    ImageSource,
    RobotCameraSource,
    SourceError,
    WebcamSource,
)


def open_source(args: argparse.Namespace) -> ImageSource:
    """The only place that knows which kind of source was chosen."""
    if args.webcam:
        return WebcamSource()
    if args.robot:
        return RobotCameraSource()
    return FileSource(args.path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Load one image and describe it.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("path", nargs="?", type=Path, help="an image or a folder")
    choice.add_argument("--webcam", action="store_true")
    choice.add_argument("--robot", action="store_true")
    parser.add_argument("--save", type=Path, metavar="FILE")
    args = parser.parse_args()

    try:
        with open_source(args) as source:
            image = source.read()
    except SourceError as error:
        print(error)
        return 1

    height, width, channels = image.shape
    red, green, blue = image.mean(axis=(0, 1))
    print(f"Loaded through {type(source).__name__}")
    print(f"  Size:          {width} x {height} pixels, {channels} color channels")
    print(f"  Number type:   {image.dtype}, from {image.min()} to {image.max()}")
    print(f"  Average color: red {red:.0f}, green {green:.0f}, blue {blue:.0f}")
    if args.save:
        Image.fromarray(image).save(args.save)
        print(f"  Saved a copy:  {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
