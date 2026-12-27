"""The shape recognition app: give it a picture, get the shape and similar examples.

    python scripts/run_app.py photo.png
    python scripts/run_app.py data/shapes/test/triangle --examples 0
    python scripts/run_app.py --webcam
    python scripts/run_app.py photo.png --json

A folder gives one answer for each image in it. --webcam opens a window: hold up a shape and
press space, as often as you like, then q to stop. Every picture it judges is saved in
data/webcam, which git ignores. --webcam --no-preview takes one picture at once instead.
See docs/app.md.
"""

import argparse
import logging
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.app.build import AppConfig, build_app  # noqa: E402
from shape_ai.app.outputs import ConsoleOutput, JsonOutput, PreviewOutput  # noqa: E402
from shape_ai.model.predictor import DEFAULT_THRESHOLD  # noqa: E402
from shape_ai.sources import (  # noqa: E402
    FileSource,
    ImageSource,
    PreviewSource,
    RobotCameraSource,
    SourceError,
    WebcamSource,
)


def open_source(args: argparse.Namespace) -> ImageSource:
    """The only place that knows which kind of source was chosen."""
    if args.webcam:
        camera = WebcamSource()
        return camera if args.no_preview else PreviewSource(camera, args.save_to)
    if args.robot:
        return RobotCameraSource()
    return FileSource(args.path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Name the shape in a picture.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("path", nargs="?", type=Path, help="an image or a folder")
    choice.add_argument("--webcam", action="store_true", help="judge webcam pictures")
    choice.add_argument("--robot", action="store_true", help="not available until step 09")
    parser.add_argument("--no-preview", action="store_true", help="take one picture at once")
    parser.add_argument(
        "--save-to", type=Path, default=PROJECT / "data" / "webcam",
        help="where the webcam pictures go",
    )
    parser.add_argument("--json", action="store_true", help="print JSON, one line per picture")
    parser.add_argument("--examples", type=int, default=5, help="0 switches them off")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--store", type=Path, default=PROJECT / "models" / "vector_store")
    args = parser.parse_args()
    # Warnings go to the error stream, so they never mix with the JSON.
    logging.basicConfig(format="%(message)s")

    try:
        config = AppConfig(args.checkpoint, args.store, args.threshold, args.examples)
        app = build_app(config)
        with open_source(args) as source:
            outputs = [JsonOutput() if args.json else ConsoleOutput()]
            # A bare camera never runs out of pictures, so take one. A folder has an end,
            # and with the preview you decide when to stop.
            limit = 1
            if isinstance(source, PreviewSource):
                outputs.append(PreviewOutput(source))
                limit = None
            elif args.path:
                limit = None
            unreadable = app.run(source, outputs, limit)
    except (SourceError, FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 1 if unreadable else 0


if __name__ == "__main__":
    sys.exit(main())
