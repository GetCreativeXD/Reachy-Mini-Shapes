"""Create pictures of shapes held up in a busy room. See docs/webcam_photos.md.

    python scripts/generate_scenes.py             create the images
    python scripts/generate_scenes.py --preview   only redraw the preview
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.scenes import write_scenes, write_scenes_preview  # noqa: E402

PREVIEW = PROJECT / "docs" / "scenes_preview.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create shapes in a busy room.")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "scenes")
    parser.add_argument("--preview", action="store_true", help="only draw the preview")
    args = parser.parse_args()
    if args.preview:
        write_scenes_preview(PREVIEW)
        print(f"Preview: {PREVIEW}")
        return
    try:
        count, fingerprint = write_scenes(args.output)
    except FileExistsError as error:
        raise SystemExit(f"Nothing written. {error}, or delete that folder yourself.")
    print(f"Wrote {count} images to {args.output}")
    print(f"Fingerprint: {fingerprint}")


if __name__ == "__main__":
    main()
