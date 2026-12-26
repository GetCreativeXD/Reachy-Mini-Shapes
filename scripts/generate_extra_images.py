"""Create the outlined and unknown shapes in data/extra. See docs/cnn.md.

    python scripts/generate_extra_images.py             create the images
    python scripts/generate_extra_images.py --preview   only redraw the preview
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.extra import write_extra, write_extra_preview  # noqa: E402

PREVIEW = PROJECT / "docs" / "extra_preview.png"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create outlined and unknown shapes.")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "extra")
    parser.add_argument("--preview", action="store_true", help="only draw the preview")
    args = parser.parse_args()
    if args.preview:
        write_extra_preview(PREVIEW)
        print(f"Preview: {PREVIEW}")
        return
    try:
        count, fingerprint = write_extra(args.output)
    except FileExistsError as error:
        raise SystemExit(f"Nothing written. {error}, or delete that folder yourself.")
    print(f"Wrote {count} images to {args.output}")
    print(f"Fingerprint: {fingerprint}")


if __name__ == "__main__":
    main()
