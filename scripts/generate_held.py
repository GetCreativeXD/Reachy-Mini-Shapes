"""Make test pictures of printed objects held in front of real rooms.

See docs/outline_finder.md. The outline finder trains on other pictures, made in the same way
from other photos while it trains.

    python scripts/download_open_images.py    first, for the photos
    python scripts/generate_held.py
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.held import HELD_SEED, iter_held, load_photos  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Make pictures of held objects.")
    parser.add_argument("--photos", type=Path, default=PROJECT / "data" / "backgrounds")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "held")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Nothing written. {args.output} is not empty; delete it yourself.")
    try:
        photos = load_photos(args.photos)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}. Run scripts/download_open_images.py first.")
    count = 0
    for name, image in iter_held(photos):
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(image)).save(path)
        count += 1
    # A missing photo changes the pictures, so we note how many there were.
    used = {use: len(found) for use, found in photos["test"].items()}
    info = {"seed": HELD_SEED, "images": count, "photos": used,
            "fingerprint": f"seed-{HELD_SEED}-{count}"}
    (args.output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    print(f"Wrote {count} images to {args.output}")


if __name__ == "__main__":
    main()
