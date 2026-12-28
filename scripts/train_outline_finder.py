"""Train the two networks that find and name an object you hold up. See docs/outline_finder.md.

    python scripts/download_open_images.py       first, for the photos
    python scripts/train_outline_finder.py       about an hour
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.model.outline_training import train_both  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the outline finder.")
    parser.add_argument("--photos", type=Path, default=PROJECT / "data" / "backgrounds")
    parser.add_argument("--data", type=Path, default=PROJECT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT / "models" / "outline_finder.pt")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", type=Path, help="train this outline finder further")
    args = parser.parse_args()
    try:
        train_both(args.photos, args.data, args.output, args.epochs, args.seed,
                   start_from=args.start_from)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}. Run scripts/download_open_images.py first.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
