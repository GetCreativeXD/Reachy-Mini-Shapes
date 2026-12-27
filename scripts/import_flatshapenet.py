"""Sort pictures from FlatShapeNet into data/flatshapenet. See docs/flatshapenet.md.

    python scripts/import_flatshapenet.py path/to/dataset

The folder must contain train, val and test, as made by the FlatShapeNet program.
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.flatshapenet import import_pictures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a selection of FlatShapeNet.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "flatshapenet")
    args = parser.parse_args()
    try:
        totals = import_pictures(args.source, args.output)
    except (FileExistsError, ValueError) as error:
        raise SystemExit(f"Import stopped. {error}")
    for split, count in totals.items():
        print(f"{split:12}{count:6} pictures")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
