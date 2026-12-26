"""Create, check or preview the shape dataset. See docs/dataset.md.

    python scripts/generate_dataset.py              create the dataset
    python scripts/generate_dataset.py --verify     check it matches its seed
    python scripts/generate_dataset.py --preview    only redraw the preview
"""

import argparse
from pathlib import Path

from shape_ai.data.build import verify_dataset, write_dataset, write_preview
from shape_ai.data.config import CLASS_NAMES, DatasetConfig

PROJECT = Path(__file__).resolve().parents[1]
PREVIEW = PROJECT / "docs" / "dataset_preview.png"


def main() -> int:
    parser = argparse.ArgumentParser(description="Create or check the shape dataset.")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "shapes")
    parser.add_argument("--seed", type=int, default=DatasetConfig.seed)
    parser.add_argument("--per-class", type=int, default=DatasetConfig.images_per_class)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="check existing images")
    mode.add_argument("--preview", action="store_true", help="only draw the preview")
    args = parser.parse_args()

    if args.verify:
        try:
            problems = verify_dataset(args.output)
        except FileNotFoundError:
            print(f"No dataset in {args.output}. Create it first.")
            return 1
        if problems:
            print(f"{len(problems)} problems found:")
            print("\n".join(problems[:20]))
            return 1
        print("OK: every image matches the one its seed produces.")
        return 0

    config = DatasetConfig(seed=args.seed, images_per_class=args.per_class)
    if args.preview:
        write_preview(config, PREVIEW)
        print(f"Preview: {PREVIEW}")
        return 0

    try:
        fingerprint = write_dataset(config, args.output)
    except FileExistsError as error:
        print(f"Nothing written. {error}, or delete that folder yourself.")
        return 1
    counts = ", ".join(f"{n} {split}" for split, n in config.split_counts().items())
    print(f"Wrote {config.images_per_class * len(CLASS_NAMES)} images to {args.output}")
    print(f"Per class: {counts}")
    print(f"Fingerprint: {fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
