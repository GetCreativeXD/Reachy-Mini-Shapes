"""Train the CNN on all pictures in data/. See docs/cnn.md.

    python scripts/train_cnn.py                 the real run
    python scripts/train_cnn.py --epochs 2      a quick try-out

Uses data/shapes, data/extra, data/scenes and data/flatshapenet, and your photos in
data/photos and the photos of objects in data/objects if there are any. Uses the training
and validation images only. The test images stay untouched until
scripts/evaluate_cnn.py. Running this again replaces the checkpoint.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.config import ANSWER_NAMES  # noqa: E402
from shape_ai.model.network import ShapeCNN, count_parameters  # noqa: E402
from shape_ai.model.plots import plot_training_curves  # noqa: E402
from shape_ai.model.training import TrainingConfig, pick_device, train  # noqa: E402

REPORTS = PROJECT / "reports" / "cnn"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the shape CNN.")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "shapes")
    parser.add_argument("--extra-data", type=Path, default=PROJECT / "data" / "extra")
    parser.add_argument(
        "--more", type=Path, nargs="*", help="further sets of drawn pictures",
        default=[PROJECT / "data" / "scenes", PROJECT / "data" / "flatshapenet"],
    )
    parser.add_argument("--photos", type=Path, default=PROJECT / "data" / "photos")
    parser.add_argument("--objects", type=Path, default=PROJECT / "data" / "objects")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--device", help="cpu, cuda or mps; chosen for you if left out")
    args = parser.parse_args()

    config = TrainingConfig(seed=args.seed, epochs=args.epochs)
    parameters = count_parameters(ShapeCNN(len(ANSWER_NAMES)))
    device = torch.device(args.device) if args.device else pick_device()
    print(f"Network with {parameters:,} trainable numbers, seed {config.seed}, on {device}")
    photos = args.photos if args.photos.is_dir() else None
    print(f"Webcam photos: {photos or 'none yet, training on drawn pictures only'}")
    objects = args.objects if (args.objects / "train").is_dir() else None
    print(f"Photos of real objects: {objects or 'none'}")
    start = time.perf_counter()
    try:
        history = train(
            args.data, args.extra_data, args.checkpoint, config, device, args.more,
            photos, objects,
        )
    except FileNotFoundError as error:
        raise SystemExit(f"{error}. See docs/cnn.md for the commands that create images.")
    print(f"Finished in {time.perf_counter() - start:.0f} seconds")

    args.reports.mkdir(parents=True, exist_ok=True)
    record = {
        "config": asdict(config),
        "device": str(device),
        "epochs": [asdict(r) for r in history],
    }
    (args.reports / "training_history.json").write_text(json.dumps(record, indent=2) + "\n")
    plot_training_curves(history, args.reports / "training_curves.png")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Curves:     {args.reports / 'training_curves.png'}")


if __name__ == "__main__":
    main()
