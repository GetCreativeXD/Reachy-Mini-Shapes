"""Measure the trained CNN. See docs/cnn.md.

    python scripts/evaluate_cnn.py --split validation    while improving the model
    python scripts/evaluate_cnn.py --split validation --stress shadow
                                                         the same images, made harder
    python scripts/evaluate_cnn.py                       the final test score

Each test score you act on makes the test set a little less "unseen". Make
decisions with the validation split and run the test split at the end.
"""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from run_opencv_baseline import stress  # noqa: E402
from shape_ai.data.build import load_image  # noqa: E402
from shape_ai.data.config import CLASS_NAMES  # noqa: E402
from shape_ai.data.preprocess import to_model_input  # noqa: E402
from shape_ai.model.checkpoint import load_checkpoint  # noqa: E402
from shape_ai.model.dataset import ShapeDataset  # noqa: E402
from shape_ai.model.evaluation import Evaluation, evaluate  # noqa: E402
from shape_ai.model.plots import plot_confusion_matrix, plot_examples  # noqa: E402
from shape_ai.model.predictor import DEFAULT_THRESHOLD  # noqa: E402

STRESS_KINDS = ("noise", "shadow", "covered", "overlap", "clutter")
BASELINE_REPORTS = PROJECT / "reports" / "opencv_baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the trained shape CNN.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument(
        "--stress", choices=STRESS_KINDS, help="make every picture harder first"
    )
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "shapes")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--reports", type=Path, default=PROJECT / "reports" / "cnn")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    dataset = ShapeDataset(args.data, args.split)
    if args.stress:
        dataset.images = stressed_images(dataset, args.data, args.split, args.stress)
    result = evaluate(model, dataset, args.threshold)

    name = f"{args.split}_{args.stress}" if args.stress else args.split
    right = result.image_count - len(result.mistakes)
    print(f"Checkpoint from epoch {checkpoint['result']['epoch']}, {name} images")
    print(f"CNN accuracy:    {result.accuracy:.1%} ({right} of {result.image_count})")
    print_baseline(args.split, args.stress)

    print("\nRows = truth, columns = the CNN's guess")
    print(" " * 10 + "".join(f"{label:>11}" for label in CLASS_NAMES))
    for label, row in zip(CLASS_NAMES, result.confusion):
        print(f"{label:10}" + "".join(f"{count:11d}" for count in row))
    print()
    for label in CLASS_NAMES:
        print(
            f"{label:10} precision {result.precision[label]:.3f}"
            f"  recall {result.recall[label]:.3f}  F1 {result.f1[label]:.3f}"
        )

    unsure = result.image_count - result.answered
    print(f"\nWith the {args.threshold:.0%} confidence threshold:")
    print(f'  answered {result.answered}, said "I\'m not sure" to {unsure}')
    if result.answered_accuracy is not None:
        print(f"  correct when it answered: {result.answered_accuracy:.1%}")
    for mistake in result.mistakes[:12]:
        print(
            f"  mistake: {mistake.file} called {mistake.guess} ({mistake.confidence:.0%})"
        )

    args.reports.mkdir(parents=True, exist_ok=True)
    details = asdict(result)
    del details["confidences"]  # hundreds of numbers nobody will read
    report = {
        "split": args.split,
        "stress": args.stress,
        "dataset_fingerprint": checkpoint["dataset_fingerprint"],
        "class_names": CLASS_NAMES,
        **details,
    }
    (args.reports / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_confusion_matrix(result.confusion, args.reports / f"{name}_confusion_matrix.png")
    draw_examples(dataset, result, args.reports, name)
    print(f"\nSaved to {args.reports}")


def stressed_images(
    dataset: ShapeDataset, data_dir: Path, split: str, kind: str
) -> torch.Tensor:
    """Spoil the original pictures exactly as the OpenCV baseline test does.

    The baseline seeds each picture with its row number inside the split, so
    both programs are measured on identical images.
    """
    with (data_dir / "labels.csv").open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    numbered = {data_dir / row["path"]: (seed, row) for seed, row in enumerate(rows)}
    images = []
    for path in dataset.paths:
        seed, row = numbered[path]
        images.append(to_model_input(stress(load_image(path), kind, row, seed)))
    return torch.stack([torch.from_numpy(image) for image in images])


def draw_examples(
    dataset: ShapeDataset, result: Evaluation, folder: Path, name: str
) -> None:
    """Save up to 12 mistakes, and the 8 correct answers it was least sure about."""
    by_file = {f"{path.parent.name}/{path.name}": i for i, path in enumerate(dataset.paths)}
    wrong = {by_file[mistake.file]: mistake for mistake in result.mistakes}

    mistakes_picture = folder / f"{name}_mistakes.png"
    mistakes_picture.unlink(missing_ok=True)  # do not leave one from an older run
    if wrong:
        shown = list(wrong.items())[:12]
        plot_examples(
            [dataset.images[i] for i, _ in shown],
            [f"{m.truth}, called\n{m.guess} ({m.confidence:.0%})" for _, m in shown],
            mistakes_picture,
        )

    right = [i for i in range(len(dataset)) if i not in wrong]
    hardest = sorted(right, key=lambda i: result.confidences[i])[:8]
    if hardest:
        plot_examples(
            [dataset.images[i] for i in hardest],
            [
                f"{CLASS_NAMES[dataset.labels[i]]}\n({result.confidences[i]:.0%} sure)"
                for i in hardest
            ],
            folder / f"{name}_correct_least_sure.png",
        )


def print_baseline(split: str, stress_kind: str | None) -> None:
    """Show the OpenCV score on the same images, if it has been measured."""
    name = f"{split}_{stress_kind}" if stress_kind else split
    path = BASELINE_REPORTS / f"{name}.json"
    if not path.exists():
        print("OpenCV baseline: not measured; see scripts/run_opencv_baseline.py")
        return
    baseline = json.loads(path.read_text(encoding="utf-8"))
    print(f"OpenCV baseline: {baseline['accuracy']:.1%} of {baseline['images']}")


if __name__ == "__main__":
    main()
