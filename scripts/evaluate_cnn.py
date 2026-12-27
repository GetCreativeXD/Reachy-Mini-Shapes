"""Measure the trained CNN. See docs/cnn.md.

    python scripts/evaluate_cnn.py --split validation    while improving the model
    python scripts/evaluate_cnn.py --split validation --stress shadow
                                                         the same images, made harder
    python scripts/evaluate_cnn.py --split validation --extra
                                                         outlined and unknown shapes
    python scripts/evaluate_cnn.py --split validation --scenes
                                                         drawn shapes in a busy room
    python scripts/evaluate_cnn.py --flatshapenet        wobbly pen drawings
    python scripts/evaluate_cnn.py --photos              your own webcam photos
    python scripts/evaluate_cnn.py --objects             photos of real objects
    python scripts/evaluate_cnn.py --held                objects held in front of real rooms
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
from shape_ai.baseline.opencv_shapes import classify_shape  # noqa: E402
from shape_ai.data.build import load_image  # noqa: E402
from shape_ai.data.config import ANSWER_NAMES, UNKNOWN_NAME  # noqa: E402
from shape_ai.data.extra import HELD_OUT_KINDS, kind_of  # noqa: E402
from shape_ai.data.preprocess import to_model_input  # noqa: E402
from shape_ai.model.checkpoint import load_checkpoint  # noqa: E402
from shape_ai.model.dataset import ShapeDataset  # noqa: E402
from shape_ai.model.evaluation import Evaluation, evaluate  # noqa: E402
from shape_ai.model.plots import plot_confusion_matrix, plot_examples  # noqa: E402
from shape_ai.model.predictor import DEFAULT_THRESHOLD, ShapePredictor  # noqa: E402

STRESS_KINDS = ("noise", "shadow", "covered", "overlap", "clutter")
BASELINE_REPORTS = PROJECT / "reports" / "opencv_baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the trained shape CNN.")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    images = parser.add_mutually_exclusive_group()
    images.add_argument(
        "--stress", choices=STRESS_KINDS, help="make every picture harder first"
    )
    images.add_argument(
        "--extra", action="store_true", help="use the outlined and unknown shapes instead"
    )
    images.add_argument(
        "--scenes", action="store_true", help="use the shapes in a busy room instead"
    )
    images.add_argument(
        "--flatshapenet", action="store_true", help="use the FlatShapeNet drawings instead"
    )
    images.add_argument("--photos", action="store_true", help="use your webcam photos instead")
    images.add_argument("--objects", action="store_true", help="use photos of real objects")
    images.add_argument("--held", action="store_true", help="use objects held in a real room")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "shapes")
    parser.add_argument("--extra-data", type=Path, default=PROJECT / "data" / "extra")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--reports", type=Path, help="reports/cnn, or reports/photos")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    # The other sets of pictures, if one was chosen.
    names = ("extra", "scenes", "flatshapenet", "photos", "objects", "held")
    other = next((name for name in names if getattr(args, name)), None)
    folder = args.data
    if other:
        folder = args.extra_data if other == "extra" else PROJECT / "data" / other
    # Photos can show your home, or belong to someone else. Git ignores their report folder.
    private = other in ("photos", "objects", "held")
    args.reports = args.reports or PROJECT / "reports" / ("photos" if private else "cnn")

    model, checkpoint = load_checkpoint(args.checkpoint)
    dataset = ShapeDataset(folder, args.split, complete=not args.photos)
    if args.stress:
        dataset.images = stressed_images(dataset, args.data, args.split, args.stress)
    result = evaluate(model, dataset, args.threshold)

    variant = other or args.stress
    name = f"{args.split}_{variant}" if variant else args.split
    right = result.image_count - len(result.mistakes)
    print(f"Checkpoint from epoch {checkpoint['result']['epoch']}, {name} images")
    print(f"CNN accuracy:    {result.accuracy:.1%} ({right} of {result.image_count})")
    if not other:
        print_baseline(args.split, args.stress)

    print("\nRows = truth, columns = the CNN's guess")
    print(" " * 10 + "".join(f"{label:>11}" for label in ANSWER_NAMES))
    for label, row in zip(ANSWER_NAMES, result.confusion):
        if sum(row):
            print(f"{label:10}" + "".join(f"{count:11d}" for count in row))
    print()
    for label, row in zip(ANSWER_NAMES, result.confusion):
        if sum(row):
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

    if other:
        kinds = score_kinds(dataset, result)
        # Photos are named after the place where you took them.
        group = "place" if args.photos else "kind"
        print(f"\nRight replies per {group} (unknown shapes should get \"I'm not sure\")")
        print(f"  {'':22}{'CNN':>7}{'OpenCV':>9}")
        for kind, values in kinds.items():
            note = "  never seen in training" if kind in HELD_OUT_KINDS else ""
            print(f"  {kind:22}{values['cnn']:7.0%}{values['opencv']:9.0%}{note}")

    replies = None
    if not args.stress:  # stressed pictures are not stored as files
        replies = score_replies(ShapePredictor(args.checkpoint, args.threshold), dataset)
        print("\nThe program's reply, with closer looks when unsure:")
        print(f"  right {replies['right']}, wrong shape {replies['wrong']}, "
              f"\"I'm not sure\" about one of our shapes {replies['unsure']}")

    args.reports.mkdir(parents=True, exist_ok=True)
    details = asdict(result)
    del details["confidences"], details["replies"]  # hundreds of values nobody will read
    report = {
        "split": args.split,
        "stress": args.stress,
        "dataset_fingerprints": checkpoint["dataset_fingerprints"],
        "answer_names": ANSWER_NAMES,
        **details,
        "with_closer_looks": replies,
    }
    if other:
        report["kinds"] = kinds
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


def score_kinds(dataset: ShapeDataset, result: Evaluation) -> dict[str, dict[str, float]]:
    """For each kind of extra image: how often do the CNN and the rules reply correctly?"""
    right: dict[str, list[tuple[bool, bool]]] = {}
    for path, label, reply in zip(dataset.paths, dataset.labels, result.replies):
        truth = ANSWER_NAMES[label]
        cnn = (reply or UNKNOWN_NAME) == truth
        opencv = classify_shape(load_image(path)).label == truth
        right.setdefault(kind_of(path), []).append((cnn, opencv))
    return {
        kind: {
            "images": len(pairs),
            "cnn": sum(cnn for cnn, _ in pairs) / len(pairs),
            "opencv": sum(opencv for _, opencv in pairs) / len(pairs),
        }
        for kind, pairs in right.items()
    }


def score_replies(predictor: ShapePredictor, dataset: ShapeDataset) -> dict[str, int]:
    """Count what a person would hear. Silence about an unknown shape is right."""
    counts = {"right": 0, "wrong": 0, "unsure": 0}
    for path, label in zip(dataset.paths, dataset.labels):
        reply = predictor.predict(load_image(path)).label or UNKNOWN_NAME
        if reply == ANSWER_NAMES[label]:
            counts["right"] += 1
        else:
            counts["unsure" if reply == UNKNOWN_NAME else "wrong"] += 1
    return counts


def draw_examples(
    dataset: ShapeDataset, result: Evaluation, folder: Path, name: str
) -> None:
    """Save up to 12 mistakes, and the 8 correct answers it was least sure about."""
    by_file = {f"{path.parent.name}/{path.name}": i for i, path in enumerate(dataset.paths)}
    wrong = {by_file[mistake.file]: mistake for mistake in result.mistakes}

    mistakes_picture = folder / f"{name}_mistakes.jpg"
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
                f"{ANSWER_NAMES[dataset.labels[i]]}\n({result.confidences[i]:.0%} sure)"
                for i in hardest
            ],
            folder / f"{name}_correct_least_sure.jpg",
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
