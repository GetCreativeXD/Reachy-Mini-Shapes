"""Measure the OpenCV baseline on the dataset, or try it on one image.

Run from the project folder:

    python scripts/run_opencv_baseline.py                     # validation images
    python scripts/run_opencv_baseline.py --split test        # the final score
    python scripts/run_opencv_baseline.py --stress shadow     # harder images
    python scripts/run_opencv_baseline.py --image photo.png   # one picture

Change the rules while looking at train and validation only. If you tune on
the test images, the test score stops telling you about unseen images.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from shape_ai.baseline.draw import annotate
from shape_ai.baseline.evaluate import confusion_matrix, format_matrix, score
from shape_ai.baseline.opencv_shapes import (
    UNKNOWN,
    BaselineSettings,
    classify_shape,
    make_mask,
)
from shape_ai.data.config import CLASS_NAMES

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "data" / "shapes"
# data/ is not in git, so your own photos do not get committed by accident.
ANNOTATED = PROJECT / "data" / "annotated"
REPORTS = PROJECT / "reports" / "opencv_baseline"


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read an image from {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def stress(image: np.ndarray, kind: str, row: dict, seed: int) -> np.ndarray:
    """Make a clean dataset image harder, in a way a real camera might.

    noise:   strong random speckle, like a camera in a dark room
    shadow:  the right half of the picture gets half the light
    covered: a grey disc, like a fingertip, hides part of the shape's edge
    overlap: a second, differently colored square lies partly over the shape
    clutter: twelve random colored lines cross the background behind the shape

    The seed makes every run give the same picture.
    """
    rng = np.random.default_rng(seed)
    if kind == "noise":
        noisy = image + rng.normal(0, 120, image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "shadow":
        dark = image.copy()
        dark[:, image.shape[1] // 2 :] //= 2
        return dark
    if kind == "clutter":
        # The clean image is easy to separate, so its mask protects the shape.
        shape = make_mask(image, BaselineSettings()) > 0
        busy = image.copy()
        for _ in range(12):
            start, end = rng.integers(0, (image.shape[1], image.shape[0]), (2, 2))
            color = rng.integers(0, 256, 3).tolist()
            cv2.line(busy, start.tolist(), end.tolist(), color, 4)
        busy[shape] = image[shape]
        return busy
    size, angle = float(row["size"]), rng.uniform(0, 2 * np.pi)
    x = float(row["center_x"]) + 0.5 * size * np.cos(angle)
    y = float(row["center_y"]) + 0.5 * size * np.sin(angle)
    if kind == "overlap":
        color = rng.integers(0, 256, 3).tolist()
        tilt = float(rng.uniform(0, 90))
        corners = cv2.boxPoints(((x, y), (0.7 * size, 0.7 * size), tilt))
        overlapped = image.copy()
        cv2.fillPoly(overlapped, [np.round(corners).astype(np.int32)], color)
        return overlapped
    covered = image.copy()
    cv2.circle(covered, (round(x), round(y)), round(size / 4), (128, 128, 128), -1)
    return covered


def draw_mistakes(mistakes: list[dict], path: Path, columns: int = 4) -> None:
    """Save a grid of mistakes, with the outline the code found in magenta."""
    tiles = []
    for mistake in mistakes:
        picture = mistake["image"].copy()
        if mistake["result"].contour is not None:
            cv2.drawContours(picture, [mistake["result"].contour], -1, (255, 0, 255), 1)
        picture = cv2.resize(picture, (320, 240), interpolation=cv2.INTER_NEAREST)
        caption = np.full((56, 320, 3), 255, dtype=np.uint8)
        answer = f"{mistake['label']} -> {mistake['result'].label}"
        for text, y in ((answer, 22), (mistake["result"].reason, 44)):
            cv2.putText(
                caption, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                cv2.LINE_AA,
            )
        tiles.append(np.vstack([picture, caption]))
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def pick_examples(mistakes: list[dict], per_class: int = 3) -> list[dict]:
    """Take a few mistakes per shape, confident wrong answers before unknowns."""
    ordered = sorted(mistakes, key=lambda m: m["result"].label == UNKNOWN)
    return [
        mistake
        for name in CLASS_NAMES
        for mistake in [m for m in ordered if m["label"] == name][:per_class]
    ]


def evaluate(split: str, stress_kind: str | None) -> None:
    labels = DATASET / "labels.csv"
    if not labels.exists():
        raise SystemExit("No dataset yet. Run: python scripts/generate_dataset.py")
    with labels.open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise SystemExit(f"No {split} images found in {DATASET}")

    predicted, mistakes = [], []
    for number, row in enumerate(rows):
        image = read_rgb(DATASET / row["path"])
        if stress_kind:
            image = stress(image, stress_kind, row, seed=number)
        result = classify_shape(image)
        predicted.append(result.label)
        if result.label != row["label"]:
            mistakes.append({**row, "image": image, "result": result})

    matrix = confusion_matrix([row["label"] for row in rows], predicted, CLASS_NAMES)
    scores = score(matrix, CLASS_NAMES)

    print(f"Split: {split}, stress test: {stress_kind or 'none'}")
    correct = scores["images"] - len(mistakes)
    print(f"Accuracy: {scores['accuracy']:.1%} ({correct} of {scores['images']})")
    print(f"Answered unknown: {scores['unknown']}\n")
    print(format_matrix(matrix, CLASS_NAMES))
    for name, values in scores["per_class"].items():
        print(
            f"{name:10} precision {values['precision']:.3f}"
            f"  recall {values['recall']:.3f}"
        )
    examples = pick_examples(mistakes)
    for mistake in examples:
        result = mistake["result"]
        print(f"{mistake['path']}: {result.label} ({result.reason})")

    REPORTS.mkdir(parents=True, exist_ok=True)
    name = f"{split}_{stress_kind}" if stress_kind else split
    report = {
        "split": split,
        "stress": stress_kind,
        **scores,
        "class_names": CLASS_NAMES,
        "confusion_matrix": matrix.tolist(),
        "mistakes": [
            {
                "path": m["path"],
                "true": m["label"],
                "answer": m["result"].label,
                "reason": m["result"].reason,
            }
            for m in mistakes
        ],
    }
    (REPORTS / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    picture = REPORTS / f"{name}_mistakes.png"
    picture.unlink(missing_ok=True)  # do not leave a picture from an older run
    if mistakes:
        draw_mistakes(examples, picture)
    print(f"\nSaved to {REPORTS}")


def classify_one(path: Path) -> None:
    """Print the answer for one picture and save a copy with it drawn on."""
    image = read_rgb(path)
    result = classify_shape(image)
    print(f"{result.label}: {result.reason}")
    if result.box is not None:
        left, top, width, height = result.box
        print(f"Found at: left {left}, top {top}, width {width}, height {height}")
        print(f"Side ratio {result.side_ratio:.2f}")
        print(f"Circularity {result.circularity:.2f}")

    ANNOTATED.mkdir(parents=True, exist_ok=True)
    output = ANNOTATED / f"{path.stem}_result.png"
    cv2.imwrite(str(output), cv2.cvtColor(annotate(image, result), cv2.COLOR_RGB2BGR))
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the OpenCV shape baseline")
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    parser.add_argument("--image", type=Path, help="classify this one picture instead")
    parser.add_argument(
        "--stress", choices=("noise", "shadow", "covered", "overlap", "clutter"),
        help="make every picture harder first, to see what breaks the rules",
    )
    options = parser.parse_args()

    if options.image:
        classify_one(options.image)
    else:
        evaluate(options.split, options.stress)


if __name__ == "__main__":
    main()
