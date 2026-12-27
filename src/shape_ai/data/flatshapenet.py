"""Choose useful pictures from FlatShapeNet and sort them into our own labels.

FlatShapeNet (https://github.com/reevald/FlatShapeNet, MIT License, Copyright (c) 2022
Moch. Galang Rivaldo) is a program that draws shapes with wobbly pen lines, like a person.
Its labels do not all mean the same as ours, so some pictures are left out:

    circle        many are really ovals; only the nearly round ones are kept
    rectangle     kept from a side ratio of 1.5, because our rule starts at 1.4 and the
                  wobbly lines make measuring a little uncertain
    rhombus       kept as unknown if clearly longer than wide, or it looks like a square
    kite, parallelogram     unknown
    trapezoid     unknown, and in the test split only, like in data/extra
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import CLASS_NAMES, UNKNOWN_NAME

SPLIT_FOLDERS = {"train": "train", "validation": "val", "test": "test"}  # ours -> theirs
KINDS: tuple[str, ...] = (*CLASS_NAMES, "kite", "parallelogram", "rhombus", "trapezoid")
TEST_ONLY_KINDS = ("trapezoid",)

SHAPE_COUNTS = {"train": 220, "validation": 40, "test": 40}
UNKNOWN_COUNTS = {"train": 80, "validation": 15, "test": 30}

MAX_CIRCLE_RATIO = 1.15
MIN_LONG_RATIO = 1.5


def side_ratio(image: np.ndarray, kind: str) -> float:
    """Measure long side / short side from the ink, which is darker than the white paper."""
    rows, columns = np.nonzero(image.min(axis=2) < 200)
    if kind == "circle":  # ovals are turned in any direction, so fit a real oval
        _, sides, _ = cv2.fitEllipse(np.stack([columns, rows], axis=1).astype(np.float32))
    else:  # the others are turned by 5 degrees at most
        sides = (np.ptp(rows), np.ptp(columns))
    return float(max(sides) / max(1, min(sides)))


def is_useful(image: np.ndarray, kind: str) -> bool:
    """Would our own rules give this picture the same label?"""
    if kind == "circle":
        return side_ratio(image, kind) <= MAX_CIRCLE_RATIO
    if kind in ("rectangle", "rhombus"):
        return side_ratio(image, kind) >= MIN_LONG_RATIO
    return True


def import_pictures(source: Path, output: Path) -> dict[str, int]:
    """Copy a selection to <output>/<split>/<label>/. Returns the number per split."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose another folder")
    totals: dict[str, int] = {}
    for split, their_split in SPLIT_FOLDERS.items():
        totals[split] = 0
        for kind in KINDS:
            if kind in TEST_ONLY_KINDS and split != "test":
                continue
            known = kind in CLASS_NAMES
            folder = output / split / (kind if known else UNKNOWN_NAME)
            folder.mkdir(parents=True, exist_ok=True)
            wanted = (SHAPE_COUNTS if known else UNKNOWN_COUNTS)[split]
            files = sorted((source / their_split / kind).glob("*.jpg"))
            kept = 0
            for file in files:
                if kept == wanted:
                    break
                with Image.open(file) as opened:
                    image = np.array(opened.convert("RGB"))
                if is_useful(image, kind):
                    Image.fromarray(image).save(folder / f"{kind}_{kept:04d}.png")
                    kept += 1
            if kept < wanted:
                raise ValueError(
                    f"only {kept} useful pictures of {wanted} in {source / their_split / kind}"
                )
            totals[split] += kept
    info = {
        "source": "https://github.com/reevald/FlatShapeNet",
        "license": "MIT, Copyright (c) 2022 Moch. Galang Rivaldo",
        "images": sum(totals.values()),
        "fingerprint": "not repeatable: the original program uses no seed",
    }
    (output / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    return totals
