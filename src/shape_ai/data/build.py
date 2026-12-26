"""Save a whole dataset to disk, check it, and draw a preview picture."""

from collections.abc import Iterator
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import CLASS_NAMES, SPLIT_NAMES, DatasetConfig
from .generator import Sample, make_sample
from .preprocess import letterbox

LABELS_FILE = "labels.csv"
INFO_FILE = "dataset_info.json"
COLUMNS = (
    "path", "split", "label", "index", "size", "side_ratio", "rotation",
    "center_x", "center_y", "shape_color", "background_color", "noise",
)


def iter_samples(config: DatasetConfig) -> Iterator[tuple[str, str, Sample]]:
    """Yield (split, relative path, sample) for every image in the recipe.

    Images are split by index: the first ones are train, then validation, then
    test. That is fair here because every image is drawn independently. Photos
    of the same real object would need to stay together in one split.
    """
    for label in CLASS_NAMES:
        index = 0
        for split, count in config.split_counts().items():
            for _ in range(count):
                path = f"{split}/{label}/{label}_{index:04d}.png"
                yield split, path, make_sample(config, label, index)
                index += 1


def write_dataset(config: DatasetConfig, output: Path) -> str:
    """Write images, labels.csv and dataset_info.json. Returns the fingerprint."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose another folder")

    for split in SPLIT_NAMES:
        for label in CLASS_NAMES:
            (output / split / label).mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()
    rows = []
    for split, path, sample in iter_samples(config):
        Image.fromarray(sample.image).save(output / path)
        _add_to_digest(digest, path, sample.image)
        rows.append(_row(split, path, sample))

    with (output / LABELS_FILE).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fingerprint = digest.hexdigest()
    info = {
        "config": asdict(config),
        "classes": CLASS_NAMES,
        "images": len(rows),
        "fingerprint": fingerprint,
    }
    (output / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return fingerprint


def verify_dataset(output: Path) -> list[str]:
    """Redraw every image from the saved recipe and compare with the files.

    Returns a list of problems. An empty list means everything matches.
    """
    info = json.loads((output / INFO_FILE).read_text(encoding="utf-8"))
    config = DatasetConfig(**info["config"])
    problems = []
    expected_paths = set()
    digest = hashlib.sha256()
    for _, path, sample in iter_samples(config):
        expected_paths.add(path)
        _add_to_digest(digest, path, sample.image)
        file = output / path
        if not file.exists():
            problems.append(f"missing: {path}")
        elif not np.array_equal(load_image(file), sample.image):
            problems.append(f"different pixels: {path}")
    found = {p.relative_to(output).as_posix() for p in output.rglob("*.png")}
    problems += [f"unexpected: {path}" for path in sorted(found - expected_paths)]
    if digest.hexdigest() != info["fingerprint"]:
        problems.append("the recipe no longer gives the saved fingerprint")
    return problems


def load_image(path: Path) -> np.ndarray:
    """Read an image file as an RGB uint8 array."""
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def write_preview(config: DatasetConfig, path: Path, columns: int = 8) -> None:
    """Draw a grid: one row per class, plus that class after preprocessing."""
    gap, label_width = 6, 130
    thumb = 96
    row_heights = [config.height, thumb]
    cell_width = config.width + gap
    block_height = sum(row_heights) + 3 * gap
    sheet = Image.new(
        "RGB",
        (label_width + columns * cell_width, block_height * len(CLASS_NAMES) + gap),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for row, label in enumerate(CLASS_NAMES):
        top = gap + row * block_height
        lower = top + config.height + gap
        draw.text((8, top + config.height // 2 - 8), label, fill="black", font_size=18)
        draw.text((8, lower + thumb // 2 - 7), "model input", fill="gray", font_size=14)
        for column in range(columns):
            image = make_sample(config, label, column).image
            left = label_width + column * cell_width
            sheet.paste(Image.fromarray(image), (left, top))
            small = Image.fromarray(letterbox(image, thumb))
            sheet.paste(small, (left + (config.width - thumb) // 2, lower))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def _add_to_digest(digest, path: str, image: np.ndarray) -> None:
    digest.update(path.encode())
    digest.update(image.tobytes())


def _row(split: str, path: str, sample: Sample) -> dict[str, object]:
    return {
        "path": path,
        "split": split,
        "label": sample.label,
        "index": sample.index,
        "size": f"{sample.size:.2f}",
        "side_ratio": "" if sample.side_ratio is None else f"{sample.side_ratio:.3f}",
        "rotation": f"{sample.rotation:.2f}",
        "center_x": f"{sample.center_x:.2f}",
        "center_y": f"{sample.center_y:.2f}",
        "shape_color": "#%02x%02x%02x" % sample.shape_color,
        "background_color": "#%02x%02x%02x" % sample.background_color,
        "noise": f"{sample.noise:.2f}",
    }
