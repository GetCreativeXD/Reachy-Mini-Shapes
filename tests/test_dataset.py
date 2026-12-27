"""Tests for the dataset step. Run with: python -m pytest tests/test_dataset.py"""

import csv
from pathlib import Path

import numpy as np
import pytest

from shape_ai.data.build import (
    load_image,
    verify_dataset,
    write_dataset,
    write_preview,
)
from shape_ai.data.config import (
    CLASS_NAMES,
    MAX_RECTANGLE_RATIO,
    MIN_RECTANGLE_RATIO,
    DatasetConfig,
)
from shape_ai.data.generator import (
    LUMA,
    _area,
    _draw_mask,
    _outline,
    _place,
    _rotate,
    make_sample,
)
from shape_ai.data.preprocess import letterbox, to_model_input

CONFIG = DatasetConfig()
SMALL = DatasetConfig(images_per_class=20)


def files_in(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


# --- Same seed, same dataset -------------------------------------------------


def test_same_seed_writes_identical_files(tmp_path):
    first = write_dataset(SMALL, tmp_path / "a")
    second = write_dataset(SMALL, tmp_path / "b")
    assert first == second
    assert files_in(tmp_path / "a") == files_in(tmp_path / "b")


def test_different_seed_gives_different_images():
    other = DatasetConfig(seed=CONFIG.seed + 1)
    for label in CLASS_NAMES:
        a = make_sample(CONFIG, label, 0).image
        assert not np.array_equal(a, make_sample(other, label, 0).image)


def test_verify_notices_changed_missing_and_extra_images(tmp_path):
    write_dataset(SMALL, tmp_path)
    assert verify_dataset(tmp_path) == []
    images = sorted((tmp_path / "train" / "circle").glob("*.png"))
    images[0].write_bytes(images[1].read_bytes())
    images[2].rename(images[2].with_name("extra.png"))
    problems = " ".join(verify_dataset(tmp_path))
    assert "different pixels" in problems
    assert "missing" in problems
    assert "unexpected" in problems


def test_existing_dataset_is_never_overwritten(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        write_dataset(SMALL, tmp_path)


# --- Splits and labels -------------------------------------------------------


def test_splits_are_balanced_labeled_and_never_share_an_image(tmp_path):
    write_dataset(SMALL, tmp_path)
    with (tmp_path / "labels.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    for split, count in SMALL.split_counts().items():
        for label in CLASS_NAMES:
            matching = [r for r in rows if r["split"] == split and r["label"] == label]
            assert len(matching) == count
            assert all(r["path"].startswith(f"{split}/{label}/") for r in matching)
    pixels = [load_image(tmp_path / r["path"]).tobytes() for r in rows]
    assert len(set(pixels)) == len(rows)


# --- Shapes are what their labels say ----------------------------------------


def test_square_and_rectangle_ratios_keep_the_gap():
    for index in range(CONFIG.images_per_class):
        assert make_sample(CONFIG, "square", index).side_ratio == 1.0
        ratio = make_sample(CONFIG, "rectangle", index).side_ratio
        assert MIN_RECTANGLE_RATIO <= ratio <= MAX_RECTANGLE_RATIO


@pytest.mark.parametrize("label", CLASS_NAMES)
def test_every_class_covers_the_same_area_for_the_same_size(label):
    rng = np.random.default_rng(0)
    for _ in range(50):
        points, _ = _outline(rng, label, CONFIG)
        assert _area(points) == pytest.approx(1.0)


@pytest.mark.parametrize("label", CLASS_NAMES)
def test_largest_shapes_always_fit_inside_the_margin(label):
    rng = np.random.default_rng(1)
    for _ in range(500):
        points, _ = _outline(rng, label, CONFIG)
        points = _rotate(points * CONFIG.max_size, rng.uniform(0, 360))
        placed, _ = _place(rng, points, CONFIG)
        assert placed.min() >= CONFIG.margin - 1e-6
        assert placed[:, 0].max() <= CONFIG.width - CONFIG.margin + 1e-6
        assert placed[:, 1].max() <= CONFIG.height - CONFIG.margin + 1e-6


def test_shape_and_background_differ_in_brightness():
    for label in CLASS_NAMES:
        for index in range(100):
            s = make_sample(CONFIG, label, index)
            gap = np.array(s.shape_color) @ LUMA - np.array(s.background_color) @ LUMA
            assert abs(gap) >= CONFIG.min_contrast - 1e-6


# --- Preprocessing keeps proportions -----------------------------------------


def drawn_side_ratio(image: np.ndarray) -> float:
    """Measure long side / short side of a bright upright box in an image."""
    bright = image[..., 0] > 127
    height = int(bright.any(axis=1).sum())
    width = int(bright.any(axis=0).sum())
    return max(height, width) / min(height, width)


@pytest.mark.parametrize("frame", [(120, 160), (160, 120), (480, 640), (720, 1280)])
def test_letterbox_keeps_a_square_square(frame):
    image = np.zeros((*frame, 3), dtype=np.uint8)
    side = min(frame) // 2
    image[10 : 10 + side, 10 : 10 + side] = 255
    result = letterbox(image)
    assert result.shape == (160, 160, 3)
    assert drawn_side_ratio(result) == pytest.approx(1.0, abs=0.08)


def test_letterbox_keeps_a_rectangle_ratio():
    points = np.array([[20, 30], [104, 30], [104, 90], [20, 90]], dtype=float)
    mask = (_draw_mask(points, CONFIG) * 255).astype(np.uint8)
    image = np.repeat(mask[..., None], 3, axis=2)
    assert drawn_side_ratio(letterbox(image)) == pytest.approx(1.4, abs=0.1)


def test_model_input_has_the_layout_pytorch_expects():
    result = to_model_input(make_sample(CONFIG, "circle", 0).image, size=64)
    assert result.shape == (3, 64, 64)
    assert result.dtype == np.float32
    assert 0 <= result.min() and result.max() <= 1


def test_preprocessing_rejects_gray_images():
    with pytest.raises(ValueError, match="RGB"):
        letterbox(np.zeros((10, 10), dtype=np.uint8))


def test_preview_is_written(tmp_path):
    write_preview(CONFIG, tmp_path / "preview.png", columns=2)
    assert load_image(tmp_path / "preview.png").std() > 0
