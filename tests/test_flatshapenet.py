"""Checks for choosing FlatShapeNet pictures and for importing photos."""

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from shape_ai.data import flatshapenet
from shape_ai.data.config import CLASS_NAMES
from shape_ai.data.flatshapenet import KINDS, import_pictures, is_useful, side_ratio

PROJECT = Path(__file__).resolve().parents[1]


def paper() -> np.ndarray:
    return np.full((224, 224, 3), 255, dtype=np.uint8)


def drawn_rectangle(width: int, height: int) -> np.ndarray:
    corner = (112 - width // 2, 112 - height // 2)
    end = (112 + width // 2, 112 + height // 2)
    return cv2.rectangle(paper(), corner, end, (0, 0, 0), 4)


def drawn_oval(long: int, short: int) -> np.ndarray:
    return cv2.ellipse(paper(), (112, 112), (long // 2, short // 2), 40, 0, 360, (0, 0, 0), 4)


def test_rectangles_too_close_to_a_square_are_left_out():
    assert side_ratio(drawn_rectangle(160, 80), "rectangle") == pytest.approx(2, abs=0.1)
    assert is_useful(drawn_rectangle(160, 80), "rectangle")
    assert not is_useful(drawn_rectangle(130, 105), "rectangle")


def test_turned_ovals_are_not_circles():
    assert is_useful(drawn_oval(120, 118), "circle")
    assert not is_useful(drawn_oval(150, 100), "circle")


def test_import_sorts_into_our_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for counts in ("SHAPE_COUNTS", "UNKNOWN_COUNTS"):
        monkeypatch.setattr(
            flatshapenet, counts, dict.fromkeys(("train", "validation", "test"), 1)
        )
    for split in ("train", "val", "test"):
        for kind in KINDS:
            folder = tmp_path / "dataset" / split / kind
            folder.mkdir(parents=True)
            image = drawn_oval(120, 118) if kind == "circle" else drawn_rectangle(160, 80)
            Image.fromarray(image).save(folder / f"{kind}-0.jpg")
    output = tmp_path / "out"
    totals = import_pictures(tmp_path / "dataset", output)
    # Four shapes and three unknown kinds; the test split also has trapezoids.
    assert totals == {"train": 7, "validation": 7, "test": 8}
    assert {f.name for f in (output / "train").iterdir()} == {*CLASS_NAMES, "unknown"}
    assert not list(output.glob("train/unknown/trapezoid*"))
    assert list(output.glob("test/unknown/trapezoid*"))
    with pytest.raises(FileExistsError):
        import_pictures(tmp_path / "dataset", output)


def test_photos_are_labeled_by_file_name(tmp_path: Path):
    folder = tmp_path / "phone"
    folder.mkdir()
    for name in ("circle2.jpeg", "Square.jpg", "holiday.jpg"):
        Image.fromarray(paper()).save(folder / name)
    result = subprocess.run(
        [sys.executable, PROJECT / "scripts" / "import_photos.py", folder,
         "--split", "test", "--place", "phone", "--photos", tmp_path / "photos"],
        capture_output=True, text=True, check=True,
    )
    assert "holiday.jpg: skipped" in result.stdout
    found = {p.relative_to(tmp_path / "photos").as_posix()
             for p in (tmp_path / "photos").rglob("*.png")}
    assert found == {"test/circle/phone_0000.png", "test/square/phone_0000.png"}


def test_a_drawing_in_two_splits_is_refused(tmp_path: Path):
    Image.fromarray(paper()).save(tmp_path / "a.png")
    table = tmp_path / "list.csv"
    table.write_text(
        "file,label,drawing,split\na.png,circle,circle-a,train\na.png,circle,circle-a,test\n"
    )
    result = subprocess.run(
        [sys.executable, PROJECT / "scripts" / "import_photos.py", tmp_path,
         "--list", table, "--photos", tmp_path / "photos"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0 and "already has train photos" in result.stderr
