"""Checks for taking webcam photos. No camera or window is needed."""

from pathlib import Path
import sys

import numpy as np
import pytest

from shape_ai.data.build import load_image
from shape_ai.data.photos import SAVED_SIZE, PhotoAlbum, summarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import take_photos  # noqa: E402

PHOTO = np.random.default_rng(0).integers(0, 256, (720, 720, 3), dtype=np.uint8)


def test_photos_are_numbered_and_never_overwritten(tmp_path: Path):
    first = PhotoAlbum(tmp_path, "train", "desk").save(PHOTO, "circle")
    second = PhotoAlbum(tmp_path, "train", "desk").save(PHOTO, "circle")  # a later run
    assert first == tmp_path / "train" / "circle" / "desk_0000.png"
    assert second.name == "desk_0001.png"
    assert load_image(first).shape == (SAVED_SIZE, SAVED_SIZE, 3)
    assert summarize(tmp_path)["train"]["circle"] == 2


def test_a_place_can_only_be_in_one_split(tmp_path: Path):
    PhotoAlbum(tmp_path, "train", "desk").save(PHOTO, "circle")
    PhotoAlbum(tmp_path, "train", "desk")
    PhotoAlbum(tmp_path, "test", "desk-2")  # another place, although the name starts the same
    with pytest.raises(ValueError, match="already has train photos"):
        PhotoAlbum(tmp_path, "test", "desk")


@pytest.mark.parametrize("place", ["", "My Desk", "../desk", "desk_1"])
def test_strange_place_names_are_refused(tmp_path: Path, place: str):
    with pytest.raises(ValueError, match="place name"):
        PhotoAlbum(tmp_path, "train", place)


def test_undo_only_deletes_photos_from_this_run(tmp_path: Path):
    old = PhotoAlbum(tmp_path, "train", "desk").save(PHOTO, "circle")
    album = PhotoAlbum(tmp_path, "train", "desk")
    new = album.save(PHOTO, "square")
    assert album.undo() == new and not new.exists()
    assert album.undo() is None and old.exists()


def test_keys_choose_the_label_and_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    keys = iter([ord(" "), ord("3"), ord(" "), ord(" "), ord("u"), 255, ord("q")])
    monkeypatch.setattr(take_photos.cv2, "imshow", lambda name, view: None)
    monkeypatch.setattr(take_photos.cv2, "waitKey", lambda wait: next(keys))
    monkeypatch.setattr(take_photos, "window_closed", lambda window: False)
    take_photos.take_photos([PHOTO] * 10, PhotoAlbum(tmp_path, "test", "sofa"))
    counts = summarize(tmp_path)["test"]
    assert counts["circle"] == 1 and counts["square"] == 1
    assert sum(counts.values()) == 2
