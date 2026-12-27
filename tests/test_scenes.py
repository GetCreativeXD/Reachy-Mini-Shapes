"""Checks for the pictures of shapes held up in a busy room."""

from pathlib import Path

import numpy as np
import pytest

from shape_ai.data import scenes
from shape_ai.data.config import CLASS_NAMES, UNKNOWN_NAME
from shape_ai.data.extra import HELD_OUT_KINDS, kind_of
from shape_ai.data.scenes import EMPTY_PAGE, ROOM_ONLY, SCENE_KINDS, SIZE, draw_scene, iter_scenes


@pytest.mark.parametrize("kind", CLASS_NAMES + SCENE_KINDS + HELD_OUT_KINDS + (EMPTY_PAGE,))
def test_every_kind_draws_the_same_picture_again(kind: str):
    first, second = (draw_scene(kind, "train", 3) for _ in range(2))
    assert first.shape == (SIZE, SIZE, 3) and first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_splits_do_not_share_pictures():
    pictures = {draw_scene("circle", s, 0).tobytes() for s in ("train", "validation", "test")}
    assert len(pictures) == 3


def test_a_tilted_square_never_looks_like_a_rectangle():
    square = np.array([[-50, -50], [50, -50], [50, 50], [-50, 50]], dtype=float)
    for turn in (-14, 0, 14):
        for lean in (-14, 0, 14):
            corners = scenes._tilt(square, turn, lean)
            sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
            assert sides.max() / sides.min() < 1.1


def test_labels_and_held_out_kinds(monkeypatch: pytest.MonkeyPatch):
    for name in ("SHAPE_COUNTS", "UNKNOWN_COUNTS", "ROOM_COUNTS", "PAGE_COUNTS"):
        monkeypatch.setattr(scenes, name, dict.fromkeys(("train", "validation", "test"), 1))
    for name, _ in iter_scenes():
        split, label, _ = name.split("/")
        kind = kind_of(Path(name))
        assert (label == UNKNOWN_NAME) == (kind not in (*CLASS_NAMES, EMPTY_PAGE))
        assert kind != EMPTY_PAGE or label == "rectangle"
        assert kind not in HELD_OUT_KINDS or split == "test"
        assert kind != ROOM_ONLY or label == UNKNOWN_NAME
