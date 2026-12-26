"""Checks for the outlined and unknown shapes in data/extra."""

from pathlib import Path

import numpy as np
import pytest

from shape_ai.data import extra
from shape_ai.data.config import CLASS_NAMES, UNKNOWN_NAME
from shape_ai.data.extra import HELD_OUT_KINDS, TRAINED_KINDS, draw_extra, iter_extra, kind_of

ALL_KINDS = CLASS_NAMES + TRAINED_KINDS + HELD_OUT_KINDS


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_every_kind_draws_the_same_picture_again(kind: str):
    first, second = (draw_extra(kind, "train", 3) for _ in range(2))
    assert first.shape == (120, 160, 3) and first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_splits_do_not_share_pictures():
    splits = ("train", "validation", "test")
    pictures = {draw_extra("star", split, 0).tobytes() for split in splits}
    assert len(pictures) == 3


def test_an_outline_is_empty_inside():
    filled = draw_extra("circle", "train", 0, outlined=False).astype(int)
    outlined = draw_extra("circle", "train", 0, outlined=True).astype(int)
    changed = np.abs(filled - outlined).sum(axis=2) > 90
    rows, columns = np.nonzero(changed)
    assert changed[int(rows.mean()), int(columns.mean())]  # the middle differs


def test_held_out_kinds_are_only_in_the_test_split(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(extra, "OUTLINED_COUNTS", dict.fromkeys(extra.OUTLINED_COUNTS, 1))
    monkeypatch.setattr(extra, "UNKNOWN_COUNTS", dict.fromkeys(extra.UNKNOWN_COUNTS, 1))
    for name, _ in iter_extra():
        split, label, _ = name.split("/")
        kind = kind_of(Path(name))
        assert (label == UNKNOWN_NAME) == (kind in TRAINED_KINDS + HELD_OUT_KINDS)
        if kind in HELD_OUT_KINDS:
            assert split == "test"
