"""Check the list of object photos and how objects are cut out, without the internet."""

from pathlib import Path
import sys

import numpy as np
import pytest

from shape_ai.data.held import PHOTO_USES
from shape_ai.data.config import ANSWER_NAMES, SPLIT_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_open_images as objects  # noqa: E402


def test_the_list_is_complete_and_no_photo_is_in_two_splits():
    rows = objects.read_list(objects.LIST)
    assert {row["split"] for row in rows} == set(SPLIT_NAMES)
    assert {row["label"] for row in rows} == set(ANSWER_NAMES)
    assert all(row["license"] and row["page"] for row in rows)
    photos = [(row["collection"], row["image"]) for row in rows]
    assert len(photos) == len(set(photos))
    assert len({row["file"] for row in rows}) == len(rows)


def test_some_kinds_of_objects_are_only_for_testing():
    splits = {row["split"] for row in objects.read_list(objects.LIST)
              if row["object"] in ("light-switch", "flying-disc", "calculator")}
    assert splits == {"test"}


@pytest.mark.parametrize("box", [(0.4, 0.6, 0.3, 0.7), (0.0, 0.2, 0.0, 0.4), (0.8, 1.0, 0.6, 1.0)])
def test_the_cut_is_square_and_holds_the_whole_object(box: tuple[float, float, float, float]):
    photo = np.zeros((300, 600, 3), dtype=np.uint8)
    left, right, top, bottom = box
    photo[round(top * 300) : round(bottom * 300), round(left * 600) : round(right * 600)] = 255
    cut = objects.cut_object(photo, box, share=0.6)
    assert cut.shape == (200, 200, 3)  # 120 pixels of object, divided by 0.6
    assert (cut == 255).all(axis=2).sum() == 120 * 120


def test_no_background_photo_is_in_two_splits_or_shows_a_labeled_object():
    rows = objects.read_backgrounds(objects.BACKGROUNDS)
    photos = [row["image"] for row in rows]
    assert len(photos) == len(set(photos))
    assert {(row["split"], row["use"]) for row in rows} == {
        (split, use) for split in SPLIT_NAMES for use in PHOTO_USES
    }
    assert not set(photos) & {row["image"] for row in objects.read_list(objects.LIST)}
    assert all(row["license"] and row["page"] for row in rows)
