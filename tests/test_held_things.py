"""Checks for the practice pictures of people who hold something. No download needed."""

import numpy as np

from shape_ai.data.held_things import CutOut, main_color, make_held_thing
from shape_ai.data.scenes import SIZE


def fake_photos() -> dict[str, list[np.ndarray]]:
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 4), np.uint8)
    hand = noise.copy()
    hand[..., 3] = 255
    plain = noise[..., :3]
    return {"face": [plain], "room": [plain], "cover": [plain], "hand": [hand]}


def cut_out(kind: str, color: tuple[int, int, int]) -> CutOut:
    return CutOut(kind, np.full((120, 100, 4), (*color, 255), np.uint8))


def test_the_sentences_name_the_thing_that_was_glued_in():
    things = [cut_out("cup", (200, 30, 30))]
    prints = [cut_out("bird", (30, 30, 200))]
    rng = np.random.default_rng(3)
    all_sentences = []
    for _ in range(40):
        picture, mask, sentences = make_held_thing(rng, fake_photos(), things, prints)
        assert picture.shape == (SIZE, SIZE, 3) and picture.dtype == np.uint8
        assert (mask > 127).mean() > 0.03
        assert 1 <= len(sentences) <= 3
        assert all(text.startswith("a person ") for text in sentences)
        all_sentences += sentences
    text = " / ".join(all_sentences)
    assert "red cup" in text and "a mug" in text
    assert "with birds on it" in text and "with a bird on it" in text


def test_a_color_is_only_named_when_it_is_clear():
    red = np.full((100, 3), (200, 30, 30), np.uint8)
    blue = np.full((100, 3), (30, 60, 200), np.uint8)
    assert main_color(red) == "red"
    assert main_color(np.vstack([red, blue])) is None
