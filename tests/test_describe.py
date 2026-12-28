"""Checks for the long description. They need no trained model and no download."""

import pickle
from pathlib import Path
from random import Random
import zipfile

import cv2
import numpy as np
import pytest
import torch

from shape_ai.app.result import ShapeResult
from shape_ai.data.config import CLASS_NAMES
from shape_ai.describe import wording
from shape_ai.describe.captions import END, START, choose_words, clean, to_numbers
from shape_ai.describe.clip_file import read_weights
from shape_ai.describe.describer import Describer, fits_the_facts, fits_the_guesses
from shape_ai.describe.eyes import EYE_WIDTH, PATCHES, PICTURE_SIZE, prepare
from shape_ai.describe.locate import SIDE, Thing, locate
from shape_ai.describe.measure import COLORS, Facts, color_names, measure
from shape_ai.describe.names import Guess, read_names
from shape_ai.describe.pieces import WordCutter
from shape_ai.describe.writer import Writer, write

CUTTER = WordCutter()
BLUE, YELLOW = (30, 60, 200), (240, 220, 40)


def result(shape: str | None = "square", best_guess: str = "square") -> ShapeResult:
    return ShapeResult("p", shape, best_guess, 0.93, (), "")


def drawn_box(left: int, top: int, width: int, height: int, color=BLUE) -> np.ndarray:
    picture = np.full((SIDE, SIDE, 3), 230, np.uint8)
    picture[top : top + height, left : left + width] = color
    return picture


# --- Facts from pixels -------------------------------------------------------


@pytest.mark.parametrize(
    ("rgb", "name"),
    [
        ((10, 10, 10), "black"), ((128, 128, 128), "gray"), ((250, 250, 250), "white"),
        ((220, 20, 20), "red"), ((250, 130, 20), "orange"), ((240, 220, 40), "yellow"),
        ((30, 160, 50), "green"), ((30, 60, 200), "blue"), ((110, 30, 160), "purple"),
        ((240, 90, 170), "pink"), ((110, 60, 25), "brown"), ((215, 180, 140), "light brown"),
    ],
)
def test_colors_get_everyday_names(rgb: tuple, name: str):
    assert COLORS[color_names(np.array([rgb], np.uint8))[0]] == name


def test_a_plain_box_is_measured():
    thing = locate(drawn_box(20, 40, 200, 100), "rectangle", None)
    facts = measure(thing)
    assert thing.is_flat_picture
    assert [name for name, _ in facts.colors] == ["blue"]
    assert facts.is_plain and not facts.is_busy and not facts.tall
    assert facts.size == pytest.approx(200 * 100 / SIDE**2, rel=0.05)
    assert (facts.x, facts.y) == pytest.approx((120 / SIDE, 90 / SIDE), abs=0.01)
    assert facts.ratio == pytest.approx(2, rel=0.05)
    assert facts.tilt == pytest.approx(0, abs=1)


@pytest.mark.parametrize("degrees", [-20, 20])
def test_tilt_to_the_right_is_positive(degrees: int):
    # Turn the corners of an upright box. In a picture y grows downward, so a positive
    # angle turns clockwise, and the top of the box moves to the right.
    angle = np.radians(degrees)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = np.array([[-50, -100], [50, -100], [50, 100], [-50, 100]]) @ turn.T + SIDE / 2
    mask = cv2.fillPoly(np.zeros((SIDE, SIDE), np.uint8), [corners.astype(np.int32)], 1) > 0
    facts = measure(Thing(drawn_box(0, 0, 1, 1), mask))
    assert facts.tilt == pytest.approx(degrees, abs=2)
    assert facts.tall


def test_nothing_to_find_in_an_empty_picture():
    assert locate(np.full((60, 80, 3), 200, np.uint8), None, None) is None


# --- Words -------------------------------------------------------------------


def test_captions_are_cleaned_and_gender_neutral():
    assert clean("A man's holding HIS red cup.") == "a person s holding their red cup".split()
    assert clean("a young male person") == ["a", "young", "person"]


def test_rare_words_are_not_learned():
    words = choose_words([["a", "cup"]] * 5 + [["a", "zebra"]])
    assert words[3:] == ["a", "cup"]
    number = {word: place for place, word in enumerate(words)}
    assert to_numbers(["a", "cup"], number) == [START, 3, 4, END]
    assert to_numbers(["a", "zebra"], number) is None


def test_words_are_cut_like_clip_does():
    # These numbers come from OpenAI's own program.
    assert CUTTER.cut_text("a photo of a cat") == [320, 1125, 539, 320, 2368]
    assert len(CUTTER.cut("swordfish")) == 2


def test_the_name_list_is_clean():
    names = read_names()
    assert len(names) == len(set(names)) > 50
    assert all(CUTTER.cut_text(name) for name in names)


def test_contradictions_are_dropped():
    facts = Facts((("blue", 0.9),), 0, 0.2, 0.5, 0.5, 1, True, 0)
    assert fits_the_facts("a person holding a blue box", "square", facts)
    assert not fits_the_facts("a person holding a red box", "square", facts)
    assert not fits_the_facts("a round blue plate", "square", facts)
    assert fits_the_facts("a round plate", "circle", facts)
    assert not fits_the_facts("a picture of a picture", "square", facts)


def test_things_that_clip_ruled_out_are_dropped():
    guesses = [Guess("a coaster", 0.9), Guess("a sticker", 0.05), Guess("a cup", 0.01)]
    assert fits_the_guesses("a person holding a small sticker", guesses)
    assert fits_the_guesses("a person holding something", guesses)
    assert not fits_the_guesses("a person holding a cup", guesses)


# --- Our own writer ----------------------------------------------------------


def test_the_writer_cannot_see_the_next_words():
    torch.manual_seed(0)
    writer = Writer(20).eval()
    seen = torch.randn(1, PATCHES, EYE_WIDTH)
    first = writer(seen, torch.tensor([[START, 5, 6, 7]]))
    second = writer(seen, torch.tensor([[START, 5, 9, 9]]))
    assert torch.allclose(first[:, :2], second[:, :2], atol=1e-5)
    assert not torch.allclose(first[:, 2:], second[:, 2:], atol=1e-3)


def test_the_writer_learns_and_the_picture_decides_the_sentence():
    """A tiny training: two pictures, two sentences. Then it must tell them apart."""
    torch.manual_seed(0)
    writer = Writer(8)
    seen = torch.randn(2, PATCHES, EYE_WIDTH)
    words = torch.tensor([[START, 3, 4, 5, END], [START, 3, 6, 7, END]])
    optimizer = torch.optim.AdamW(writer.parameters(), lr=1e-3)
    for _ in range(40):
        scores = writer(seen, words[:, :-1])
        loss = torch.nn.functional.cross_entropy(scores.flatten(0, 1), words[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    writer.eval()
    assert loss < 0.1
    assert [draft for draft, _ in write(writer, seen[:1], 3, seed=1)] == [[3, 4, 5]] * 3
    assert [draft for draft, _ in write(writer, seen[1:], 3, seed=1)] == [[3, 6, 7]] * 3


# --- The CLIP file -----------------------------------------------------------


def test_a_dangerous_clip_file_is_refused(tmp_path: Path):
    """A pickle can ask to run a program. Ours must say no."""

    class Attack:
        def __reduce__(self):
            return print, ("this must never run",)

    path = tmp_path / "bad.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x/data.pkl", pickle.dumps(Attack()))
    with pytest.raises(pickle.UnpicklingError):
        read_weights(path)


def test_pictures_get_the_size_clip_needs():
    assert prepare(np.zeros((90, 160, 3), np.uint8)).shape == (3, PICTURE_SIZE, PICTURE_SIZE)


# --- The whole answer --------------------------------------------------------


class FakeClip:
    def look(self, pictures: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(pictures), PATCHES, EYE_WIDTH)


class FakeNames:
    def __init__(self, *guesses: Guess) -> None:
        self.guesses = list(guesses)

    def guess(self, seen: torch.Tensor) -> list[Guess]:
        return self.guesses


class FakeAuthor:
    def sentences(self, seen: torch.Tensor, seed: int) -> list[tuple[str, float]]:
        return [("a red cat", 0.4), ("a person holding a box", 0.3)]


def describer(*guesses: Guess) -> Describer:
    return Describer(FakeClip(), FakeNames(*guesses), FakeAuthor(), None)


def noisy_photo() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 255, (200, 200, 3), np.uint8)


def test_the_same_picture_gives_the_same_description():
    picture = drawn_box(200, 200, 100, 100)
    assert describer().describe(picture, result()) == describer().describe(picture, result())


def test_other_pictures_give_other_descriptions():
    boxes = [(200, 200, 100, 100, BLUE), (20, 30, 80, 80, YELLOW), (150, 150, 220, 220, BLUE)]
    answers = {describer().describe(drawn_box(*box), result()) for box in boxes}
    assert len(answers) == 3
    blue, yellow = (describer().describe(drawn_box(*box), result()) for box in boxes[:2])
    assert "blue" in blue and "yellow" in yellow
    assert "high up and to my left" in yellow


def test_the_shape_always_comes_from_our_model():
    for shape in CLASS_NAMES:
        answer = describer(Guess("a mug", 0.99)).describe(noisy_photo(), result(shape, shape))
        assert answer.startswith(f"I see a {shape}.")
    unsure = describer().describe(noisy_photo(), result(None, "unknown"))
    assert unsure.startswith("I'm not sure about the shape.")


def test_guesses_sound_like_guesses():
    sure = describer(Guess("a mug", 0.9)).describe(noisy_photo(), result())
    assert "It looks like a mug." in sure or "I think it is a mug." in sure
    unsure = describer(Guess("a mug", 0.4), Guess("a cup", 0.3)).describe(noisy_photo(), result())
    assert "a mug or a cup" in unsure
    unknown = describer(Guess("a mug", 0.1)).describe(noisy_photo(), result())
    assert "mug" not in unknown
    # "a red cat" was the best sentence, but nothing red was measured.
    assert "a person holding a box" in sure and "cat" not in sure


def test_it_never_says_100_percent():
    sure = ShapeResult("p", "square", "square", 1.0, (), "")
    assert "99 percent" in wording.certainty_sentence(sure, Random(0))
