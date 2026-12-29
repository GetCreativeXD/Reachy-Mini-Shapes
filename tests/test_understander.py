"""Checks for understanding questions. CLIP is large, so most checks do without it."""

from pathlib import Path

import pytest

from shape_ai.describe.eyes import load_clip
from shape_ai.speech.commands import Command, Intent
from shape_ai.speech.replies import fixed_reply
from shape_ai.speech.understander import ANSWERS, IntentNetwork, Understander, add_shape
from shape_ai.speech.wordings import read_wordings, simplify, write_out

MODELS = Path(__file__).parents[1] / "models"


class Scripted(Understander):
    """The real decisions, with invented answers in place of the network's."""

    def __init__(self, command: Command | None, sureness: float) -> None:
        self.answer = command, sureness
        self._offer = None

    def _best(self, question: str) -> tuple[Command | None, float]:
        return self.answer


DESCRIBE = Command(Intent.DESCRIBE)


def test_when_sure_it_does_what_you_ask():
    assert Scripted(DESCRIBE, 0.9).understand("what have we here") == DESCRIBE


def test_when_unsure_it_asks_back_and_accepts_yes():
    understander = Scripted(DESCRIBE, 0.5)
    command = understander.understand("hm this thing")
    assert command == Command(Intent.NOT_UNDERSTOOD, guess=Intent.DESCRIBE)
    assert "Should I describe the object?" in fixed_reply(command)
    assert understander.score("Yes, please.") == 1
    assert understander.understand("Yes, please.") == DESCRIBE


def test_yes_means_nothing_without_an_offer():
    assert Scripted(None, 0.9).understand("yes") == Command(Intent.NOT_UNDERSTOOD)


def test_it_needs_to_be_surer_before_it_stops():
    command = Scripted(Command(Intent.QUIT), 0.7).understand("I have to finish this")
    assert command.guess is Intent.QUIT


def test_other_talk_has_no_score():
    assert Scripted(None, 0.9).score("Dinner is ready.") == 0


@pytest.mark.parametrize(
    ("intent", "question", "command"),
    [
        (Intent.FIND, "could this be a circle?", Command(Intent.FIND, "circle")),
        (Intent.FIND, "any triangles here", Command(Intent.FIND, "triangle")),
        (Intent.FIND, "is the plate round", Command(Intent.FIND, "circle")),
        (Intent.FIND, "find a star", Command(Intent.FIND, None)),
        (Intent.FIND, "is it a square or a rectangle", Command(Intent.WHAT_SHAPE)),
        (Intent.WHAT_SHAPE, "a square, right?", Command(Intent.FIND, "square")),
        (Intent.WHAT_SHAPE, "tell me the shape", Command(Intent.WHAT_SHAPE)),
    ],
)
def test_the_shape_comes_from_the_words(intent: Intent, question: str, command: Command):
    assert add_shape(intent, question) == command


def test_one_line_stands_for_many_sentences():
    assert write_out("(can|could) you see (it|)") == [
        "can you see it", "can you see", "could you see it", "could you see"
    ]
    assert "find a triangle" in write_out("find a {shape}")


def test_the_wordings_cover_every_answer():
    for name in ("train", "test"):
        assert set(read_wordings(name)) == set(ANSWERS)


def test_simplify_ignores_how_it_is_written():
    assert simplify("What’s THIS?") == simplify("what's this") == "whats this"


def test_the_network_has_one_number_for_every_answer():
    assert IntentNetwork().layers[-1].out_features == len(ANSWERS)


@pytest.mark.skipif(
    not (MODELS / "understander.pt").exists() or not (MODELS / "clip" / "ViT-B-32.pt").exists(),
    reason="needs the trained network and CLIP",
)
def test_the_trained_network():
    clip = load_clip(MODELS / "clip" / "ViT-B-32.pt")
    understander = Understander.load(MODELS / "understander.pt", clip)
    expected = {
        "What shape do you see?": Intent.WHAT_SHAPE,
        "Describe the object": Intent.DESCRIBE,
        "What am I holding?": Intent.DESCRIBE,
        "Tell me more about it.": Intent.TELL_MORE,
        "Tell me something about this.": Intent.TELL_MORE,  # Ben said this four times
        "Who makes this?": Intent.TELL_MORE,
        "Search for similar examples": Intent.SIMILAR,
        "help": Intent.HELP,
        "quit": Intent.QUIT,
    }
    assert {q: understander.understand(q).intent for q in expected} == expected
    assert understander.understand("Find a triangle") == Command(Intent.FIND, "triangle")
    assert understander.score("Test reps.") == understander.score("Nope.") == 0
