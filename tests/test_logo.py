"""Checks for recognizing logos, without CLIP and without the internet."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shape_ai.app.result import ShapeResult
from shape_ai.describe.names import Guess
from shape_ai.logo import finder
from shape_ai.logo.finder import Brand, Logo, LogoFinder, cut_pieces, logo_sentence, read_brands
from shape_ai.lookup import answers, exact
from shape_ai.lookup.answers import PRIVATE_WORDS, tell_exactly
from shape_ai.lookup.wikipedia import OFFLINE, Article, LookupFailed, first_sentences
from shape_ai.reading.text_reader import Line

RESULT = ShapeResult("p", "circle", "circle", 0.9, (), "I see a circle.")
ACME = Logo(Brand("Acme", "Acme Inc."), 0.95)
WORDS = [Line("SUMMER SALE", 0.99, 200, 20, 50)]


@pytest.fixture
def facts(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A pretend Wikipedia, and no answers from the other websites."""
    fake = SimpleNamespace(asked=[], find=lambda name: Article("Mug", "A mug is a cup.", "mug"))

    def article(title: str) -> Article:
        fake.asked.append(title)
        return Article(title, "Acme makes everything.", "acme")

    fake.article = article
    monkeypatch.setattr(answers, "find_product", lambda *_: None)
    monkeypatch.setattr(exact, "search_wikipedia", lambda words: [])
    monkeypatch.setattr(exact, "ask_wikipedia", lambda titles: {})
    return fake


def test_the_list_of_brands_is_clean():
    brands = read_brands()
    names = [brand.name for brand in brands]
    assert len(names) == len(set(names)) > 150
    assert Brand("Apple", "Apple Inc.") in brands and Brand("Sony", "Sony") in brands


def test_the_pieces_cover_the_picture():
    picture = np.arange(100 * 60).reshape(100, 60)
    pieces = cut_pieces(picture)
    assert len(pieces) == 14 and pieces[0].shape == (100, 60)
    assert set(np.concatenate([piece.ravel() for piece in pieces[5:]])) == set(picture.ravel())


class FakeClip:
    """The first number says "Acme", the second one "anything else"."""

    def __init__(self, seen: float) -> None:
        self.seen = torch.nn.functional.normalize(torch.tensor([seen, 1.0]), dim=0)

    def text_meaning(self, texts: list[str]) -> torch.Tensor:
        assert all(text == text.lower() for text in texts)  # CLIP knows no capitals
        return torch.tensor([[1.0, 0.0] if "acme" in text else [0.0, 1.0] for text in texts])

    def look(self, pictures: torch.Tensor) -> torch.Tensor:
        return pictures

    def picture_meaning(self, seen: torch.Tensor) -> torch.Tensor:
        meaning = torch.tensor([[0.0, 1.0]]).repeat(len(seen), 1)
        meaning[3] = self.seen  # the logo is in one piece only
        return meaning


def look_for_acme(monkeypatch: pytest.MonkeyPatch, seen: float, has_words: bool) -> Logo | None:
    monkeypatch.setattr(finder, "read_names", lambda: ["a mug"])
    monkeypatch.setattr(finder, "OTHERS", ())
    monkeypatch.setattr(finder, "locate", lambda *_: None)
    cutter = SimpleNamespace(cut_text=lambda text: text)
    clip = FakeClip(seen)
    logos = LogoFinder(clip, cutter, [Brand("Acme", "Acme Inc.")], None)
    return logos.find(np.zeros((90, 120, 3), np.uint8), RESULT, has_words)


def test_a_logo_in_one_piece_is_enough(monkeypatch: pytest.MonkeyPatch):
    assert look_for_acme(monkeypatch, 5, False).brand.name == "Acme"
    assert look_for_acme(monkeypatch, 0.2, False) is None


def test_with_words_we_must_be_surer(monkeypatch: pytest.MonkeyPatch):
    seen = 1.025  # about 85% sure
    assert look_for_acme(monkeypatch, seen, False) is not None
    assert look_for_acme(monkeypatch, seen, True) is None


def test_a_name_that_was_just_read_is_not_said_twice():
    assert logo_sentence(ACME, "") == "I think I see the logo of Acme."
    assert logo_sentence(ACME, 'On it I read: "ACME".') is None
    assert logo_sentence(None, "") is None


def test_a_logo_alone_leads_to_the_brand(facts: SimpleNamespace):
    text, link = tell_exactly([Guess("a mug", 0.9)], [], facts, ACME)
    assert text == (
        "This looks like a mug with the logo of Acme. "
        "About the brand, Wikipedia says: Acme makes everything."
    )
    assert link == "acme" and facts.asked == ["Acme Inc."]


def test_the_logo_helps_when_the_words_do_not(facts: SimpleNamespace):
    text, _ = tell_exactly([Guess("a mug", 0.3)], WORDS, facts, ACME)
    assert text.startswith('On it I read: "Summer Sale". I think I see the logo of Acme. About')
    text, _ = tell_exactly([Guess("a mug", 0.9)], WORDS, facts)
    assert text.endswith("which one it is. It looks like a mug. Wikipedia says: A mug is a cup.")


def test_the_logo_on_a_private_thing(facts: SimpleNamespace):
    text, _ = tell_exactly([Guess("a laptop", 0.9)], WORDS, facts, ACME)
    assert text.startswith(f"{PRIVATE_WORDS} This looks like a laptop with the logo of Acme.")


def test_a_logo_without_the_internet(facts: SimpleNamespace):
    def offline(_):
        raise LookupFailed(OFFLINE)

    facts.article = offline
    text, _ = tell_exactly([], [], facts, ACME)
    assert text == f"I think I see the logo of Acme. {OFFLINE}"


def test_initials_do_not_end_a_sentence():
    assert first_sentences("The A. B. Acme Company makes sauce. It is old. Bye.", 1) == (
        "The A. B. Acme Company makes sauce."
    )
