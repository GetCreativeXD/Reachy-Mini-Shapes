"""Checks for looking things up. Nothing goes online: a fake Wikipedia gives the answers."""

import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from shape_ai.app.result import ShapeResult
from shape_ai.describe.describer import Description
from shape_ai.describe.names import Guess, read_names
from shape_ai.describe.wording import SURE_NAME
from shape_ai.lookup import wikipedia
from shape_ai.lookup.answers import NO_NAMES, SURE_ENOUGH, SWITCHED_OFF, UNSURE, tell_more
from shape_ai.lookup.wikipedia import (
    BUSY, LONGEST, OFFLINE, Article, LookupFailed, Wikipedia, choose, first_sentences,
    possible_titles, read_titles,
)
from shape_ai.speech.commands import Intent, parse
from shape_ai.speech.conversation import Conversation
from shape_ai.speech.speaker import Speaker

MUG = Article("Mug", "A mug is a type of cup.", "https://en.wikipedia.org/wiki/Mug")


def page(title: str, extract: str = "Some text.", **more: object) -> dict:
    return {"title": title, "extract": extract, "fullurl": f"https://x/{title}", **more}


# --- Which article? ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "titles"),
    [
        ("a mug", ["Mug"]),
        ("a flamingo cup", ["Flamingo cup", "Cup"]),
        ("a slice of pizza", ["Slice of pizza", "Pizza"]),
        ("a speaker", ["Loudspeaker"]),  # from article_titles.txt
        ("sunglasses", ["Sunglasses"]),
    ],
)
def test_titles_to_try(name: str, titles: list[str]):
    assert possible_titles(name, read_titles()) == titles


def test_every_name_in_the_titles_file_is_one_the_robot_can_say():
    assert set(read_titles()) <= set(read_names())


def test_the_first_real_article_wins():
    reply = {
        "normalized": [{"from": "Cell phone", "to": "Cell phone "}],
        "redirects": [{"from": "Cell phone ", "to": "Mobile phone"}],
        "pages": [
            {"title": "Flamingo cup", "missing": True},
            page("Mobile phone"),
            page("Tablet", pageprops={"disambiguation": ""}),
        ],
    }
    assert choose(["Flamingo cup", "Cell phone"], reply).title == "Mobile phone"
    assert choose(["Tablet"], reply) is None  # a page that only lists meanings


# --- Easy to listen to -------------------------------------------------------


def test_only_the_start_without_brackets():
    text = "A mug (UK: /mʌɡ (x)/) is a cup , made of clay. It holds tea.\nIt is old."
    assert first_sentences(text) == "A mug is a cup, made of clay. It holds tea."


def test_a_very_long_sentence_is_cut_after_a_word():
    short = first_sentences("word " * 200)
    assert len(short) <= LONGEST + 3
    assert short.endswith("word...")


# --- What goes out -----------------------------------------------------------


def test_only_the_name_is_sent_and_only_once(monkeypatch: pytest.MonkeyPatch):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(request)
        return io.StringIO(json.dumps({"query": {"pages": [page("Mug")]}}))

    monkeypatch.setattr(wikipedia, "urlopen", fake_urlopen)
    source = Wikipedia()
    assert source.find("a mug").title == "Mug"
    assert source.find("a mug").title == "Mug"
    assert len(sent) == 1
    address = urlsplit(sent[0].full_url)
    assert (address.scheme, address.netloc) == ("https", "en.wikipedia.org")
    assert parse_qs(address.query)["titles"] == ["Mug"]
    assert sent[0].data is None  # nothing is uploaded
    assert dict(sent[0].header_items()) == {"User-agent": wikipedia.USER_AGENT}


@pytest.mark.parametrize("answer", ["<html>", "[]", '{"error": {}}'])
def test_a_strange_reply_is_a_failed_lookup(monkeypatch: pytest.MonkeyPatch, answer: str):
    monkeypatch.setattr(wikipedia, "urlopen", lambda *_, **__: io.StringIO(answer))
    monkeypatch.setattr(wikipedia, "PAUSES", (0, 0))
    with pytest.raises(LookupFailed):
        Wikipedia().find("a mug")


def test_a_busy_wikipedia_is_not_called_offline(monkeypatch: pytest.MonkeyPatch):
    def too_many(request, timeout):
        raise HTTPError(request.full_url, 429, "Too many requests", {}, None)

    monkeypatch.setattr(wikipedia, "urlopen", too_many)
    with pytest.raises(LookupFailed, match="Try again") as failed:
        Wikipedia().find("a mug")
    assert str(failed.value) == BUSY


def test_offline_is_tried_again_the_next_time(monkeypatch: pytest.MonkeyPatch):
    def no_internet(*_, **__):
        raise URLError("no internet")

    monkeypatch.setattr(wikipedia, "urlopen", no_internet)
    source = Wikipedia()
    with pytest.raises(LookupFailed, match="internet"):
        source.find("a mug")
    monkeypatch.setattr(
        wikipedia, "urlopen",
        lambda *_, **__: io.StringIO(json.dumps({"query": {"pages": [page("Mug")]}})),
    )
    assert source.find("a mug") is not None


# --- The answer --------------------------------------------------------------


def facts(find) -> SimpleNamespace:
    return SimpleNamespace(find=find)


def test_a_sure_name_is_looked_up():
    text, link = tell_more([Guess("a mug", 0.9), Guess("a cup", 0.1)], facts(lambda _: MUG))
    assert text == "It looks like a mug. Wikipedia says: A mug is a type of cup."
    assert link == MUG.link


def test_an_unsure_name_is_not_looked_up():
    def never(_):
        raise AssertionError("looked up")

    assert tell_more([Guess("a mug", 0.4)], facts(never)) == (UNSURE, "")
    assert tell_more([], facts(never)) == (UNSURE, "")
    assert SURE_ENOUGH == SURE_NAME


def test_no_internet_and_no_article_are_different_answers():
    def offline(_):
        raise LookupFailed(OFFLINE)

    guesses = [Guess("a rubik s cube", 0.9)]
    assert tell_more(guesses, facts(offline))[0] == f"It looks like a rubik's cube. {OFFLINE}"
    assert "nothing about a rubik's cube" in tell_more(guesses, facts(lambda _: None))[0]


# --- In the conversation -----------------------------------------------------


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Tell me more about it.", Intent.TELL_MORE),
        ("tell me more", Intent.TELL_MORE),
        ("Look it up online", Intent.TELL_MORE),
        ("Tell me about this object", Intent.DESCRIBE),
        ("Describe the object", Intent.DESCRIBE),
        ("Search for similar examples", Intent.SIMILAR),
        ("Look up similar examples online", Intent.SIMILAR),  # similar examples stay offline
        ("Look for a triangle", Intent.FIND),
    ],
)
def test_which_question_goes_online(question: str, intent: Intent):
    assert parse(question).intent is intent


def talk(describer: object, source: object) -> Conversation:
    seen = ShapeResult("p", "circle", "circle", 0.9, (), "I see a circle.")
    app = SimpleNamespace(recognize=lambda image, picture: seen)
    return Conversation(app, Speaker(None), describer, source)


PICTURE = np.zeros((12, 16, 3), np.uint8)
DESCRIBER = SimpleNamespace(
    describe=lambda image, result: Description("A long description."),
    guess_names=lambda image, result: [Guess("a mug", 0.9)],
)


def test_only_tell_me_more_uses_the_internet():
    asked: list[object] = []

    def find(name):
        asked.append(name)
        return MUG

    conversation = talk(DESCRIBER, facts(find))
    for question in ("What shape do you see?", "Describe the object", "similar examples", "help"):
        assert conversation.ask(question, PICTURE).link == ""
    assert asked == []
    answer = conversation.ask("Tell me more about it", PICTURE)
    assert answer.text.endswith(MUG.summary)
    assert answer.link == MUG.link
    assert asked == ["a mug"]  # a name, not a picture


def test_what_is_said_when_it_cannot_look_up():
    question = "Tell me more"
    assert talk(DESCRIBER, None).ask(question, PICTURE).text == SWITCHED_OFF
    assert talk(None, facts(lambda _: MUG)).ask(question, PICTURE).text == NO_NAMES
