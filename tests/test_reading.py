"""Checks for reading words and finding the exact thing. No downloads, and nothing goes online."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from shape_ai.app.result import ShapeResult
from shape_ai.describe.describer import Description
from shape_ai.describe.names import Guess, read_names
from shape_ai.lookup import exact
from shape_ai.lookup.answers import PRIVATE_WORDS, tell_exactly
from shape_ai.lookup.exact import PRIVATE, WITH_TITLE, find_exact, is_printed, looks_private, share_found
from shape_ai.lookup.open_library import Book
from shape_ai.lookup.wikipedia import OFFLINE, Article, LookupFailed
from shape_ai.reading import object_text
from shape_ai.reading.model_files import read_characters
from shape_ai.reading.object_text import ObjectReader, easy_to_say, main_lines, words_sentence
from shape_ai.reading.text_reader import Line, cut_straight, lying_down, same_place, spell
from shape_ai.speech.conversation import Conversation
from shape_ai.speech.speaker import Speaker


def line(text: str, height: float = 50, y: float = 0, certainty: float = 0.99) -> Line:
    return Line(text, certainty, 0, y, height)


COVER = [
    line("a new york times bestseller", 12, 1), line("pride and prejudice", 36, 2),
    line("JANE", 61, 3), line("AUSTEN", 56, 4),
]
BOOK = Book("Pride and Prejudice", ("Jane Austen",), 1813, "/works/OL1W")


def page(title: str, description: str, extract: str = "", **more: object) -> dict:
    extract = extract or f"{title} is a thing. It is nice."
    return {"title": title, "description": description, "extract": extract, "fullurl": "x", **more}


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A pretend internet. Put pages or books in, and see what was sent."""
    fake = SimpleNamespace(pages=[], books=[], sent=[])

    def search(results: str):
        def answer(words: str) -> list:
            fake.sent.append(words)
            return getattr(fake, results)
        return answer

    monkeypatch.setattr(exact, "search_wikipedia", search("pages"))
    monkeypatch.setattr(exact, "search_books", search("books"))
    monkeypatch.setattr(exact, "about", lambda book: "A girl grows up.")
    return fake


# --- Reading -----------------------------------------------------------------


def test_repeated_slices_are_one_letter():
    letters = ["", "H", "E", "L", "O"]
    slices = np.eye(5)[[1, 1, 2, 0, 3, 0, 3, 4, 4]]
    assert spell(slices, letters) == ("HELLO", 1.0)
    assert spell(np.eye(5)[[0, 0]], letters) == ("", 0.0)


def test_the_list_of_characters_is_found_in_the_file(tmp_path):
    names = "\n".join("abc" * 60).encode()  # longer than 127, so the length needs two bytes
    size = bytes([len(names) & 0x7F | 0x80, len(names) >> 7])
    file = tmp_path / "reader.onnx"
    file.write_bytes(b"weights\n\x09character\x12" + size + names + b"the end")
    assert read_characters(file) == ["", *"abc" * 60, " "]


@pytest.mark.parametrize("angle", [0, 20, -30, 70])
def test_a_tilted_line_is_cut_out_straight(angle: float):
    picture = np.zeros((200, 200, 3), np.uint8)
    box = ((100, 100), (120, 30), angle)
    cv2.fillPoly(picture, [cv2.boxPoints(box).astype(int)], (255, 255, 255))
    assert abs(lying_down(box)[2]) <= 45
    assert cut_straight(picture, lying_down(box)).mean() > 235


def test_a_line_that_was_found_twice_counts_once():
    long, short = ((100, 50), (180, 40), 5), ((50, 48), (70, 30), 0)
    assert same_place(long, short) and same_place(short, long)
    assert not same_place(short, ((150, 48), (70, 30), 0))


def test_only_large_and_clear_lines_are_the_name():
    lines = [*COVER, line("blurry", 60, 5, certainty=0.8), line("7", 90, 6)]
    assert [found.text for found in main_lines(lines)] == [
        "pride and prejudice", "JANE", "AUSTEN"
    ]
    assert words_sentence(lines) == 'On it I read: "pride and prejudice Jane Austen".'
    assert words_sentence([]) is None
    assert easy_to_say("JANE AUSTEN, DVD") == "Jane Austen, DVD"


def test_words_behind_the_object_do_not_count(monkeypatch: pytest.MonkeyPatch):
    mask = np.zeros((480, 480), bool)
    mask[120:360, 120:360] = True
    thing = SimpleNamespace(mask=mask, box=(120, 120, 360, 360))
    monkeypatch.setattr(object_text, "locate", lambda *_: thing)
    seen = [Line("on it", 1, 250, 250, 20), Line("shirt", 1, 262, -60, 20)]
    reader = ObjectReader(SimpleNamespace(read=lambda image: seen), None)
    found = reader.read(np.zeros((960, 1280, 3), np.uint8), "square")
    assert [each.text for each in found] == ["on it"]


# --- Which one is it? --------------------------------------------------------


def test_a_missing_space_is_no_problem():
    assert share_found("Iron Dracula", "SHERLOCK HOLMES IRONDRACULA") == 1
    assert share_found("It", "WRITTEN") == 0  # a short word must stand alone
    assert share_found("Pokémon", "POKEMON") == 1
    assert is_printed("Wright", "Ann Wnight") and not is_printed("Austen", "Justin Case")


def test_the_exact_book(web: SimpleNamespace):
    web.books = [
        Book("Summary of Pride and Prejudice", ("Quick Reads",), 2020, "/works/OL2W"), BOOK
    ]
    web.pages = [
        page("Jane Austen", "English writer"),
        page("Pride and Prejudice", "1813 novel by Jane Austen"),
    ]
    item = find_exact(COVER, {"a book": 0.9})
    assert item.sentence == 'This is the book "Pride and Prejudice" by Jane Austen.'
    assert item.source == "Wikipedia"
    assert "bestseller" not in " ".join(web.sent)  # only the large print is sent


def test_a_book_without_an_article_comes_from_the_catalog(web: SimpleNamespace):
    web.books = [BOOK]
    item = find_exact(COVER, {"a book": 0.9})
    assert item.source == "Open Library"
    assert item.summary == "It was first published in 1813. A girl grows up."


def test_another_book_with_the_same_words_is_refused(web: SimpleNamespace):
    web.books = [Book("Pride and Prejudice", ("Somebody Else",), 2020, "/works/OL3W")]
    web.pages = [page("Dreaming", "2001 novel")]
    assert find_exact(COVER, {"a book": 0.9}) is None


def test_the_longest_title_on_the_box_wins(web: SimpleNamespace):
    web.pages = [
        page("Starquest", "Video game series"), page("Starquest Legends", "2013 video game"),
        page("Starquest Origins", "2011 video game"),
    ]
    box = [line("STARQUEST", 120, 1), line("Legends", 70, 2), line("Gamme", 50, 0)]
    assert find_exact(box, {"a video game case": 0.4}).sentence == 'This is "Starquest Legends".'


def test_half_of_a_title_is_not_enough(web: SimpleNamespace):
    web.pages = [page("Iron Dracula", "Comics hero", "An enemy of Sherlock Holmes.")]
    box = [line("SHERLOCK HOLMES", 40, 1), line("IRONDRACULA", 50, 2)]
    assert find_exact(box, {"a movie case": 0.5}) is None
    web.pages.append(page("Sherlock Holmes vs. Iron Dracula", "1999 film"))
    assert "Holmes vs. Iron" in find_exact(box, {"a movie case": 0.5}).sentence


def test_a_title_of_one_word_needs_more_proof(web: SimpleNamespace):
    web.pages = [
        page("Mirror Mirror", "2013 film"),
        page("Tetris", "1985 video game", "Tetris is a video game. Nintendo sold it."),
    ]
    assert find_exact([line("MIRROR")], {"a movie case": 0.5}) is None
    assert find_exact([line("TETRIS")], {"a video game case": 0.5}) is None
    box = [line("TETRIS"), line("Nintendo", 10)]
    assert find_exact(box, {"a video game case": 0.5}).sentence == 'This is "Tetris".'


def test_a_brand_and_things_with_the_same_name(web: SimpleNamespace):
    web.pages = [page("Starling", "Species of bird"), page("Starling (film)", "2001 film")]
    assert find_exact([line("Starling")], {"a coaster": 0.4, "a movie case": 0.2}) is None
    web.pages = [page("Acme", "Brand name for paper products")]
    item = find_exact([line("Acme")], {"a tissue box": 0.9})
    assert item.sentence == "The name on it is Acme."


def test_private_words_are_never_sent(web: SimpleNamespace):
    letter = [line("Dear Ben"), line("Main Street")]
    assert find_exact(letter, {"an envelope": 0.6, "a book": 0.2}) is None
    assert find_exact([line("me@home.org"), line("555 123 4567")], {"a mug": 0.9}) is None
    assert web.sent == []
    assert looks_private("+1 (555) 123-4567") and not looks_private("Catch-22")
    text, _ = tell_exactly([Guess("a passport", 0.4)], letter, SimpleNamespace())
    assert text.startswith(PRIVATE_WORDS)


def test_the_kinds_are_names_that_the_robot_knows():
    assert PRIVATE | WITH_TITLE <= set(read_names())
    assert not PRIVATE & WITH_TITLE


# --- The answer --------------------------------------------------------------


def test_what_is_said_when_nothing_fits_or_offline(
    web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    facts = SimpleNamespace(find=lambda name: Article("Book", "A book has pages.", "link"))
    text, link = tell_exactly([Guess("a book", 0.9)], COVER, facts)
    assert "could not find out which one" in text and text.endswith("A book has pages.")
    assert link == "link"

    def offline(_):
        raise LookupFailed(OFFLINE)

    monkeypatch.setattr(exact, "search_wikipedia", offline)
    assert tell_exactly([Guess("a mug", 0.9)], COVER, facts)[0].endswith(OFFLINE)


def test_the_words_come_first_in_the_conversation(web: SimpleNamespace):
    web.books = [BOOK]
    seen = ShapeResult("p", "rectangle", "rectangle", 0.9, (), "I see a rectangle.")
    describer = SimpleNamespace(
        describe=lambda image, result: Description("It looks like a book."),
        guess_names=lambda image, result: [Guess("a book", 0.9)],
    )
    talk = Conversation(
        SimpleNamespace(recognize=lambda image, picture: seen), Speaker(None), describer,
        SimpleNamespace(find=None), SimpleNamespace(read=lambda image, shape: COVER),
    )
    picture = np.zeros((9, 9, 3), np.uint8)
    answer = talk.ask("What is this?", picture)
    assert answer.text.startswith('On it I read: "pride and prejudice')
    assert answer.text.endswith("It looks like a book.")
    assert web.sent == []  # describing never goes online
    assert "Austen" in talk.ask("Tell me more about it", picture).text
    assert talk.ask("What shape do you see?", picture).text == "I see a rectangle."
