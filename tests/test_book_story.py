"""Checks for finding out what a book is about, without the internet."""

from types import SimpleNamespace

import pytest

from shape_ai.lookup import book_story
from shape_ai.lookup.book_story import find_story, is_same_book, plain
from shape_ai.lookup.open_library import Book
from shape_ai.lookup.wikipedia import LookupFailed

BOOK = Book("Long Road to Harvest", ("John Smithson",), 2018, "/works/OL5W")
TEXT = "A farmer loses his land and walks across the country to win it back from his brother."


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Pretend sources. None means that the source does not answer."""
    fake = SimpleNamespace(apple=[], library="", archive=[], asked=[])

    def get_json(address: str, question: dict, *_: object) -> dict:
        fake.asked.append(address)
        found = fake.apple if address == book_story.APPLE else fake.archive
        if found is None:
            raise LookupFailed("busy")
        return {"results": found, "response": {"docs": found}}

    monkeypatch.setattr(book_story, "get_json", get_json)
    monkeypatch.setattr(book_story, "about", lambda book: fake.library)
    monkeypatch.setattr(book_story, "PAUSE", 0)
    return fake


def sold(title: str, author: str, text: str) -> dict:
    return {"trackName": title, "artistName": author, "description": text, "trackViewUrl": "a"}


def test_the_story_must_be_about_exactly_this_book(web: SimpleNamespace):
    web.apple = [
        sold("Harvest", "John Smithson", "Another book. " * 9),
        sold("Long Road to Harvest", "Ann Other", "Another writer. " * 9),
        sold("Long Road to Harvest (Farm Book 1)", "John Smithson", f"<b>{TEXT}</b>"),
    ]
    assert find_story(BOOK) == book_story.Story(TEXT, "Apple Books", "a")


def test_the_next_source_helps_when_one_is_busy(web: SimpleNamespace):
    web.apple, web.library = None, TEXT
    assert find_story(BOOK).source == "Open Library"
    assert web.asked == [book_story.APPLE] * 2  # Apple got a second chance


def test_library_notes_are_not_a_story(web: SimpleNamespace):
    notes = ["341 pages ; 24 cm, with a map of the country and many photographs of farms",
             "Includes bibliographical references (pages 330-335) and a very long index"]
    web.archive = [{
        "identifier": "road", "title": "Long road to harvest",
        "creator": ["Smithson, John, 1950-"], "description": notes,
    }]
    assert find_story(BOOK) is None
    notes.append(TEXT)
    story = find_story(BOOK)
    assert story.text == TEXT and story.link.endswith("/details/road")


@pytest.mark.parametrize(("title", "authors", "same"), [
    ("LONG ROAD TO HARVEST: A NOVEL", "Smithson, John", True),
    ("The Long Road to Harvest", "John Smithson", True),
    ("Long Road", "John Smithson", False),
    ("Long Road to Harvest", "Ann Other", False),
])
def test_the_same_book(title: str, authors: str, same: bool):
    assert is_same_book(BOOK, title, authors) is same


def test_two_parts_of_a_series_are_not_the_same():
    book = Book("Farm Wars: The Cow", ("John Smithson",), None, "")
    assert not is_same_book(book, "Farm Wars: The Pig", "John Smithson")


def test_a_book_by_a_club():
    book = Book("National Acme Society Field Guide to Farms", ("National Acme Society",), None, "")
    assert is_same_book(book, "The Acme Society field guide to farms", "Miller, Ann")
    assert not is_same_book(book, "The Acme Society field guide to birds", "Miller, Ann")


def test_marks_of_websites_are_removed():
    assert plain("<p>Bread &amp; <b>butter</b></p>\n<br/>now") == "Bread & butter now"
