"""Reading mistakes, useless print, company names on private things, and books that look alike."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from shape_ai.describe.names import Guess
from shape_ai.lookup import company, exact, style
from shape_ai.lookup.answers import PRIVATE_WORDS, tell_exactly
from shape_ai.lookup.book_story import only_story
from shape_ai.lookup.exact import find_exact, looks_private, split_words
from shape_ai.lookup.open_library import Book
from shape_ai.lookup.product import choose_product
from shape_ai.lookup.spelling import corrected, fuzzy, look_alikes, one_mistake
from shape_ai.lookup.website import describe_website, read_description
from shape_ai.reading.clutter import without_clutter
from shape_ai.reading.object_text import easy_to_say, main_lines, whole_outline
from shape_ai.reading.text_reader import same_place

from test_reading import BREWERY, line, page, web  # noqa: F401  (web is a pretend internet)

CARD = [
    line("Acme Brewing", y=1), line("12 Main St", y=2), line("Jane Smith", y=3),
    line("555-123-4567", y=4), line("SCAN FOR MENU", 70, 5),
]


def texts(lines: list) -> list[str]:
    return [each.text for each in lines]


# Useless print

def test_formulas_and_codes_do_not_hide_the_name():
    lines = [
        line("E=mc2", 180), line("0101", 90), line("AB-12-3", 80), line("0402", 80),
        line("8.5", 80), line("ACME", 50), line("Scan me!", 90),
    ]
    assert texts(main_lines(lines)) == ["ACME"]


@pytest.mark.parametrize("name", ["PS3", "150", "WD-40", "Acme 360", "Open Road", "Scanner"])
def test_a_name_with_a_number_is_no_clutter(name: str):
    lines = [line(name), line("Another name")]
    assert without_clutter(lines) == lines


def test_if_there_is_only_clutter_it_stays():
    assert texts(without_clutter([line("E=mc2")])) == ["E=mc2"]


def test_abbreviations_are_spelled():
    assert easy_to_say("AAA and STARQUEST") == "AAA and Starquest"


# Spelling

@pytest.mark.parametrize(("one", "other", "expected"), [
    ("cioud", "cloud", True), ("clod", "cloud", True), ("clouds", "cloud", True),
    ("colud", "cloud", True), ("cloud", "cloud", False), ("baking", "barkin", False),
])
def test_one_mistake(one: str, other: str, expected: bool):
    assert one_mistake(one, other) is one_mistake(other, one) is expected


def test_only_long_words_may_be_wrong():
    assert [fuzzy(word) for word in ("acme", "cioud", "2024x")] == ["acme", "cioud~1", "2024x"]
    # "Acme" fits exactly, so "Cioud" may be corrected. Alone it is too short for that.
    assert texts(corrected([line("Acme Cioud")], "Acme Cloud")) == ["acme cloud"]
    assert texts(corrected([line("Cioud")], "Cloud")) == ["Cioud"]


def test_a_misread_name_is_found(web: SimpleNamespace):
    cloud = page("Acme Cloud Video", "Video streaming service")
    web.pages = [page("Acme", "Fictional company"), cloud]
    item = find_exact([line("ACME Cioud"), line("Video")], {"a hard drive": 0.5})
    assert item.brand == "Acme Cloud Video" and "misread a letter" in item.sentence
    assert web.sent == ["acme OR cioud OR video", "acme OR cioud~1 OR video~1"]


def test_an_unusual_name_is_not_corrected_to_an_ordinary_word(web: SimpleNamespace):
    web.pages = [page("Marble", "Toy company")]
    assert find_exact([line("MARBLO")], {"a mug": 0.9}) is None


def test_look_alikes_are_tried_for_a_brewery(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(company, "ask", lambda _, question: (
        [{**BREWERY, "name": "Hillside Brewing"}] if question.get("query") == "hillside" else []
    ))
    assert "hillside brewing" in look_alikes("hiliside brewing", {"brewing"})
    found = company.find_company([line("Hiliside Brcwing")])
    assert found.name == "Hillside Brewing"


# Companies

def test_of_a_business_card_only_the_company_is_sent(
    web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    sent = []

    def ask(_, question: dict) -> list:
        sent.append(question)
        return [BREWERY]

    monkeypatch.setattr(company, "ask", ask)
    monkeypatch.setattr(exact, "describe_website", lambda link: "We brew beer for our friends.")
    text, _ = tell_exactly([Guess("a business card", 0.4)], CARD, SimpleNamespace())
    assert "Acme Brewing Co" in text and "Its website says: We brew beer" in text
    everything_sent = f"{web.sent} {sent}".lower()
    assert not any(word in everything_sent for word in ("jane", "smith", "555", "main"))


def test_a_letter_stays_private(web: SimpleNamespace):
    text, _ = tell_exactly([Guess("an envelope", 0.9)], CARD, SimpleNamespace(find=lambda _: None))
    assert text.startswith(PRIVATE_WORDS) and not web.sent


def test_a_street_is_private():
    assert looks_private("12 Main St") and looks_private("5 Long Road")
    assert not looks_private("Road to Harvest") and not looks_private("360 Degrees")


def test_the_short_name_of_an_organization(web: SimpleNamespace):
    web.titles = [page(
        "Institute of Acme Makers and Engineers", "Professional association",
        "The Institute of Acme Makers and Engineers (IAME) helps people who make things.",
    )]
    item = find_exact([line("IAME"), line("PLCC", 40)], {"a coaster": 0.5})
    assert item.brand == "Institute of Acme Makers and Engineers"
    assert find_exact([line("IAMX")], {"a coaster": 0.5}) is None
    web.titles = [page("Coffee", "Brewed drink"), page("Beanstop", "American retailer")]
    lines = [line("COFFEE"), line("Beanstop"), line("Oolstuff")]
    assert find_exact(lines, {"a flyer": 0.2}).brand == "Beanstop"
    assert find_exact(lines, {"a book": 0.9}) is None  # it could be the title


def test_the_description_of_a_website():
    text = "Acme makes everything that you need for a good day."
    head = f'<head><meta name="Description" content="{text}"><meta name="author" content="J">'
    assert read_description(head) == text
    assert read_description('<meta name="description" content="Home">') == ""
    assert describe_website("file:///etc/hosts") == ""


# Books

def test_an_author_must_really_be_on_the_cover(web: SimpleNamespace):
    """"Baking" is almost "Barkin", but not one letter away from it."""
    cover = [line("Basic Acme Cooking"), line("Baking Everything Easier", 10)]
    web.books = [
        Book("Basic Acme Cooking", ("Ronald Barkin",), 1982, "/works/OL1W"),
        Book("Basic Acme Cooking", ("Ann Other",), 1990, "/works/OL2W"),
    ]
    item = find_exact(cover, {"a book": 0.9})
    assert "several books with this title, by Ronald Barkin and Ann Other" in item.sentence
    web.books = [
        *web.books, Book("Basic Acme Cooking for All", ("Jo Reed",), 2015, "/works/OL3W"),
    ]
    item = find_exact([*cover, line("Jo Reed", 10)], {"a book": 0.9})
    assert '"Basic Acme Cooking for All" by Jo Reed' in item.sentence


def test_a_long_title_is_enough_without_the_author(web: SimpleNamespace):
    title = "The Acme Club Big Guide to Northern Mushrooms"
    web.books = [Book(title, ("Ann Other",), 1979, "/works/OL1W")]
    cover = [line("The Acme Club"), line("Big Guide toNorthern"), line("Mushrooms")]
    assert find_exact(cover, {"a book": 0.9}).sentence.startswith(f'This is the book "{title}"')


def test_a_subtitle_may_be_missing_in_the_catalog(web: SimpleNamespace):
    web.books = [Book("The Gardener's Way", ("Nora Smithson", "A. Preface"), 1992, "/works/OL1W")]
    cover = [
        line("GARDENER'S", 98), line("WAY", 99), line("A Peaceful", 43), line("Path to", 43),
        line("Better Vegetables", 44), line("NORA SMITHSON", 63),
    ]
    sentence = find_exact(cover, {"a book": 0.9}).sentence
    assert sentence.startswith('This is the book "The Gardener\'s Way" by Nora Smithson. It')


def test_only_the_author_could_be_read(web: SimpleNamespace):
    web.pages = [page("Clara Smithson", "American writer")]
    item = find_exact([line("CLARA"), line("SMITHSOM")], {"a book": 0.5})
    assert "the name Clara Smithson, but I could not find out which book" in item.sentence


def test_missing_spaces():
    lines = [line("Guide toSouthTown"), line("McDonald"), line("PlayStation")]
    assert texts(split_words(lines)) == ["Guide to South Town", "McDonald", "PlayStation"]


def test_a_story_starts_with_the_story():
    assert only_story("#1 New York Times #1 USA Today Jane is tired.") == "Jane is tired."
    praise = "#1 New York Times bestselling author Jane Smithson is back."
    assert only_story(praise) == praise
    assert only_story("National parks are big. Suggested Reading Level: UP") == (
        "National parks are big."
    )


# Reading

def test_small_print_next_to_huge_letters_is_another_line():
    huge, small = ((200, 100), (400, 210), 0), ((200, 20), (300, 28), 0)
    assert not same_place(huge, small)
    assert same_place(huge, ((120, 100), (150, 110), 0))  # a piece of the same word


def test_a_missing_corner_of_a_book_is_added():
    book = np.array([[0, 0], [60, 0], [100, 40], [100, 140], [0, 140]], np.int32).reshape(-1, 1, 2)
    assert cv2.contourArea(whole_outline(book)) == pytest.approx(14000, rel=0.02)
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = (100 * np.column_stack([np.cos(angles), np.sin(angles)])).astype(np.int32)
    assert cv2.contourArea(whole_outline(circle.reshape(-1, 1, 2))) < 32000  # still round


# Labels with many lines

LABEL = [
    line("ACME FOODS", 33, 1), line("IRISH", 41, 2), line("SINGLE POT STILL", 60, 3),
    line("WHISKY", 40, 4), line("SMOOTH", 38, 5), line("Years", 43, 6), line("18", 65, 7),
    line("Aged", 37, 8), line("DISTILLED WITH CARE", 37, 9),
]


def test_a_brand_in_smaller_print_is_found(web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
    asked = []

    def ask(titles: list[str]) -> dict:
        asked.extend(titles)
        return {"pages": [page("Acme Foods", "American grocery store chain")]}

    monkeypatch.setattr(exact, "ask_wikipedia", ask)
    assert find_exact(LABEL, {"a bottle": 0.9}).brand == "Acme Foods"
    assert "Acme Foods" in asked and "ACME FOODS" not in asked and len(asked) <= 20


def test_the_style_on_the_label(web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
    irish = page("Irish single pot stills", "Whiskies of Ireland", "They are whiskies. Nice.")
    monkeypatch.setattr(style, "search_wikipedia", lambda words: [
        page("Whisky", "Drink"), page("Acme whisky", "Brand of whisky"),
        page("Scottish single pot stills", "Whisky from Scotland"), irish,
        page("Single pot still whisky", "Whisky from one place"),
    ])
    text, _ = tell_exactly([Guess("a bottle", 0.9)], LABEL, SimpleNamespace())
    assert "This looks like whisky, but I could not find the brand." in text
    assert "About Irish single pot stills, Wikipedia says: They are whiskies." in text


def test_another_age_is_another_product():
    items = [{"title": "Acme 12 Years Aged Irish Pot Still Whisky"}]
    assert choose_product(items, "Acme", "whisky", LABEL) is None
    items.append({"title": "Acme 18 Year Irish Pot Still Whisky"})
    assert "18 Year" in choose_product(items, "Acme", "whisky", LABEL).name
