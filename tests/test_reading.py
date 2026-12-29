"""Checks for reading words and finding the exact thing. No downloads, and nothing goes online."""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from shape_ai.app.result import ShapeResult
from shape_ai.describe.describer import Description
from shape_ai.describe.names import Guess, read_names
from shape_ai.lookup import company, exact, product, unsure_book
from shape_ai.lookup.answers import PRIVATE_WORDS, tell_exactly
from shape_ai.lookup.book_story import Story
from shape_ai.lookup.exact import PRIVATE, WITH_TITLE, find_exact, is_printed, looks_private, share_found
from shape_ai.lookup.open_library import Book
from shape_ai.lookup.wikipedia import OFFLINE, Article, LookupFailed
from shape_ai.reading import object_text, round_text
from shape_ai.reading.model_files import read_characters
from shape_ai.reading.object_text import ObjectReader, easy_to_say, main_lines, words_sentence
from shape_ai.reading.round_text import Circle, add_round_text, find_circles, unroll
from shape_ai.reading.text_reader import Line, cut_straight, how_good, lying_down, more_contrast, same_place, spell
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
    fake = SimpleNamespace(pages=[], titles=[], books=[], unsure=[], apple=[], sent=[], story=None)

    def search(results: str):
        def answer(words: str, *_: float) -> list:
            fake.sent.append(words)
            return getattr(fake, results)
        return answer

    monkeypatch.setattr(exact, "search_wikipedia", search("pages"))
    monkeypatch.setattr(exact, "ask_wikipedia", lambda titles: {"pages": fake.titles})
    monkeypatch.setattr(exact, "describe_website", lambda link: "")
    monkeypatch.setattr(exact, "search_books", search("books"))
    monkeypatch.setattr(unsure_book, "search_books", search("unsure"))
    monkeypatch.setattr(exact, "search_apple_books", search("apple"))
    monkeypatch.setattr(exact, "find_story", lambda book: fake.story)
    monkeypatch.setattr(company, "ask", lambda *_: [])  # the lists of companies know nothing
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


def test_a_whole_word_beats_a_certain_piece_of_it():
    box = ((0, 0), (9, 9), 0)
    readings = [(0.99, "PLE", box), (0.97, "APPLE", box), (0.8, "APPLESAUCE", box)]
    assert max(readings, key=how_good)[1] == "APPLE"


def test_more_contrast_makes_faded_print_dark_on_wood():
    wood = np.full((40, 40, 3), (90, 120, 170), np.uint8)  # blue, green, red
    wood[10:30, 10:30] = (90, 95, 110)  # the ink
    clear = more_contrast(wood)
    assert clear[20, 20].max() < 10 and clear[2, 2].min() > 245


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
    thing = SimpleNamespace(mask=mask, box=(120, 120, 360, 360), is_drawing=False)
    monkeypatch.setattr(object_text, "locate", lambda *_: thing)
    seen = [Line("on it", 1, 250, 250, 20), Line("shirt", 1, 262, -60, 20)]
    monkeypatch.setattr(object_text, "add_round_text", lambda reader, image, lines: lines)
    reader = ObjectReader(SimpleNamespace(
        read=lambda image, thorough=True, **_: seen if thorough else []
    ), None)
    found = reader.read(np.zeros((960, 1280, 3), np.uint8), "square")
    assert [each.text for each in found] == ["on it"]
    seen[:] = [Line("tiny sticker", 1, 250, 250, 12)]  # the object is 480 pixels high here
    assert reader.read(np.zeros((960, 1280, 3), np.uint8), "square") == []


# --- Words around a circle ---------------------------------------------------


def ring_points(x: float, y: float, radius: float) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, 400)
    return np.column_stack([x + radius * np.cos(angles), y + radius * np.sin(angles)])


def test_the_circle_of_text_is_found_between_other_text():
    other = np.random.default_rng(1).uniform((0, 350), (400, 400), (300, 2))
    best = find_circles(np.vstack([ring_points(250, 150, 80), other]), 400)[0]
    assert (best.x, best.y, best.radius) == pytest.approx((250, 150, 80), abs=8)
    assert find_circles(other[:10], 400) == []


def test_unrolling_makes_a_ring_straight():
    picture = np.zeros((300, 300, 3), np.uint8)
    cv2.circle(picture, (150, 150), 80, (255, 255, 255), 3)
    strip = unroll(picture, Circle(150, 150, 80, 9))
    rows = strip[..., 0].argmax(axis=0)
    assert np.ptp(rows) <= 3  # the circle is now a flat line


def test_curved_words_replace_the_pieces_that_were_read_as_straight(
    monkeypatch: pytest.MonkeyPatch,
):
    pixels = ring_points(100, 100, 60)
    curved = [Line("ACME", 0.99, 40, 20, 10), Line("BREWING", 0.99, 200, 20, 10)]
    monkeypatch.setattr(round_text, "read_ring", lambda *_: curved)
    reader = SimpleNamespace(text_pixels=lambda image: pixels)
    curved = [replace(each, on_circle=True) for each in curved]
    flat = [Line("REWIN", 0.99, 100, 160, 30), Line("IPA", 0.99, 20, 190, 90)]
    lines = add_round_text(reader, np.zeros((200, 200, 3), np.uint8), flat)
    assert {each.text for each in lines} == {"ACME", "BREWING", "IPA"}
    # The name on the ring counts, though its letters are much smaller.
    assert "ACME" in [each.text for each in main_lines(lines)]
    del curved[1]  # one word alone is no proof of a circle
    assert add_round_text(reader, np.zeros((200, 200, 3), np.uint8), flat) == flat


# --- Which one is it? --------------------------------------------------------


def test_a_missing_space_is_no_problem():
    assert share_found("Acme 360", "ACME360 party") == 1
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
    assert item.sentence == (
        'This is the book "Pride and Prejudice" by Jane Austen. It was first published in 1813.'
    )
    assert item.source == "Wikipedia"  # nobody else knew what it is about
    assert "bestseller" not in " ".join(web.sent)  # only the large print is sent


def test_the_answer_says_what_the_book_is_about(web: SimpleNamespace):
    web.books = [BOOK]
    web.pages = [page("Pride and Prejudice", "1813 novel by Jane Austen")]
    web.story = Story("A girl grows up. She meets a man.", "Apple Books", "apple")
    text, link = tell_exactly([Guess("a book", 0.9)], COVER, SimpleNamespace())
    assert text.endswith("in 1813. Apple Books says: A girl grows up. She meets a man.")
    assert link == "apple"


def test_without_a_description_it_says_so(web: SimpleNamespace):
    web.books = [replace(BOOK, subjects=("Sisters", "England", "Love", "Money"))]
    item = find_exact(COVER, {"a book": 0.9})
    assert item.summary == "" and item.link == "https://openlibrary.org/works/OL1W"
    assert item.sentence.endswith(
        "I found no description of what it is about. "
        "Open Library lists it under: sisters, england, love."
    )


ROAD = [line("JOHN", 40, 1), line("SMITHSON", 80, 2), line("New Yo", 30, 3),
        line("Author", 30, 4), line("Road", 70, 5), line("Harvest", 90, 6)]


def test_a_book_is_found_when_words_of_the_title_are_missing(web: SimpleNamespace):
    whole = Book("Long Road to Harvest", ("John Smithson",), 2018, "/works/OL5W")
    # "Harvest" is completely on the cover, but then "Road" would have no meaning.
    web.books = [Book("Harvest", ("John Smithson",), 2021, "/works/OL6W"), whole]
    assert '"Long Road to Harvest"' in find_exact(ROAD, {"a book": 0.9}).sentence
    assert web.sent[0] == "john smithson road harvest"  # without the praise
    web.books = [replace(whole, authors=("Ann Other",))]
    assert find_exact(ROAD, {"a book": 0.9}) is None  # then a part of the title proves nothing
    web.books = [replace(whole, title="The Long and Winding Road of Uncle Benjamin")]
    assert find_exact(ROAD, {"a book": 0.9}) is None


def test_apple_helps_if_open_library_does_not(web: SimpleNamespace):
    web.apple = [Book("Long Road to Harvest", ("John Smithson",), None, "")]
    item = find_exact(ROAD, {"a book": 0.9})
    assert item.sentence.startswith('This is the book "Long Road to Harvest" by John Smithson. I')
    assert item.link == ""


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


# --- Which product? -----------------------------------------------------------

TISSUES = [line("GROCER JANE'S", 24), line("95 count tissues", 30), line("ultra soft lotion", 20)]
BRAND = page("Grocer Jane's", "American chain of grocery stores")


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    fake = SimpleNamespace(items=[], open_items=[], sent=[])

    def answer(address, question, *_):
        if "s" not in question:  # the open catalogs
            return {"products": fake.open_items}
        fake.sent.append(question["s"])
        return {"items": fake.items}

    monkeypatch.setattr(product, "get_json", answer)
    return fake


def test_the_package_says_what_type_it_is():
    assert product.find_type(TISSUES, {"a folder": 0.2}) == "tissues"
    assert product.find_type(TISSUES, {"a cardboard box": 0.9}) == "tissues"
    assert product.find_type([line("IPA")], {"a coaster": 0.6}) == "a coaster"
    assert product.PACKAGES | product.NOT_IN_SHOPS <= set(read_names())
    assert product.find_type([line("Acme")], {"a remote control": 0.9}) == "a remote control"
    assert product.find_type([line("Acme")], {"a folder": 0.2}) is None
    assert product.printed_type([line("Dish Soap")]) == "dish soap"
    assert product.printed_type([line("steam")]) is None  # there is "tea" in it


def test_a_product_must_have_the_brand_and_the_type(catalog: SimpleNamespace):
    catalog.items = [
        {"title": "Puffs facial tissues", "brand": "Puffs"},
        {"title": "Grocer Jane's coffee", "brand": "Grocer Jane's"},
        {"title": "Grocer Jane's Tissues, 3 boxes", "brand": ""},
        {"title": "Grocer Janes Ultra Soft Tissue", "description": "Very soft. Made of paper. Buy."},
    ]
    found = product.find_product("Grocer Jane's", "tissues", TISSUES)
    assert found == product.Product("Grocer Janes Ultra Soft Tissue", "Very soft. Made of paper.", True)
    assert catalog.sent == ["Grocer Jane's tissues"]  # nothing else that is on the box
    assert product.find_product("Acme", "tissues", TISSUES) is None


def test_the_open_catalogs_come_first(catalog: SimpleNamespace):
    catalog.open_items = [
        {"product_name": "Acme zakdoekjes", "brands": "Acme", "categories": "Tissues"},
        {"product_name": "Acme Soft Tissues", "brands": "Acme"},
    ]
    found = product.find_product("Acme", "tissues", [line("Acme")])
    assert found.name == "Acme Soft Tissues"
    assert catalog.sent == []  # UPCitemdb and its 20 searches a day were not needed


def test_a_brand_answer_is_about_the_product(web: SimpleNamespace, catalog: SimpleNamespace):
    web.pages = [page("Acme", "Brand of devices")]
    catalog.items = [{"title": "Acme Voice Remote", "brand": "Acme"}]
    text, _ = tell_exactly([Guess("a remote control", 0.9)], [line("Acme")], SimpleNamespace())
    assert text.startswith("This looks like a remote control from Acme. I can't see which model")
    assert "Acme Voice Remote" in text and "About the brand" in text


def test_a_busy_catalog_is_no_disaster(web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch):
    def busy(*_):
        raise LookupFailed(product.BUSY)

    monkeypatch.setattr(product, "get_json", busy)
    web.pages = [BRAND]
    text, _ = tell_exactly([Guess("a folder", 0.2)], TISSUES, SimpleNamespace())
    assert text.startswith("This looks like tissues from Grocer Jane's. About the brand")


# --- Companies that are too small for Wikipedia -------------------------------

BREWERY = {
    "name": "Acme Brewing Co", "brewery_type": "micro", "city": "Springfield",
    "state_province": "Oregon", "website_url": "http://acme.example",
}


def test_a_small_brewery_is_found_although_a_piece_of_its_name_is_missing(
    web: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    sent = []

    def ask(address, question):
        sent.append(question)
        return [{"name": "Acme Hill Brewing"}, BREWERY] if address == company.BREWERIES else []

    monkeypatch.setattr(company, "ask", ask)
    words = [line("ACME", y=1), line("ing Company", y=2)]
    text, link = tell_exactly([Guess("a coaster", 0.9)], words, SimpleNamespace())
    assert text == (
        "This looks like a coaster from Acme Brewing Co. About the company, Open Brewery DB says: "
        "It is a small brewery in Springfield, Oregon."
    )
    assert link == "http://acme.example" and sent[0]["query"] == "acme"


def test_the_map_knows_a_cafe(monkeypatch: pytest.MonkeyPatch):
    cafe = {
        "name": "Jane's Coffee", "category": "amenity", "type": "cafe", "osm_type": "node",
        "osm_id": 1, "address": {"town": "Springfield", "state": "Oregon"},
    }
    river = {**cafe, "category": "waterway"}
    monkeypatch.setattr(company, "ask", lambda *_: [river, cafe])
    found = company.find_company([line("JANE'S COFFEE")])
    assert found.about == "There is a cafe with this name in Springfield, Oregon."
    assert found.link.endswith("/node/1")


@pytest.mark.parametrize(("name", "printed", "fits"), [
    ("Acme Brewing Company", "Acme ing Company", True),
    ("Acme Brewing Company", "Acme", False),  # nothing says that it is a company
    ("Acme Hill Brewing", "Acme Brewing", False),  # half of the own name
    ("Brewing Company", "Brewing Company", False),  # no own name at all
])
def test_a_company_needs_its_own_name_and_a_word_for_company(name: str, printed: str, fits: bool):
    assert company.company_is_printed(name, printed) is fits


def test_a_brewery_is_found_while_wikipedia_is_busy(monkeypatch: pytest.MonkeyPatch):
    def busy(_):
        raise LookupFailed("busy")

    monkeypatch.setattr(exact, "search_wikipedia", busy)
    monkeypatch.setattr(company, "ask", lambda *_: [BREWERY])
    assert find_exact([line("ACME")], {"a coaster": 0.9}).brand == "Acme Brewing Co"
    with pytest.raises(LookupFailed):
        find_exact([line("ACME")], {"a mug": 0.9})


def test_on_a_coaster_the_own_name_is_enough(monkeypatch: pytest.MonkeyPatch):
    found = [{"name": "Acme Hill Brewing"}, BREWERY]
    monkeypatch.setattr(company, "ask", lambda *_: found)
    assert company.find_company([line("ACME")], for_drinks=True).name == "Acme Brewing Co"
    assert company.find_company([line("ACME PARTY")], for_drinks=True) is None
    found.append({**BREWERY, "city": "Shelbyville"})  # two breweries with the same name
    assert company.find_company([line("ACME")], for_drinks=True) is None


def test_without_a_word_for_company_nothing_is_sent(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(company, "ask", lambda *_: pytest.fail("this should not go online"))
    assert company.find_company([line("Moonlight Song")]) is None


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
