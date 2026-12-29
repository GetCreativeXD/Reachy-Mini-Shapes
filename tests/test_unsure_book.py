"""Finding a book when some words were read wrong, and never answering with its film."""

from types import SimpleNamespace

import cv2
import numpy as np

from shape_ai.describe.names import Guess
from shape_ai.logo.finder import Logo
from shape_ai.lookup.answers import UNREADABLE, tell_exactly
from shape_ai.lookup.book_story import without_film
from shape_ai.lookup.exact import find_exact, is_book
from shape_ai.lookup.open_library import Book, writers
from shape_ai.lookup.unsure_book import find_unsure_book, questions_for, split_joined
from shape_ai.reading.clutter import without_other_books
from shape_ai.reading.object_text import add_connected
from shape_ai.reading.text_reader import Line, color_contrasts

from test_reading import line, page, web  # noqa: F401  (web is a pretend internet)

RIVER = Book("The Silver River of Harvest", ("Jo Reed",), 2011, "/works/OL1W")
MISREAD = [
    Line("Silwer Riwer", 0.8, 0, 1, 90, others=("Silver Rlwer",)),
    Line("of Harwest", 0.78, 0, 2, 90),
]
BOOK = {"a book": 0.9}


def test_one_wrong_letter_in_every_word_is_no_problem(web: SimpleNamespace):
    web.unsure = [Book("The Silver Spoon", ("Ann Other",), 2001, "/works/OL2W"), RIVER]
    text = find_exact(MISREAD, BOOK).sentence
    assert text.startswith("The words are hard to read, but I think I know it. This is the book")
    assert '"The Silver River of Harvest" by Jo Reed' in text
    assert find_exact(MISREAD, {"a coaster": 0.9}) is None  # only books have such long names


def test_two_words_prove_nothing_without_the_author(web: SimpleNamespace):
    web.unsure = [Book("Silver River", ("Jo Reed",), 2011, "/works/OL3W")]
    title = line("SILVER RIVER", 90)
    assert find_unsure_book([title]) is None
    assert find_unsure_book([title, line("JO REED", 60)]) is not None
    # With the author, more letters may be wrong.
    web.unsure = [Book("Silver River", ("Benjamin Reed",), 2011, "/works/OL3W")]
    assert find_unsure_book([title, line("BENJAMIN", 60)]) is not None  # the last name is hidden
    web.unsure = [Book("Lighthouse", ("Jo Reed",), 2011, "/works/OL3W")]
    assert find_unsure_book([line("LIGHTHUOSC", 90), line("JO REED", 60)]) is not None
    assert find_unsure_book([line("LIGHTHUOSC", 90), line("ANN OTHER", 60)]) is None


def test_the_author_alone_does_not_prove_a_short_title(web: SimpleNamespace):
    web.unsure = [Book("Harvest", ("Jo Reed",), 2011, "/works/OL5W")]
    author = line("JO REED", 90)
    assert find_unsure_book([author, line("THE WINTER BEFORE", 80), line("HARVEST", 60)]) is None
    assert find_unsure_book([author, line("HARVEST", 80)]) is not None


def test_a_complete_title_and_the_author_are_enough(web: SimpleNamespace):
    web.unsure = [RIVER]
    lines = [line("SILVER RIVER OF HARVEST", 60), line("Jo Reed", 40)]
    noise = [line("International Student Version", 70), line("Translated from the French", 60)]
    assert find_unsure_book(lines + noise) is not None


def test_the_edition_in_another_language_counts(web: SimpleNamespace):
    web.unsure = [Book("The Cloud", ("Jo Reed",), 2011, "/works/OL4W", edition="Die Wolke")]
    assert find_unsure_book([line("DIE WOLKE", 90), line("Jo Reed", 60)]).title == "Die Wolke"


def test_only_unknown_words_are_searched_with_a_mistake():
    assert split_joined("silvercloud") == ["silver", "cloud"]
    assert split_joined("harvest") == split_joined("harwest") == []
    unsure = Line("Harwest", 0.9, 0, 2, 90)
    questions = questions_for([line("The Silver", 90), unsure, line("Bestseller", 60)])
    assert questions == ["(silver AND harwest~1)"]
    assert questions_for([unsure]) == ["harwest~1"]
    assert questions_for([line("Harwest", 90)]) == ["harwest"]  # read with certainty


def test_the_quick_search_comes_first():
    lines = [line("SILVER ROAD", 90), Line("Harwest", 0.9, 0, 2, 80, others=("Harw",))]
    quick, slow = questions_for(lines)
    assert quick == "silver road"
    assert slow == "(silver AND road) OR (silver AND harwest~1) OR (road AND harwest~1)"


def test_a_film_or_a_logo_never_wins_for_a_book(web: SimpleNamespace):
    cover = [line("SILVER", 90), line("HARVEST", 90)]
    web.pages = [page("Silver Harvest", "2001 film")]
    assert find_exact(cover, BOOK) is None
    assert find_exact(cover, {"a movie case": 0.9}) is not None
    web.pages = [page("Silver Harvest", "2001 novel by Jo Reed")]
    assert find_exact(cover, BOOK) is not None

    web.pages = []
    facts = SimpleNamespace(find=lambda name: None)
    text, _ = tell_exactly([Guess("a book", 0.9)], [], facts, Logo("Acme", 0.99))
    assert "Acme" not in text
    text, _ = tell_exactly([Guess("a book", 0.9)], MISREAD, facts)
    assert text == UNREADABLE


def test_clip_often_mixes_up_books_and_movie_cases():
    assert is_book({"a book": 0.3, "a movie case": 0.5})
    assert not is_book({"a movie case": 0.9}) and not is_book({"a cup": 0.7, "a book": 0.2})


def test_a_publisher_is_not_an_author():
    assert writers(["Jo Reed", "Acme Ediciones"]) == ("Jo Reed",)
    assert writers(["Acme Press"]) == ("Acme Press",)


def test_the_story_starts_after_the_film():
    story = "Jo finds a silver river. Nobody else can see it."
    film = "Now a major motion picture starring Ann Other! From the author of Harvest. "
    assert without_film(film + story) == f"From the author of Harvest. {story}"
    assert without_film(story) == story
    assert without_film("The screenplay of the hit film.") == ""


def test_pink_letters_on_equally_dark_green_become_visible():
    picture = np.full((40, 40, 3), (90, 140, 90), np.uint8)
    picture[10:30, 10:30] = (140, 100, 190)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    assert abs(int(gray[20, 20]) - int(gray[2, 2])) < 15
    assert any(abs(int(look[20, 20, 0]) - int(look[2, 2, 0])) > 200
               for look in color_contrasts(picture))
    assert color_contrasts(np.full((40, 40, 3), 90, np.uint8)) == []


def test_a_title_goes_on_below_the_outline():
    box = (100, 100, 300, 200)
    inside = Line("SILVER", 1, 200, 150, 40)
    below, author = Line("RIVER", 1, 200, 230, 40), Line("JO REED", 1, 200, 280, 30)
    shirt = Line("ACME CLUB", 1, 200, 460, 40)
    beside = Line("EXIT", 1, 500, 150, 40)
    found = add_connected([inside], [inside, below, author, shirt, beside], box)
    assert [each.text for each in found] == ["SILVER", "RIVER", "JO REED"]


def test_something_that_may_be_a_book_needs_the_author(web: SimpleNamespace):
    web.unsure = [RIVER]
    title = [line("THE SILVER RIVER", 90), line("OF HARVEST", 90)]
    unknown = {"a picture frame": 0.8, "a book": 0.05}
    assert find_exact(title, unknown) is None
    assert find_exact([*title, line("JO REED", 60)], unknown) is not None
    assert find_exact([*title, line("JO REED", 60)], {"a cup": 0.9}) is None


def test_the_title_of_another_book_does_not_count():
    lines = [
        Line("JO REED", 1, 0, 100, 90), Line("SILVER RIVER", 1, 0, 300, 60),
        Line("By the author of", 1, 0, 500, 20), Line("HARVEST ROAD", 1, 0, 530, 24),
        Line("A novel", 1, 0, 700, 20),
    ]
    assert [each.text for each in without_other_books(lines)] == [
        "JO REED", "SILVER RIVER", "A novel"
    ]


def test_small_words_without_spaces_are_split_too():
    assert split_joined("theroadto") == ["the", "road", "to"]
    assert split_joined("ofthe") == []


def test_a_title_with_a_rare_word_needs_no_author(web: SimpleNamespace):
    web.unsure = [Book("The Road to Zimmerlund (Classics)", ("Jo Reed",), 2011, "/works/OL7W")]
    cover = [line("Silver", 50), line("Theroadto", 90), line("ZIMMERLUND", 90)]
    text = find_exact(cover, BOOK).sentence
    assert text.startswith('This is the book "The Road to Zimmerlund" by Jo Reed')
    web.unsure = [Book("The Road", ("Jo Reed",), 2011, "/works/OL8W"), RIVER]
    assert find_unsure_book(cover) is None


def test_a_series_without_an_author_on_the_cover(web: SimpleNamespace):
    web.unsure = [Book("Cooking", ("Jo Reed",), 2001, "/works/OL9W")]
    cover = [line("AcmeKitchenClub", 70), line("Cooking", 90), line("Soups and Bread", 60)]
    assert find_unsure_book(cover).title == "Cooking"  # the only book with all these words
    web.unsure = [*web.unsure, Book("Harvest", ("Ann Other",), 2001, "/works/OL2W")]
    assert find_unsure_book(cover) is None
    title = "AcmeKitchenClub Cooking"
    web.unsure = [Book("Cooking", ("Jo Reed",), 2001, "/works/OL9W", edition=title)]
    assert find_unsure_book(cover).title == title
    assert questions_for(cover)[0] == "acmekitchenclub cooking soups"


def test_a_book_about_the_author_is_refused(web: SimpleNamespace):
    web.unsure = [Book("Jo Zimmerlund", ("Ann Other",), 1999, "/works/OL2W")]
    cover = [line("The River", 90), line("by Jo", 60), line("Zimmerlund", 60)]
    assert find_unsure_book(cover) is None
    web.unsure = [Book("Jo Zimmerlund", ("Ann Zimmerlund",), 1999, "/works/OL2W")]
    assert find_unsure_book(cover) is None
