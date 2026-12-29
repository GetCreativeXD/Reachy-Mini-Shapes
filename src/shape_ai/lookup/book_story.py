"""Find out what a book is about: a few sentences, such as those on the back cover.

Open Library often knows only the title, the author and the year. So we ask three sources, one
after the other, and stop at the first that has a description of exactly this book:

1. Apple Books has the text of the publisher for most books that are sold today.
2. Open Library has a description for some books.
3. The Internet Archive has descriptions by libraries, also for older books.

All are free and need no account. Only the title and the author are sent.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
import html
import re
import time

from .open_library import Book, about, search_books
from .wikipedia import LookupFailed, get_json
from .words import simple

APPLE = "https://itunes.apple.com/search"
ARCHIVE = "https://archive.org/advancedsearch.php"
ARCHIVE_PAGE = "https://archive.org/details/"
RESULTS = 6
TIMEOUT = 6  # seconds
ARTICLES = {"the", "a", "an"}
PAUSE = 1.5  # seconds before we ask Apple once more. It allows about 20 questions a minute
OFFLINE = "I could not reach the sources for books."
BUSY = "The sources for books did not want to answer right now."

FIRST_FEW = 4  # sentences in which we look for the film
SHORTEST = 60  # characters. Shorter texts are notes, such as "296 pages"
# Notes of a library about the paper book, not about what is in it.
LIBRARY_NOTE = re.compile(
    r"bibliographical|\bindex\b.*pages?|^\W*\d+ (p\b|pages|v\b|volumes?)|title page|edition\W*$|"
    r"^originally published|^includes", re.IGNORECASE,
)


# "#1 New York Times #1 USA Today ...", but not in "#1 New York Times bestselling author Jane".
PRIZES = re.compile(
    r"^(?:#1 (?:new york times|wall street journal|los angeles times|usa today|"
    r"entertainment weekly|publishers weekly|national|international)(?: best ?seller\b)?"
    r"[^\w#]*(?!\W*best))+", re.IGNORECASE,
)
# Many publishers start with the film: "Now a major motion picture starring ...!"
FILM = re.compile(
    r"\b(motion picture|feature film|screenplay|film adaptation|in theaters|netflix|box office|"
    r"starring|(?:hit|major|new|now a) (?:movie|film|tv series|television series)|soundtrack)\b",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"(?<=[.!?])[\"”’)]*\s+")
READING_LEVEL = re.compile(r"\s*Suggested Reading Level:.*$")


@dataclass(frozen=True)
class Story:
    text: str
    source: str
    link: str


def find_story(book: Book) -> Story | None:
    """What the book is about, or None if no source knows."""
    film = None  # better than nothing
    sources: tuple[Callable[[Book], Story | None], ...] = (
        apple_story, open_library_story, archive_story,
    )
    for ask in sources:
        try:
            story = ask(book)
        except LookupFailed:
            continue
        if not story:
            continue
        text = without_film(story.text)
        if len(text) >= SHORTEST:
            return replace(story, text=text)
        film = film or story
    return film


def without_brackets(title: str) -> str:
    """"Acme: A Guide (Acme Series)" is "Acme: A Guide"."""
    return re.sub(r"\s*\([^)]*\)", "", title) or title


def main_title(title: str) -> str:
    """Also without the part after a colon: "Acme"."""
    return re.split(r"\s*:", without_brackets(title))[0] or title


def is_same_book(book: Book, title: str, authors: str) -> bool:
    """The same title, and the last name of an author of the book?"""
    # "Acme" and "Acme: A Guide" are the same, but "Acme: A Guide" and "Acme: The End" are not.
    both_have_more = ":" in book.title and ":" in title
    shorten = without_brackets if both_have_more else main_title
    ours, theirs = (set(simple(shorten(each)).split()) - ARTICLES for each in (book.title, title))
    author_words = set(simple(" ".join(book.authors)).split())
    if is_by_a_group(book):
        # "Acme Society Guide to Birds" by the Acme Society: libraries name a person instead,
        # and leave out parts of the name in the title.
        return len(ours - author_words) > 1 and ours ^ theirs <= author_words
    surnames = {simple(author).split()[-1] for author in book.authors if simple(author)}
    return ours == theirs and bool(surnames & set(simple(authors).split()))


def is_by_a_group(book: Book) -> bool:
    """Is the author a club or a company, whose name is a part of the title?"""
    author = simple(book.authors[0]) if book.authors else ""
    return " " in author and author in simple(book.title)


def plain(text: str) -> str:
    """Without the marks for bold print and new lines that websites use."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def only_story(text: str) -> str:
    """Without the prizes at the start and the notes of a library at the end."""
    return READING_LEVEL.sub("", PRIZES.sub("", plain(text)))


def without_film(text: str) -> str:
    """Without the sentences about the film at the start. "" if there is nothing else."""
    sentences = SENTENCE_END.split(text)
    # The story starts after the last of the first few sentences that is about the film.
    about_film = [i for i, sentence in enumerate(sentences[:FIRST_FEW]) if FILM.search(sentence)]
    return PRIZES.sub("", " ".join(sentences[about_film[-1] + 1:])) if about_film else text


def search_apple(words: str) -> list[dict]:
    question = {"term": words, "media": "ebook", "country": "US", "limit": RESULTS}
    try:
        reply = get_json(APPLE, question, OFFLINE, BUSY, TIMEOUT)
    except LookupFailed:
        time.sleep(PAUSE)
        reply = get_json(APPLE, question, OFFLINE, BUSY, TIMEOUT)
    return [each for each in reply.get("results", []) if each.get("trackName")]


def search_apple_books(words: str) -> list[Book]:
    """Apple also finds a book when some words are missing, which Open Library does not."""
    return [
        Book(plain(each["trackName"]), (each.get("artistName", ""),), None, "")
        for each in search_apple(words)
    ]


def apple_story(book: Book) -> Story | None:
    film = None
    for each in search_apple(f"{main_title(book.title)} {book.authors[0]}"):
        text = only_story(each.get("description") or "")
        if len(text) >= SHORTEST and is_same_book(
            book, each["trackName"], each.get("artistName", "")
        ):
            story = Story(text, "Apple Books", each.get("trackViewUrl", ""))
            if len(without_film(text)) >= SHORTEST:
                return story
            film = film or story  # another edition may tell the story
    return film


def open_library_story(book: Book) -> Story | None:
    text = only_story(about(book)) if book.key else ""
    return Story(text, "Open Library", book.link) if len(text) >= SHORTEST else None


def archive_story(book: Book) -> Story | None:
    title = simple(main_title(book.title))
    skip = simple(book.authors[0]).split() if is_by_a_group(book) else []
    # Libraries write some titles a little differently, so small words don't have to fit.
    words = " ".join(w for w in title.split() if len(w) > 3 and w not in skip) or title
    reply = get_json(ARCHIVE, {
        "q": f"title:({words}) AND mediatype:texts", "rows": 20, "output": "json",
        "fl[]": "identifier,title,creator,description",
    }, OFFLINE, BUSY, TIMEOUT)
    for each in reply.get("response", {}).get("docs", []):
        if not is_same_book(book, as_text(each.get("title")), as_text(each.get("creator"))):
            continue
        notes = each.get("description") or []
        for note in [notes] if isinstance(notes, str) else notes:
            text = plain(note)
            if len(text) >= SHORTEST and not LIBRARY_NOTE.search(text):
                return Story(text, "the Internet Archive", ARCHIVE_PAGE + each["identifier"])
    return None


def as_text(value: str | list | None) -> str:
    """The Archive gives one name as text, and several as a list."""
    return " ".join(value) if isinstance(value, list) else value or ""
