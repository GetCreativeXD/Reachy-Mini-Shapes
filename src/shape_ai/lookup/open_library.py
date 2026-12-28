"""Find a book in Open Library, a free catalog of millions of books, made by the Internet Archive.

Wikipedia has articles about famous books only. Open Library also knows the others, but often
has little more than the title, the author and the year.
"""

from dataclasses import dataclass

from .wikipedia import LookupFailed, get_json

SITE = "https://openlibrary.org"
RESULTS = 10
TIMEOUT = 10  # seconds. It usually needs 2 to 4, longer than Wikipedia
OFFLINE = "I could not reach Open Library. Is the internet on?"
BUSY = "Open Library did not want to answer right now. Try again in a minute."


@dataclass(frozen=True)
class Book:
    title: str
    authors: tuple[str, ...]
    year: int | None  # when it was first published
    key: str  # its address on the website, such as "/works/OL123W". "" if it is not from there
    subjects: tuple[str, ...] = ()  # such as "Missing persons"

    @property
    def link(self) -> str:
        return SITE + self.key if self.key else ""


def search_books(words: str) -> list[Book]:
    """The books that fit these words best, the best first."""
    reply = get_json(f"{SITE}/search.json", {
        "q": words, "limit": RESULTS, "fields": "key,title,author_name,first_publish_year,subject",
    }, OFFLINE, BUSY, TIMEOUT)
    return [
        Book(
            found["title"], tuple(found.get("author_name", [])),
            found.get("first_publish_year"), found["key"], tuple(found.get("subject", [])),
        )
        for found in reply.get("docs", []) if "title" in found and "key" in found
    ]


def about(book: Book) -> str:
    """What the catalog tells about the book, or "" if it has no description."""
    try:
        text = get_json(f"{SITE}{book.key}.json", {}, OFFLINE, BUSY, TIMEOUT).get("description", "")
    except LookupFailed:
        return ""  # we do know the title and the author, and that is worth saying
    # The catalog stores a description in two ways: as text, or as {"value": text}.
    return text.get("value", "") if isinstance(text, dict) else str(text)
