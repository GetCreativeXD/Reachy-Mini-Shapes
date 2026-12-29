"""Find a book although some of its words were read wrong, such as "Harwest" for "Harvest".

Fancy letters are hard to read. But a title and an author together are many words, and it is
enough if most of them are nearly right:

    all readings of the cover --> any two of these words, one letter may be wrong --> Open Library
        --> which of the books found has nearly all the words of its title on the cover?
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import cache

from shape_ai.describe.pieces import WordCutter
from shape_ai.reading.text_reader import CERTAIN, Line

from .book_story import main_title
from .open_library import Book, search_books
from .spelling import SHORTEST, one_mistake
from .words import simple

MOST_WORDS = 6  # that we send
QUICK_WORDS = 3  # in the first, quick search
MOST_RARE = 2  # quick searches with a rare word
NEIGHBORS = 2  # each word is paired with so many of the next ones
SMALL_WORDS = set("the a an and of in on to for by at from with or is".split())
# Not a part of a title, but on many covers.
PRAISE = set(
    "new york times bestselling bestseller author international national number one winner award "
    "novel thriller edition book books volume foreword edited translated sunday million copies "
    "published press penguin classics verlag".split()
)
TITLE_FITS = 0.8  # share of the letters of the title that must be on the cover
# Share of equal letters, such as in "Lighthuosc" and "Lighthouse". With 0.7, the next book of
# the same author would sometimes fit too.
SIMILAR = 0.8
RARE_WORD = 8  # letters of a word that is not in the list of common words
LONGEST_JOINED = 40  # letters
SURE_WORDS = 3  # so many title words prove it without an author
TITLE_SIZE = 0.5  # compared with the largest letters
PATIENCE = 15  # seconds. This search is slower than the usual one
LARGE = 0.35  # letters smaller than this, compared with the largest, are mostly praise
SHORTEST_PART = 4  # letters. Shorter pieces are seldom words of their own
COMMON = 300  # so many words at the start of CLIP's list are too common to search for


@dataclass(frozen=True)
class Cover:
    words: frozenset[str]  # every word in every reading
    joined: str  # the same without spaces, because the reader misses some

    def has(self, word: str) -> bool:
        """Is this word on the cover? In a long word, one letter may be wrong."""
        return (
            word in self.words
            or len(word) >= SHORTEST and (
                word in self.joined or any(one_mistake(word, other) for other in self.words)
            )
        )

    def has_nearly(self, word: str) -> bool:
        """The same, but more letters may be wrong. For a title when we know the author."""
        return self.has(word) or any(
            abs(len(word) - len(other)) < 3
            and SequenceMatcher(None, word, other).ratio() >= SIMILAR
            for other in self.words if len(word) >= SHORTEST and len(other) >= SHORTEST
        )

    def share(self, text: str, nearly: bool = False) -> float:
        """How much of the text is on the cover? Counted in letters, without the small words."""
        words = content(text)
        is_there = self.has_nearly if nearly else self.has
        found = sum(len(word) for word in words if is_there(word))
        return found / max(sum(map(len, words)), 1)


def content(text: str) -> list[str]:
    words = simple(text).split()
    return [word for word in words if word not in SMALL_WORDS] or words


def readings(line: Line) -> list[str]:
    return [line.text, *line.others]


def find_unsure_book(lines: Sequence[Line], only_with_author: bool = False) -> Book | None:
    """LookupFailed when offline. lines: everything on the cover, also what is not quite clear.

    only_with_author: it may be something else than a book, so the title alone proves nothing.
    """
    if not lines:
        return None
    largest = max(line.height for line in lines)
    large = [line for line in lines if line.height >= LARGE * largest]
    cover = Cover(
        frozenset(word for line in lines for word in words_of(line)),
        " ".join(simple(text).replace(" ", "") for line in lines for text in readings(line)),
    )
    for question in questions_for(large):
        books = search_books(question, PATIENCE)
        # The same book in another language has another title.
        books += [replace(book, title=book.edition) for book in books if book.edition]
        fitting = [book for book in books if fits(book, cover, large, only_with_author)]
        if fitting:  # of "Harvest" and "Road to Harvest", the one that explains more of the cover
            return max(fitting, key=lambda book: (
                round(explained(book, large), 1), round(cover.share(book.title), 1),
                len(book.title),
            ))
        only = books[0] if len({book.key for book in books}) == 1 else None
        if (
            only and only.authors and not only_with_author and has_rare_word(question)
            and is_large(only.title, large) and not is_writer(only.title, large)
        ):
            return only  # of millions of books, only this one has all these words
    return None


def questions_for(large: Sequence[Line]) -> list[str]:
    """First "silver road", then "(silver AND harwest~1) OR (silver AND road) OR ...".

    The first ones are quick, but a single wrong word would spoil them. So they have only words
    that we know, and at most one rare word, such as the name of a place. In the last, two of the
    words are enough, whichever, and ~1 allows for one mistake. That is hard work for Open
    Library, and after ten seconds it gives up. So we ask only for pairs of words that are close to
    each other, use ~1 only for unknown words that were hard to read, and leave out very common
    words.
    """
    known = common_words()
    words: dict[str, bool] = {}  # and may it be wrong?
    # First the best reading of every line, then the other readings, each time by size.
    by_size = sorted(large, key=lambda line: line.height, reverse=True)
    texts = [(line.text, line.certainty < CERTAIN) for line in by_size]
    for text, unsure in texts + [(other, True) for line in by_size for other in line.others]:
        for word in simple(text).split():
            for part in split_joined(word) or [word]:
                words.setdefault(part, unsure and part not in known and len(part) >= SHORTEST)
    useful = [
        word for word in words
        if len(word) > 2 and word.isalpha() and word not in SMALL_WORDS | PRAISE
        and known.get(word, COMMON) >= COMMON
        # "cra" and "adle" are pieces of "cradle", which another look read completely.
        and not any(word in other and word != other for other in words)
    ][:MOST_WORDS]
    well_read = dict.fromkeys(
        word for text, unsure in texts if not unsure for word in content(text)
        if word.isalpha() and word not in PRAISE
    )
    largest = [word for word in well_read if word in known][:QUICK_WORDS - 1]
    rare = [
        " ".join([word, *largest])
        for word in well_read if len(word) >= RARE_WORD and word not in known
    ][:MOST_RARE]
    quick = " ".join([word for word in useful if word in known][:QUICK_WORDS])
    marked = [f"{word}~1" if words[word] else word for word in useful]
    pairs = [
        f"({one} AND {other})" for place, one in enumerate(marked)
        for other in marked[place + 1:place + 1 + NEIGHBORS]
    ]
    slow = " OR ".join(pairs or marked)
    quick_ones = [each for each in (*rare, quick) if " " in each]
    return [each for each in dict.fromkeys([*quick_ones, slow]) if each]


@cache
def common_words() -> dict[str, int]:
    """CLIP's list of pieces also holds about 30,000 whole words, the most common ones first."""
    end = "</w>"
    return {
        piece.removesuffix(end): place for piece, place in WordCutter().number.items()
        if piece.endswith(end)
    }


@cache
def split_joined(word: str) -> list[str]:
    """"blackcloud" becomes "black", "cloud", and "theroadto" becomes "the", "road", "to".

    [] if it is one word, or if no words fit.
    """
    known = common_words()
    if word in known or not word.isalpha() or len(word) > LONGEST_JOINED:
        return []
    # The best way to write the first few letters of the word, for every number of letters. That
    # is the one with the most common words, so with the lowest sum of their places in the list.
    best: list[tuple[int, list[str]] | None] = [(0, [])]
    for end in range(1, len(word) + 1):
        options = []
        for start in range(end):
            piece, before = word[start:end], best[start]
            is_word = piece in known and len(piece) >= SHORTEST_PART
            if before and (is_word or piece in SMALL_WORDS and len(piece) > 1):
                rank, pieces = before
                options.append((rank + known.get(piece, 0), [*pieces, piece]))
        best.append(min(options, default=None))
    pieces = best[-1][1] if best[-1] else []
    return pieces if any(piece not in SMALL_WORDS for piece in pieces) else []


def words_of(line: Line) -> set[str]:
    """Every word in every reading, and also the parts of words that were read without a space."""
    words = {word for text in readings(line) for word in simple(text).split()}
    return words | {part for word in words for part in split_joined(word)}


def fits(
    book: Book, cover: Cover, large: Sequence[Line], only_with_author: bool = False
) -> bool:
    title = main_title(book.title)
    if not book.authors or is_writer(title, large):
        return False
    surnames = [simple(author).split()[-1] for author in book.authors if simple(author)]
    if any(len(name) > 2 and cover.has(name) for name in surnames):
        if len(content(title)) > 1 and is_large(title, large):
            return True
        # Without the author's name, which fits all books of this author.
        rest = [line for line in large if not is_name(line, book)] or large
        return (
            cover.share(title, nearly=True) >= TITLE_FITS
            and explained(book, large, True) >= 0.4 and explained(book, rest, True) >= 0.5
        )
    # The last name can't be read, but a first name fits and the title has no mistake at all.
    first_names = [name for author in book.authors for name in simple(author).split()[:-1]]
    has_first_name = any(len(name) > 3 and name in cover.words for name in first_names)
    if cover.share(title) == 1 and has_first_name:
        return explained(book, large) >= 0.6
    if only_with_author or cover.share(title) < TITLE_FITS:
        return False
    if has_rare_word(title) and is_large(title, large, LARGE):
        return True  # however much else is on the cover
    found = [word for word in set(content(title)) if len(word) > 3 and cover.has(word)]
    return len(found) >= SURE_WORDS and explained(book, large) >= 0.5


def is_writer(title: str, large: Sequence[Line]) -> bool:
    """Does the cover say "by Jo Reed"? Then the book "Jo Reed" is about the author of this one."""
    return f" by {simple(title)}" in " " + " ".join(simple(line.text) for line in large)


def has_rare_word(title: str) -> bool:
    """A title such as "The Road to Acmeville" belongs to one book, but many are "The Road"."""
    if " OR " in title:
        return False  # a question for books with only some of the words
    words = content(title)
    return len(words) > 1 and any(
        len(word) >= RARE_WORD and word not in common_words() for word in words
    )


def is_large(title: str, large: Sequence[Line], size: float = TITLE_SIZE) -> bool:
    """Is every word of the title there, without a mistake, and in the largest print?"""
    height = max((line.height for line in large), default=0)
    words = {
        word for line in large if line.height >= size * height
        for word in words_of(line)
    }
    return words.issuperset(content(title))


def is_name(line: Line, book: Book) -> bool:
    names = set(simple(" ".join(book.authors)).split())
    return any(names.issuperset(simple(text).split()) for text in readings(line))


def explained(book: Book, large: Sequence[Line], nearly: bool = False) -> float:
    """The share of the large print that is the title or an author. Larger letters count more."""
    text = simple(f"{book.title} {' '.join(book.authors)}")
    of_book = Cover(frozenset(text.split()), text.replace(" ", ""))
    total = found = 0.0
    for line in large:
        words = [word for word in content(line.text) if word not in PRAISE]
        best = max((of_book.share(reading, nearly) for reading in readings(line)), default=0)
        weight = line.height * sum(map(len, words))
        total, found = total + weight, found + weight * best
    return found / total if total else 0.0
