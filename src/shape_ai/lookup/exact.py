"""Find out exactly which thing it is, from the words that are printed on it.

    words on the object --> search --> several articles or books --> does one really fit?

A search always finds something. So the important part is the check afterwards: the name of
the article must be printed on the object. If nothing passes, the robot says that it does not
know, because facts about the wrong book would sound just as convincing.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from difflib import get_close_matches
import re

from shape_ai.reading.clutter import without_other_books
from shape_ai.reading.object_text import CLEAR, main_lines
from shape_ai.reading.text_reader import Line

from .book_story import find_story, main_title, search_apple_books, without_brackets
from .company import COMPANY, SMALL_WORDS, company_is_printed, company_lines, find_company
from .open_library import Book, search_books
from .spelling import corrected, fuzzy, one_mistake
from .unsure_book import find_unsure_book, is_large
from .website import describe_website
from .wikipedia import LookupFailed, ask_wikipedia, first_sentences, search_wikipedia
from .words import simple

SENTENCES = 3  # about one exact thing we say a little more
LONGEST = 500  # characters
WEBSITE_LONGEST = 350
SUBJECTS = 3
MOST_NAMES = 12  # lines that may be the name of a company
MOST_AUTHORS = 3  # that we name if several books have the same title

BOOKS = {"a book", "a comic book", "a magazine", "a notebook", "a brochure", "a flyer"}
# Things that can be "a work": something with a title of its own.
WITH_TITLE = BOOKS | {
    "a video game case", "a video game disc", "a movie case", "a compact disc", "a vinyl record",
    "a deck of cards", "a playing card", "a board game", "a newspaper",
}
FOR_DRINKS = {"a coaster", "a glass of beer"}  # these often advertise a brewery
# These often carry names, addresses or messages. Their words never go online.
PRIVATE = {
    "an envelope", "a greeting card", "a business card", "a passport", "a piece of paper",
    "a photo", "a badge", "a wallet", "a cell phone", "a laptop", "a tablet", "a calendar",
}
WITH_COMPANY = {"a business card", "a badge"}  # here a line like "Acme Coffee" may be looked up
HARD_TO_READ = "The words are hard to read, but I think I know it."
MAYBE = 0.03  # less than this rules out a book
SURE_BOOK = 0.4  # books and movie cases together. CLIP often mixes up those two
SURE = 0.5  # with a higher probability, it is this kind of thing
LIKELY = 0.1  # a kind of thing with a lower probability does not count

WORK = re.compile(
    r"\b(book|novel|novella|memoir|comics?|manga|magazine|newspaper|play|poem|poetry|anthology|"
    r"story|stories|series|guide|dictionary|video game|card game|board game|game|film|movie|"
    r"album|soundtrack|documentary)\b"
)
# What an article must be about if the thing is a book: the book, or somebody who writes.
OF_BOOKS = re.compile(
    r"\b(book|novel|novella|memoir|comics?|manga|magazine|play|poem|poetry|anthology|story|stories|"
    r"textbook|encyclopedia|dictionary|guide|trilogy|publisher|writer|author|novelist|poet|"
    r"journalist|essayist|playwright|cartoonist)\b"
)
MAKER = re.compile(
    r"\b(brand|company|companies|corporation|manufacturer|maker|brewer|product|products|"
    r"retailer|brewery|"
    r"beer|drink|beverage|food|snack|candy|sauce|toy|game|store|stores|supermarket|publisher|"
    r"device|devices|media player|media players|e-reader|e-readers|console|software|"
    r"streaming|service|medication|shampoo|detergent|cosmetics|association|organization|"
    r"organisation|nonprofit|non-profit|foundation|think tank|institute|"
    r"society|university|agency)\b"
)
# Stricter than MAKER, for when the name is all that fits: "coffee" is a drink, but no company.
ORGANIZATION = re.compile(
    r"\b(company|corporation|brand|retailer|manufacturer|brewery|chain|association|organization|"
    r"organisation|nonprofit|non-profit|foundation|think tank|society|agency)\b"
)
# On many boxes, so useless in a search.
PACKAGING = set("blu ray dvd digital hd the and new for with edition".split())
KINDS = set("book novel game games video film movie series album edition".split())
# Praise and advertising on covers. Not a part of the title, so useless in a search for a book.
PRAISE = set(
    "new york times bestselling bestseller author international national number one winner award "
    "novel thriller now major motion picture from".split()
)
TITLE_FITS = 0.8  # share of the letters of the title that must be on the object
PART_FITS = 0.5  # with the author on the cover too, this much of the title is enough
LINES_FIT = 0.6  # share of the large print that the article must explain
BOOK_LINES_FIT = 0.5  # with the whole title and the author on the cover, this is enough
BRAND_FITS = 0.85  # share of a line that must be the name of the brand
LONGEST_INITIALS = 6
MOST_TITLES = 20  # Wikipedia gives so many introductions at once
MISSING_SPACE = re.compile(r"(?<=[a-z]{2})(?=[A-Z][a-z]{2})")  # but not in "McDonald"
ENOUGH_WORDS = 5  # such a long title is on one book only, so the author may be missing
WRITER = re.compile(r"\b(writer|author|novelist|poet|journalist|essayist|playwright|cartoonist)\b")
SHORTEST_INITIALS = 4  # letters. Three letters, such as "ABC", stand for too many things
STREET = re.compile(r"^\d+\s.*\b(st|ave|rd|blvd|dr|ln|street|avenue|road)\W*$", re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    sentence: str  # 'This is the book "Pride and Prejudice" by Jane Austen.'
    summary: str
    source: str  # who says so
    link: str
    brand: str = ""  # only if it is a brand, which makes many things
    website: str = ""  # what the company says about itself


def share_found(words: str, text: str) -> float:
    """The share of these words, counted in letters, that is in the text.

    The reader sometimes misses a space ("IRONDRACULA"), so a long word may also be a part of
    a longer one. A short word must stand alone: "it" is a part of almost everything.
    """
    text = simple(text)
    alone, together = set(text.split()), text.replace(" ", "")
    wanted = simple(words).split()
    if len(wanted) > 1 and "".join(wanted) in alone:  # "ACME360" for "Acme 360"
        return 1.0
    total = sum(map(len, wanted))
    found = sum(
        len(w) for w in wanted
        if w in alone or (len(w) > 3 and w in together)
        # One wrong letter in a long word is a reading mistake: "rrewing" for "brewing".
        or (len(w) > 5 and get_close_matches(w, alone, cutoff=0.85))
    )
    return found / total if total else 0.0


def is_printed(name: str, text: str) -> bool:
    """Is this name in the text? One wrong letter is allowed: "Wight" for "Wright"."""
    return share_found(name, text) == 1 or (
        len(name) > 4 and any(one_mistake(simple(name), word) for word in simple(text).split())
    )


def explained(lines: Sequence[Line], text: str) -> float:
    """The share of the large print that is in the text. Larger letters count more."""
    weights = [line.height * len(simple(line.text)) for line in lines]
    found = [
        # Two directions, for a missing space on the object: the text's words in the line.
        max(share_found(line.text, text), share_of_line(line.text, text)) for line in lines
    ]
    return sum(w * f for w, f in zip(weights, found)) / max(sum(weights), 1e-6)


def share_of_line(line: str, text: str) -> float:
    """Like share_found, for a line without spaces: how much of it do the text's words fill?"""
    left = simple(line).replace(" ", "")
    total = len(left)
    for word in sorted(set(simple(text).split()), key=len, reverse=True):
        if len(word) > 3:
            left = left.replace(word, " ")
    return 1 - len(left.replace(" ", "")) / total if total else 0.0


def looks_private(text: str) -> bool:
    """An email or web address, a street, or a long number, such as a phone number."""
    return (
        "@" in text or "www." in text.lower() or bool(STREET.match(text.strip()))
        or sum(map(str.isdigit, text)) > 6
    )


def searches(lines: Sequence[Line]) -> list[str]:
    """What to ask Open Library: the large print, then the two largest lines, then the largest."""
    by_size = sorted(lines, key=lambda line: line.height, reverse=True)
    everything = simple(" ".join(line.text for line in lines))
    texts = [without_praise(everything), everything] + [
        simple(" ".join(line.text for line in lines if line in by_size[:count]))
        for count in (2, 1)
    ]
    return [text for text in dict.fromkeys(texts) if text]


def without_praise(words: str) -> str:
    """"smith new yo author road home" becomes "smith road home". Very short words go too:
    they are often pieces, such as "yo" of "York"."""
    return " ".join(w for w in words.split() if w not in PRAISE and (len(w) > 2 or w.isdigit()))


def lines_to_send(lines: Sequence[Line]) -> list[Line]:
    return [line for line in main_lines(lines) if not looks_private(line.text)]


def lines_with_names(lines: Sequence[Line]) -> list[Line]:
    """More than the six largest lines: on a bottle, the brand is often printed rather small."""
    return [line for line in main_lines(lines, MOST_NAMES) if not looks_private(line.text)]


def find_exact(lines: Sequence[Line], kinds: dict[str, float]) -> Item | None:
    """Which one is it? None if we can't tell. LookupFailed when offline.

    lines: everything that was read on the object. kinds: what CLIP thinks it is, such as
    {"a book": 0.9}. Only the largest lines are sent, and nothing for private things.
    """
    likely = {name for name, probability in kinds.items() if probability >= LIKELY}
    if is_book(kinds):
        lines = without_other_books(lines) or lines
    large = lines_to_send(lines)
    if is_book(kinds) and not large:  # nothing was read clearly
        return tell_unsure_book(lines)
    if is_private(kinds):  # at most the name of a company, never the name of a person
        likeliest = max(kinds, key=kinds.get)
        large = company_lines(large) if likeliest in WITH_COMPANY else []
        lines = large
    if not large:
        return None
    as_read = lines
    if likely & BOOKS:
        lines, large = split_words(lines), split_words(large)
    everything = " ".join(line.text for line in lines)
    if likely & BOOKS:
        book = find_book(large, everything)
        if isinstance(book, Book):
            return tell_book(book, everything)
        unsure = tell_unsure_book(as_read) if is_book(kinds) else None
        if unsure:
            return unsure
        if book:
            return tell_same_title(book)
    if not kinds:  # nobody knows what it is, and the authors of books are easy to check
        book = tell_unsure_book(lines, only_with_author=True)
        if book:
            return book
    titled = may_be_work(kinds)
    item, problem = None, None
    try:
        item = find_article(large, everything, titled, is_book(kinds))
    except LookupFailed as error:
        problem = error  # the lists of companies may still know it
    if item is None and not titled:
        company = find_company(large, bool(likely & FOR_DRINKS))  # too small for Wikipedia?
        if company:
            return Item(
                f"The name on it is {company.name}.", company.about, company.source, company.link,
                brand=company.name, website=read_website(company.link),
            )
    if item is None and not problem:
        try:
            # A book can have the name of a company as its title.
            if not titled or max(kinds.values()) < SURE and not is_book(kinds):
                item = find_organization(large if is_private(kinds) else lines_with_names(lines))
            item = item or find_article(
                large, everything, titled, is_book(kinds), check_spelling=True
            )
        except LookupFailed:
            pass  # these are extra tries. The first search did work, and found nothing
    if problem:
        raise problem
    if item is None and kinds and may_be_book(kinds):
        return tell_unsure_book(lines, only_with_author=True)
    return item


def read_website(link: str) -> str:
    if not link or "openstreetmap.org" in link:
        return ""
    return first_sentences(describe_website(link), SENTENCES, WEBSITE_LONGEST)


def split_words(lines: Sequence[Line]) -> list[Line]:
    """"toSouthTown" becomes "to South Town": the reader sometimes misses a space.

    Names such as "PlayStation" stay whole. They start with a capital and have two parts.
    """
    def split(word: str) -> str:
        parts = MISSING_SPACE.split(word)
        return " ".join(parts) if word[0].islower() or len(parts) > 2 else word

    return [replace(line, text=" ".join(map(split, line.text.split()))) for line in lines]


def is_book(kinds: dict[str, float]) -> bool:
    """More likely a book than a game, a film or anything else?"""
    books = sum(share for name, share in kinds.items() if name in BOOKS | {"a movie case"})
    likeliest_book = max(kinds.get(name, 0) for name in BOOKS)
    return not is_private(kinds) and books >= SURE_BOOK and likeliest_book >= LIKELY


def may_be_book(kinds: dict[str, float]) -> bool:
    """CLIP doubts it, or has no idea what it is, but does not rule out a book?"""
    if is_private(kinds) or is_book(kinds):
        return False
    return not kinds or sum(kinds.get(name, 0) for name in BOOKS) >= MAYBE


def tell_unsure_book(lines: Sequence[Line], only_with_author: bool = False) -> Item | None:
    """The words were hard to read, but do they fit a book?"""
    readable = [line for line in lines if not looks_private(line.text)]
    try:
        book = find_unsure_book(readable, only_with_author)
    except LookupFailed:
        return None  # Wikipedia may still know it
    if book is None:
        return None
    item = tell_book(book, " ".join(line.text for line in readable))
    if is_large(main_title(book.title), [line for line in readable if line.certainty >= CLEAR]):
        return item  # the title was easy to read, only the search was not
    return replace(item, sentence=f"{HARD_TO_READ} {item.sentence}")


def is_private(kinds: dict[str, float]) -> bool:
    return bool(kinds) and max(kinds, key=kinds.get) in PRIVATE


def may_be_work(kinds: dict[str, float]) -> bool:
    """Is it more likely a thing with a title, such as a book or a film, than anything else?"""
    with_title = sum(share for name, share in kinds.items() if name in WITH_TITLE)
    return with_title > max((s for name, s in kinds.items() if name not in WITH_TITLE), default=0)


def find_book(large: Sequence[Line], everything: str) -> Book | list[Book] | None:
    """The book of which the title and an author are on the cover.

    A list if only the title fits: then we don't know which of these books it is.
    """
    questions = searches(large)
    same_title: list[Book] = []  # but the author is not on the cover, or could not be read
    # Apple is asked last, but is better when a word is missing or wrong.
    asks = [(search_books, words) for words in questions] + [(search_apple_books, questions[0])]
    for search, words in asks:
        try:
            books = search(words)
        except LookupFailed:
            continue  # another source may still know it
        same = [book for book in books if title_fits(book, large, everything)]
        fitting = [
            book for book in books if book_fits(book, large, everything)
            or book in same and len(simple(book.title).split()) >= ENOUGH_WORDS
        ]
        if fitting:
            return max(fitting, key=lambda book: how_well(book, large, everything))
        same_title += same
    return same_title or None


def title_share(title: str, everything: str) -> float:
    """How much of the title is on the cover? "The" at the start is often tiny, so it may miss."""
    return share_found(re.sub(r"^(the|a|an) (?=.)", "", simple(title)), everything)


def title_fits(book: Book, large: Sequence[Line], everything: str) -> bool:
    """Is the whole title on the cover, and hardly anything else in large print?"""
    return (
        len(simple(book.title).split()) > 1 and bool(book.authors)
        and title_share(book.title, everything) == 1
        and explained_by_book(book, large) >= BRAND_FITS
    )


def tell_same_title(books: Sequence[Book]) -> Item:
    """Several books can have this title, so we name them, and don't choose one."""
    authors = list(dict.fromkeys(book.authors[0] for book in books))[:MOST_AUTHORS]
    title = without_brackets(books[0].title)
    if len(authors) == 1:
        which = f"One book with this title is by {authors[0]}, but I am not sure it is this one."
    else:
        which = (
            f"There are several books with this title, by {', '.join(authors[:-1])} and "
            f"{authors[-1]}, so I don't know which one it is."
        )
    return Item(
        f'The title is "{title}", but I could not read the author. {which} '
        "Hold it closer and ask again.", "", "Open Library", books[0].link,
    )


def how_well(book: Book, large: Sequence[Line], everything: str) -> tuple[float, float, int]:
    """"Harvest" also fits the cover of "Road to Harvest", but does not explain "Road".

    So the book that explains the most of the cover wins. If two are equal, it is the one of which
    more of the title was read, and then the longest title.
    """
    title = main_title(book.title)
    explains = round(explained_by_book(book, large), 1)
    return explains, round(title_share(title, everything), 1), len(simple(title))


def explained_by_book(book: Book, large: Sequence[Line]) -> float:
    """The share of the large print, without the praise, that is the title or the author."""
    text = f"{book.title} {' '.join(book.authors)}"
    title = set(simple(book.title).split())
    kept = []
    for line in large:
        words = [
            word for word in simple(line.text).split()
            if word in title or without_praise(word)
        ]
        if words:
            kept.append(replace(line, text=" ".join(words)))
    return explained(kept, text)


def book_fits(book: Book, large: Sequence[Line], everything: str) -> bool:
    surnames = [surname(author) for author in book.authors if simple(author)]
    if not any(is_printed(surname, everything) for surname in surnames):
        return False
    title = simple(main_title(book.title))
    share = title_share(book.title, everything)
    if share < TITLE_FITS:
        # A part of the title is enough if it has two real words that are not the author's name.
        printed = [
            word for word in set(title.split())
            if len(word) > 3 and word not in surnames and share_found(word, everything) == 1
        ]
        if share_found(title, everything) < PART_FITS or len(printed) < 2:
            return False
    # A cover also has a subtitle, which the catalogs often leave out.
    return explained_by_book(book, large) >= (LINES_FIT if share < 1 else BOOK_LINES_FIT)


def surname(author: str) -> str:
    return (simple(author).split() or [""])[-1]


def tell_book(book: Book, everything: str) -> Item:
    """Which book it is, when it came out, and what it is about."""
    # Catalogs also name people who are not on the cover, such as the author of the preface.
    printed = [name for name in book.authors if is_printed(surname(name), everything)]
    authors = " and ".join((printed or book.authors)[:2])
    sentence = f'This is the book "{without_brackets(book.title)}" by {authors}.'
    if book.year:
        sentence += f" It was first published in {book.year}."
    story = find_story(book)
    if story:
        return Item(sentence, shorten(story.text), story.source, story.link)
    found = book_on_wikipedia(book)
    if found:
        return Item(sentence, shorten(found["extract"]), "Wikipedia", found.get("fullurl", ""))
    sentence += " I found no description of what it is about."
    if book.subjects:
        subjects = ", ".join(subject.lower() for subject in book.subjects[:SUBJECTS])
        sentence += f" Open Library lists it under: {subjects}."
    return Item(sentence, "", "Open Library", book.link)


def book_on_wikipedia(book: Book) -> dict | None:
    """The article about the book. The same story can be a film too, so the article must say
    that it is about a book."""
    try:
        pages = search_wikipedia(f"{main_title(book.title)} {book.authors[0]} book")
    except LookupFailed:
        return None
    surname = simple(book.authors[0]).split()[-1]
    for page in pages:
        start = f"{page.get('description', '')} {page.get('extract', '')[:300]}"
        if (
            simple(title_of(page)) == simple(main_title(book.title))
            and share_found(surname, start) == 1
            and WORK.search(kind_of(page))
            and not re.search(r"\b(film|series|album)\b", kind_of(page))
        ):
            return page
    return None


def find_article(
    large: Sequence[Line], everything: str, titled: bool, book: bool = False,
    check_spelling: bool = False,
) -> Item | None:
    """The article about this work, or about the brand whose name is on it.

    titled: is it a thing with a title of its own? A coaster is not.
    book: is it a book? Then an article about a film or a game with that name is wrong.
    check_spelling: may one letter of a word be wrong? Only for when nothing was found.
    """
    # With OR, an article may miss some of the words, and one misread word does no harm.
    # Articles with more of the words come first.
    words = dict.fromkeys(simple(" ".join(line.text for line in large)).split())
    words = [w for w in words if len(w) > 2 and w not in PACKAGING]
    asked = [fuzzy(w) for w in words] if check_spelling else words
    if check_spelling and asked == words:
        return None  # only short words, where every other word looks alike
    pages = search_wikipedia(" OR ".join(asked)) if asked else []
    if book:
        pages = [page for page in pages if OF_BOOKS.search(kind_of(page))]

    def fits(page: dict) -> bool:
        if not check_spelling:
            return article_fits(page, large, everything, titled)
        right = corrected(large, title_of(page))
        if right == list(large):
            return False
        text = " ".join([everything, *(line.text for line in right)])
        return article_fits(page, right, text, titled)

    fitting = [page for page in pages if fits(page)]
    if not fitting:
        return None
    # "Starquest" and "Starquest Legends" are both on the box. The longest title says the most.
    item = tell_article(max(fitting, key=lambda page: len(simple(title_of(page)))), titled)
    if check_spelling:
        item = replace(item, sentence=f"I think I misread a letter. {item.sentence}")
    return item


def title_of(page: dict) -> str:
    """"Starquest (video game)" becomes "Starquest"."""
    return re.sub(r"\s*\([^)]*\)$", "", page["title"])


def kind_of(page: dict) -> str:
    """The words that say what the article is about: its description, or its first sentence."""
    return (page.get("description") or page.get("extract", "").split(". ")[0]).lower()


def is_work(page: dict) -> bool:
    kind = kind_of(page)
    return bool(WORK.search(kind)) and "console" not in kind  # "video game console"


def article_fits(
    page: dict, large: Sequence[Line], everything: str, titled: bool
) -> bool:
    if not page.get("extract") or "disambiguation" in page.get("pageprops", {}):
        return False
    is_maker = bool(MAKER.search(kind_of(page)))
    if is_maker and company_is_printed(title_of(page), everything) and named_company(page):
        return True
    if share_found(title_of(page), everything) < TITLE_FITS:
        return False
    short = f"{page['title']} {page.get('description', '')}"
    start = f"{short} {page['extract'][:400]}"
    if titled and is_writer(page, everything):
        return True
    if titled and is_work(page):
        return explained(large, short) >= LINES_FIT and (
            len(set(simple(title_of(page)).split())) > 1
            or shares_another_word(page, start, everything)
        )
    if is_maker:
        return any(explained([line], title_of(page)) >= BRAND_FITS for line in large)
    return False


def find_organization(large: Sequence[Line]) -> Item | None:
    """The company or club of which the name is a line of its own, such as "Acme" or "YMCA".

    We ask for articles with exactly these titles. A search would mix the words of all lines.
    """
    names = [line.text.strip() for line in large if len(line.text.strip()) >= SHORTEST_INITIALS]
    # Titles are written like "Acme Foods". Only short names, such as "YMCA", are all capitals.
    names = [
        each for name in names for each in (
            name if len(name) <= LONGEST_INITIALS or not name.isupper() else "",
            " ".join(map(str.capitalize, name.split())) if name.isupper() else "",
        ) if each
    ][:MOST_TITLES]
    printed = {simple(name) for name in names}
    for page in ask_wikipedia(names).get("pages", []) if names else []:
        if not page.get("extract") or not ORGANIZATION.search(kind_of(page)):
            continue
        if simple(title_of(page)) in printed or has_initials(page, large):
            return tell_article(page, titled=False)
    return None


def has_initials(page: dict, large: Sequence[Line]) -> bool:
    """Is the short name of this organization a line of its own? "YMCA" is one of those:
    Young Men's Christian Association."""
    words = [w for w in simple(title_of(page)).split() if w not in SMALL_WORDS]
    initials = "".join(word[0] for word in words).upper()
    return len(initials) >= SHORTEST_INITIALS and initials in page["extract"] and any(
        line.text.strip() == initials for line in large
    )


def is_writer(page: dict, everything: str) -> bool:
    """Is it the article about a person who writes, with the whole name on the cover?"""
    name = title_of(page)
    return (
        bool(WRITER.search(kind_of(page))) and len(simple(name).split()) > 1
        and share_found(name, everything) == 1
    )


def named_company(page: dict) -> bool:
    """Does the title itself say that it is a company, like "Acme Brewing Company"?"""
    return bool(set(simple(title_of(page)).split()) & COMPANY)


def shares_another_word(page: dict, start: str, everything: str) -> bool:
    """Many films and games are called "Mirror". So for a title of one word, something else on
    the object must be in the article too, such as the author or the maker."""
    others = set(simple(everything).split()) & set(simple(start).split())
    return any(len(word) > 3 for word in others - set(simple(title_of(page)).split()) - KINDS)


def tell_article(page: dict, titled: bool) -> Item:
    name = title_of(page)
    summary, link = shorten(page["extract"]), page.get("fullurl", "")
    if titled and is_work(page):
        return Item(f'This is "{name}".', summary, "Wikipedia", link)
    if titled and WRITER.search(kind_of(page)):
        return Item(
            f"On the cover is the name {name}, but I could not find out which book it is. "
            "Hold it closer and ask again.", summary, "Wikipedia", link,
        )
    # A brand is on many different things. product.py finds out which one this is.
    return Item(f"The name on it is {name}.", summary, "Wikipedia", link, brand=name)


def shorten(text: str) -> str:
    return first_sentences(text, SENTENCES, LONGEST)
