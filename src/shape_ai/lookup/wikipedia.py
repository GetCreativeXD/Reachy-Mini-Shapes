"""Find the article about a thing on Wikipedia, and keep only its first sentences.

A website for people sends pages. An API is the same information for programs: we ask with a
web address, and get back JSON, which Python turns into dictionaries and lists. Wikipedia's API
is free and needs no account or key.

Only the name of the object goes out, such as "Mug". As with every website you visit, Wikipedia
also sees the internet address of your home connection.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import certifi

API = "https://en.wikipedia.org/w/api.php"
# Says what kind of program is asking. Wikipedia likes to see an email address here too, and then
# allows more questions per second. We need very few, so we leave out who you are.
USER_AGENT = "object-facts-lookup/1.0 (small learning program)"
PAUSES = (0, 1.5)  # seconds before the first and the second try
TIMEOUT = 5  # seconds; the camera window stands still while we wait

TITLES_FILE = Path(__file__).with_name("article_titles.txt")
SENTENCES = 2  # enough to learn something, short enough to listen to
LONGEST = 350  # characters
# This is a part of a name and not the end of a sentence: "The H. J." or "Dr."
SHORT_FORM = re.compile(r"\b([A-Z]|Dr|Mr|Mrs|St|Ing|h\.c)\.$")
RESULTS = 15  # how many articles a search returns

OFFLINE = "I could not reach Wikipedia. Is the internet on?"
BUSY = "Wikipedia did not want to answer right now. Try again in a minute."


class LookupFailed(RuntimeError):
    """Wikipedia did not answer. That is something else than "there is no such article".

    The message is a sentence that the robot can say.
    """


@dataclass(frozen=True)
class Article:
    title: str
    summary: str
    link: str


def read_titles(file: Path = TITLES_FILE) -> dict[str, str]:
    lines = (line.strip() for line in file.read_text(encoding="utf-8").splitlines())
    pairs = (line.split(" = ") for line in lines if line and not line.startswith("#"))
    return {name: title for name, title in pairs}


def without_article(name: str) -> str:
    """"a mug" becomes "mug". ("A" and "an" are called articles too, in grammar.)"""
    return re.sub(r"^(a|an|the) ", "", name)


def possible_titles(name: str, known: dict[str, str]) -> list[str]:
    """Titles to try, the best first.

    There is no article "Flamingo cup", but there is one called "Cup". In English the last word
    usually says what a thing is, and the words before it say which kind.
    """
    if name in known:
        return [known[name]]
    thing = without_article(name)
    # "slice of pizza", "pair of scissors": here the part after "of" is the thing.
    titles = [thing, thing.split(" of ")[-1], thing.split()[-1]]
    # dict.fromkeys removes doubles and keeps the order. Titles start with a capital letter.
    return list(dict.fromkeys(title[0].upper() + title[1:] for title in titles))


def first_sentences(text: str, count: int = SENTENCES, longest: int = LONGEST) -> str:
    """The start of an article, made easy to listen to."""
    # Text in brackets is mostly pronunciation and old names. The loop also removes brackets
    # inside brackets, from the inside out.
    text = re.sub(r"\b501\(c\)\(\d+\) ", "", text)  # a tax law, in articles about organizations
    before = None
    while before != text:
        before, text = text, re.sub(r"\s*\([^()]*\)", "", text)
    text = re.sub(r"\s+([,.;])", r"\1", " ".join(text.split()))
    # A sentence ends with . ! or ? before a space and a capital letter.
    sentences = []
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        if sentences and SHORT_FORM.search(sentences[-1]):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    short = sentences[0]
    for sentence in sentences[1:count]:
        if len(short) + len(sentence) < longest:
            short += " " + sentence
    if len(short) > longest:  # one very long sentence: stop after a whole word
        short = short[:longest].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return short


class Wikipedia:
    def __init__(self) -> None:
        self.titles = read_titles()
        self._known: dict[str, Article | None] = {}  # so the same thing is asked only once

    def find(self, name: str) -> Article | None:
        """The article about "a mug", or None if there is none. LookupFailed when offline."""
        if name not in self._known:
            titles = possible_titles(name, self.titles)
            self._known[name] = choose(titles, ask_wikipedia(titles))
        return self._known[name]

    def article(self, title: str) -> Article | None:
        """The article with exactly this title. LookupFailed when offline."""
        if title not in self._known:
            self._known[title] = choose([title], ask_wikipedia([title]))
        return self._known[title]


def ask_wikipedia(titles: list[str]) -> dict:
    """Ask for the introductions of all these articles in one go."""
    return _query({
        "titles": "|".join(titles),
        "redirects": 1,  # "Cell phone" leads to the article "Mobile phone"
        "prop": "extracts|pageprops|info|description", "exlimit": 20,
    })


def search_wikipedia(words: str) -> list[dict]:
    """The articles that fit these words best, the best first."""
    reply = _query({
        "generator": "search", "gsrsearch": words, "gsrlimit": RESULTS, "exlimit": RESULTS,
        # The description is one short line, such as "1813 novel by Jane Austen".
        "prop": "extracts|pageprops|info|description",
    })
    return sorted(reply.get("pages", []), key=lambda page: page.get("index", RESULTS))


def _query(question: dict) -> dict:
    question = {
        "action": "query", "format": "json", "formatversion": 2, "inprop": "url",
        "exintro": 1, "explaintext": 1,  # only the introduction, without layout
        "ppprop": "disambiguation",  # marks pages that only list meanings of a word
        **question,
    }
    for pause in PAUSES:  # the search is sometimes too busy for a moment
        time.sleep(pause)
        try:
            reply = get_json(API, question, OFFLINE, BUSY)
        except LookupFailed as problem:
            if str(problem) != OFFLINE or pause == PAUSES[-1]:
                raise
            continue  # one slow answer does not mean that the internet is off
        if "error" not in reply:
            return reply.get("query", {})  # a search without results has no "query"
    raise LookupFailed(BUSY)


def get_json(
    address: str, question: dict, offline: str, busy: str, timeout: float = TIMEOUT,
    expected: type = dict,
) -> dict | list:
    """Ask a website for programs one question. offline and busy: what to say if it fails.

    expected: dict or list. An answer of another type is an error message.
    """
    # Python from python.org on a Mac may not know which websites to trust. The certifi package
    # has that list. Without it, the safe connection would be refused.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    request = Request(f"{address}?{urlencode(question)}", headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
    except HTTPError as error:  # the website did answer, but with an error, such as "too busy"
        raise LookupFailed(busy) from error
    except OSError as error:  # no internet, or no answer in time
        raise LookupFailed(offline) from error
    except ValueError as error:  # not JSON
        raise LookupFailed(busy) from error
    if not isinstance(reply, expected):
        raise LookupFailed(busy)
    return reply


def choose(titles: list[str], reply: dict) -> Article | None:
    """The first of our titles that has a real article."""
    leads_to = {
        step["from"]: step["to"]
        for kind in ("normalized", "redirects") for step in reply.get(kind, [])
    }
    pages = {page["title"]: page for page in reply.get("pages", [])}
    for title in titles:
        for _ in range(3):  # a small step can lead to another one, but never in circles
            title = leads_to.get(title, title)
        page = pages.get(title, {})
        if page.get("extract") and "disambiguation" not in page.get("pageprops", {}):
            return Article(title, first_sentences(page["extract"]), page.get("fullurl", ""))
    return None
