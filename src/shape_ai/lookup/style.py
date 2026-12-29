"""Tell more about the style of a product: "Earl Grey tea" says more than "tea".

A label often names the style in large print, such as a kind of tea, wine or beer. Wikipedia has
articles about many of them. This also helps if the brand is unknown.
"""

from collections.abc import Sequence
import re

from shape_ai.reading.text_reader import Line

from .wikipedia import Article, first_sentences, search_wikipedia
from .words import simple

# Not a style, but somebody who makes it.
MAKER = re.compile(
    r"\b(brands?|company|corporation|distillery|brewery|winery|producer|manufacturer|list|"
    r"chain|retailer|person|film|song|album|band)\b"
)


def find_style(kind: str, lines: Sequence[Line]) -> Article | None:
    """The article about this style, or None. LookupFailed when offline.

    kind: the type of product, such as "tea". lines: only the largest ones, their words are sent.
    """
    # "malts" and "malt" are the same word for us.
    printed = {word.rstrip("s") for line in lines for word in simple(line.text).split()}
    words = [word for word in printed if len(word) > 2 and word.isalpha()]
    kind_word = simple(kind).split()[-1].rstrip("s")
    start = kind_word.rstrip("y")  # also "whiskies" and "whiskey"
    if not set(words) - {kind_word}:
        return None

    def fits(page: dict) -> bool:
        about = (page.get("description") or page.get("extract", "")[:200]).lower()
        title = [word.rstrip("s") for word in simple(page["title"]).split()]
        return (
            len(title) > 1 and set(title) <= printed | {kind_word}
            and bool(set(title) - {kind_word})
            and f" {start}" in f" {simple(page['title'])} {simple(about)}"
            and bool(page.get("extract")) and not MAKER.search(about)
            and "disambiguation" not in page.get("pageprops", {})
        )

    pages = search_wikipedia(" OR ".join(sorted(dict.fromkeys([*words, kind_word]))))
    # The longest title says the most: "Earl Grey tea" and not only "Grey tea".
    best = max(filter(fits, pages), key=lambda page: len(page["title"]), default=None)
    if best is None:
        return None
    return Article(best["title"], first_sentences(best["extract"]), best.get("fullurl", ""))
