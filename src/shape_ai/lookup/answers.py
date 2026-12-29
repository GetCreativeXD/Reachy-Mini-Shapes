"""The answer to "Tell me more about it": the object's name, and what Wikipedia says about it."""

from collections.abc import Sequence
from typing import Protocol

from shape_ai.logo.finder import Logo
from shape_ai.reading.object_text import quote
from shape_ai.reading.text_reader import Line

from .exact import LONGEST as MORE_LONGEST, SENTENCES as MORE_SENTENCES
from .exact import WITH_TITLE, Item, find_exact, is_book, is_private, lines_to_send
from .product import NOT_IN_SHOPS, find_product, find_type, printed_type, product_sentences
from .style import find_style
from .wikipedia import LONGEST, SENTENCES, Article, LookupFailed, first_sentences

SURE_ENOUGH = 0.55  # the same limit as "It looks like ..." in describe/wording.py

UNSURE = "I'm not sure what this is, so I did not look it up. Hold it closer and ask again."
NO_NAMES = "I can't name objects right now, so I have nothing to look up."
UNREADABLE = "There are words on this, but I can't read them well enough. Hold it closer."
PRIVATE_WORDS = "The words on this could be private, so I did not look them up."
SWITCHED_OFF = "Looking things up online is switched off."


class NamedGuess(Protocol):
    """A name from the list, such as "a mug". Real one: shape_ai.describe.names.Guess."""

    @property
    def name(self) -> str: ...
    @property
    def probability(self) -> float: ...


class FactSource(Protocol):
    """Where the facts come from. Real one: Wikipedia. The tests use a fake one."""

    def find(self, name: str) -> Article | None: ...
    def article(self, title: str) -> Article | None: ...


def tell_exactly(
    guesses: Sequence[NamedGuess], lines: Sequence[Line], facts: FactSource,
    logo: Logo | None = None,
) -> tuple[str, str]:
    """Like tell_more, but first try to find out which one it is.

    lines: what was read on the object. Printed words say it best, so they come first.
    logo: the brand whose logo was recognized. It is used if the words did not help.
    """
    words = quote(lines)
    kinds = {guess.name: guess.probability for guess in guesses}
    before = ""
    if is_book(kinds):
        logo = None  # pictures on covers look like all kinds of logos
    if words or lines and is_book(kinds):
        try:
            item = find_exact(lines, kinds)
        except LookupFailed as problem:
            return f'On it I read: "{words}". {problem}' if words else str(problem), ""
        # find_exact() sends nothing of a private thing, except the name of a company.
        if item and item.brand:
            return tell_product(item, lines, kinds), item.link
        if item:
            source = item.source[0].upper() + item.source[1:]
            facts_text = f" {source} says: {item.summary}" if item.summary else ""
            return f"{item.sentence}{facts_text}", item.link
        if not words:
            return UNREADABLE, ""  # what a book is in general would not help
        before = f'On it I read: "{words}"'
        before = PRIVATE_WORDS if is_private(kinds) else before
        kind = None if is_private(kinds) or logo else find_type(lines, kinds)
        style = known_style(kind, lines) if kind else None
        if style:
            return f"{before}. This looks like {kind}, but I could not find the brand. {style}", ""
    if logo:
        text, link = tell_logo(logo, lines, kinds, facts)
        # The words of a private thing were not looked up. The name of the brand is from our list.
        return f"{before.rstrip('.')}. {text}" if before else text, link

    text, link = tell_more(guesses, facts)
    if before.startswith("On it"):
        before += ", but I could not find out which one it is."
    if before and text == UNSURE:
        return before, link
    return f"{before} {text}".strip(), link


def tell_logo(
    logo: Logo, lines: Sequence[Line], kinds: dict[str, float], facts: FactSource
) -> tuple[str, str]:
    """About a thing with a logo on it. Only the name of the brand and the type go online."""
    name = logo.brand.name
    kind = max(kinds, key=kinds.get, default=None)
    if kind and kinds[kind] >= SURE_ENOUGH and kind not in WITH_TITLE:
        sentence = f"This looks like {kind} with the logo of {name}."
    else:
        sentence = f"I think I see the logo of {name}."
    try:
        article = facts.article(logo.brand.article)
    except LookupFailed as problem:
        return f"{sentence} {problem}", ""
    if article is None:
        return f"{sentence} I found nothing about {name} on Wikipedia.", ""
    item = Item(sentence, article.summary, "Wikipedia", article.link, brand=name)
    return tell_product(item, lines, kinds, by_logo=True), article.link


def tell_product(
    item: Item, lines: Sequence[Line], kinds: dict[str, float], by_logo: bool = False
) -> str:
    """About a thing of which we know the brand: first the product, then who makes it.

    A logo is on many things that the brand did not make, so then we keep item.sentence.
    """
    kind = find_type(lines, kinds)
    named = kind and not by_logo
    parts = [f"This looks like {kind} from {item.brand}." if named else item.sentence]
    if kind and kind not in NOT_IN_SHOPS | WITH_TITLE:
        product = find_product(item.brand, kind, lines)
        if product:
            parts.append(product_sentences(product))
    style = known_style(kind, lines) if named else None
    if style:
        parts.append(style)
    # Without a product there is time to say more about the company.
    count, longest = (SENTENCES, LONGEST) if len(parts) > 1 else (MORE_SENTENCES, MORE_LONGEST)
    about = first_sentences(item.summary, count, longest)
    maker = "brand" if item.source == "Wikipedia" else "company"
    parts.append(f"About the {maker}, {item.source} says: {about}")
    if item.website:
        parts.append(f"Its website says: {item.website}")
    return " ".join(parts)


def known_style(kind: str, lines: Sequence[Line]) -> str | None:
    """What Wikipedia says about this style of tea, wine and so on, if the label names one."""
    if kind != printed_type(lines):  # only seen, not printed
        return None
    try:
        style = find_style(kind, lines_to_send(lines))
    except LookupFailed:
        return None  # the rest is still worth saying
    return f"About {style.title}, Wikipedia says: {style.summary}" if style else None


def tell_more(guesses: Sequence[NamedGuess], facts: FactSource) -> tuple[str, str]:
    """The sentences to say, and a link to read on ("" if there is none).

    guesses: the most likely name first. Facts about the wrong thing would sound very
    convincing, so with an unsure name we look nothing up.
    """
    if not guesses or guesses[0].probability < SURE_ENOUGH:
        return UNSURE, ""
    name = guesses[0].name
    spoken = name.replace(" s cube", "'s cube")
    seen = f"It looks like {spoken}."
    try:
        article = facts.find(name)
    except LookupFailed as problem:
        return f"{seen} {problem}", ""
    if article is None:
        return f"{seen} I found nothing about {spoken} on Wikipedia.", ""
    return f"{seen} Wikipedia says: {article.summary}", article.link
