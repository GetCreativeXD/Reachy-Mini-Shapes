"""The answer to "Tell me more about it": the object's name, and what Wikipedia says about it."""

from collections.abc import Sequence
from typing import Protocol

from .wikipedia import Article, LookupFailed

SURE_ENOUGH = 0.55  # the same limit as "It looks like ..." in describe/wording.py

UNSURE = "I'm not sure what this is, so I did not look it up. Hold it closer and ask again."
NO_NAMES = "I can't name objects right now, so I have nothing to look up."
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
