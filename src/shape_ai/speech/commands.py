"""Work out what a question means, with fixed rules and no language model.

A sentence can be typed in many ways, but the app can only do a few things. parse() turns
the sentence into one of those few, called an intent. Rules like these are easy to test:
the same words always give the same intent. 
These rules only know certain words. understander.py is a network that also understands other
wordings. The rules are used when that network is not there.
"""

from dataclasses import dataclass
from enum import Enum, auto
import re

from shape_ai.data.config import CLASS_NAMES


class Intent(Enum):
    """Everything a person can ask for. Nothing outside this list can ever happen."""

    WHAT_SHAPE = auto()
    DESCRIBE = auto()
    FIND = auto()  # "Find a triangle", about the picture in front of the camera now
    SIMILAR = auto()  # gets the same answer as DESCRIBE, which contains similar photos
    TELL_MORE = auto()  # the only question that uses the internet
    HELP = auto()
    QUIT = auto()
    NOT_UNDERSTOOD = auto()


@dataclass(frozen=True)
class Command:
    intent: Intent
    # Only for FIND: the shape to look for, or None if it is one we do not know.
    shape: str | None = None
    # Only for NOT_UNDERSTOOD: what it could mean, or None if it was no question for us.
    guess: Intent | None = None


QUIT_WORDS = {"quit", "exit", "stop", "bye", "goodbye", "q"}
SIMILAR_WORDS = {"similar", "example", "examples"}
MORE_WORDS = {"online", "internet", "wikipedia"}
LOOK_WORDS = {"find", "search", "look"}


def parse(question: str) -> Command:
    """Find the intent of a question. The first rule that fits wins, so order matters.

    "Search for similar examples" and "Search for a triangle" both start with "search".
    That is why the rule for similar examples comes before the rule for finding a shape.
    """
    # Small letters, no punctuation: "What's this?" becomes ["what", "s", "this"].
    words = re.findall(r"[a-z]+", question.lower())
    text = " ".join(words)
    # rstrip("s") makes "triangles" count as "triangle".
    shapes = {word.rstrip("s") for word in words} & set(CLASS_NAMES)

    if text in QUIT_WORDS:
        return Command(Intent.QUIT)
    if "help" in words or "can you do" in text or "can i ask" in text:
        return Command(Intent.HELP)
    if SIMILAR_WORDS & set(words):
        return Command(Intent.SIMILAR)
    # Before DESCRIBE, because "Tell me more" also contains "tell me".
    asks_more = r"\b(tell me more|more about|look (it|this|that) up)\b"
    if MORE_WORDS & set(words) or re.search(asks_more, text):
        return Command(Intent.TELL_MORE)
    if {"describe", "description", "details", "detail"} & set(words) or "tell me" in text:
        return Command(Intent.DESCRIBE)
    if len(shapes) == 1:  # "Find a triangle", but also "Is this a triangle?"
        return Command(Intent.FIND, shapes.pop())
    # "What is this?" is about the thing. "What shape is this?" is only about its shape.
    asks_thing = r"\b(object|thing|you see|holding|what (is|s) (this|that|it))\b"
    if not shapes and "shape" not in words and re.search(asks_thing, text):
        return Command(Intent.DESCRIBE)
    # Two shapes, "Is it a square or a rectangle?", is a question about what it is.
    if shapes or "shape" in words or "which is" in text:
        return Command(Intent.WHAT_SHAPE)
    if LOOK_WORDS & set(words):  # "Find a star": understood, but not one of our shapes
        return Command(Intent.FIND, None)
    return Command(Intent.NOT_UNDERSTOOD)
