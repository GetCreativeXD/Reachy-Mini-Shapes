"""Repair reading mistakes, such as "Cioud" for "Cloud".

A normal spell checker compares with a dictionary. That would do harm here: the names of companies
are often not in it, and would become ordinary words. So nothing is corrected in advance. We
search with "one letter may be wrong", and correct a word only if that makes it a word in the name
of something that really exists. Afterwards, that name has to pass the same checks as always.
"""

from collections.abc import Sequence
from dataclasses import replace
import re

from shape_ai.reading.text_reader import Line

from .words import simple

SHORTEST = 5  # letters. Many short words differ by one letter: "bear" and "beer"
SHORTEST_ALONE = 8  # a longer word is needed if no other word fits exactly
# (what was read, what it may be). The reader mixes these up most.
LOOK_ALIKES = [
    ("l", "i"), ("i", "l"), ("1", "l"), ("1", "i"), ("0", "o"), ("rn", "m"), ("m", "rn"),
    ("c", "e"), ("vv", "w"), ("5", "s"),
]


def one_mistake(one: str, other: str) -> bool:
    """Is there exactly one wrong, missing or extra letter, or are two neighbors swapped?"""
    if one == other or abs(len(one) - len(other)) > 1:
        return False
    start = 0
    while start < min(len(one), len(other)) and one[start] == other[start]:
        start += 1
    a, b = one[start:], other[start:]
    return (
        a[1:] == b[1:]  # wrong
        or a[1:] == b or a == b[1:]  # extra, missing
        or (a[:2] == b[:2][::-1] and a[2:] == b[2:])  # swapped
    )


def fuzzy(word: str) -> str:
    """The way to ask Wikipedia for this word and all words with one mistake."""
    return f"{word}~1" if len(word) >= SHORTEST and word.isalpha() else word


def look_alikes(text: str, known: set[str]) -> list[str]:
    """This text with one look-alike exchanged, in words that are not known: "Summlt"."""
    words = simple(text).split()
    texts = []
    for number, word in enumerate(words):
        if word in known or len(word) < SHORTEST:
            continue
        for seen, meant in LOOK_ALIKES:
            for found in re.finditer(seen, word):
                right = word[:found.start()] + meant + word[found.end():]
                texts.append(" ".join([*words[:number], right, *words[number + 1:]]))
    return texts


def corrected(lines: Sequence[Line], name: str, shortest: int | None = None) -> list[Line]:
    """The lines, with words that are almost a word of this name replaced by that word."""
    wanted = simple(name).split()
    printed = {word for line in lines for word in simple(line.text).split()}
    others_fit = any(len(word) > 2 and word in printed for word in wanted)
    shortest = shortest or (SHORTEST if others_fit else SHORTEST_ALONE)

    def correct(word: str) -> str:
        if len(word) < shortest or word in wanted:
            return word
        return next((right for right in wanted if one_mistake(word, right)), word)

    result = []
    for line in lines:
        words = simple(line.text).split()
        right = [correct(word) for word in words]
        # A line without a mistake stays exactly as it is printed.
        result.append(line if right == words else replace(line, text=" ".join(right)))
    return result
