"""Leave out writing that does not say what a thing is: formulas, codes and phrases like "Scan me".

These are rules, not a trained network. They are easy to read and to change, and there are not
enough examples to learn from. If only clutter is left, nothing is thrown away.
"""

from collections.abc import Sequence
import re

from .text_reader import Line

# Phrases that are on many different things.
PHRASES = re.compile(
    r"^\W*(scan (me|here|for|to|the)\b.*|made in \w+|follow us.*|find us.*|visit us.*|like us.*|"
    r"please recycle.*|recycle me|net (wt|weight).*|drink responsibly|enjoy responsibly|"
    r"for more info.*|open here|this side up|fragile)\W*$",
    re.IGNORECASE,
)
FORMULA = re.compile(r"[=<>^~\\]|\w\(\w")  # "E=mc2", "cos(x)"
BINARY = re.compile(r"^[01 ]{3,}$")  # a decoration on things about computers
CODE = re.compile(r"^[A-Z]{0,4}\d*-?[\d.,]+[A-Z]*(-\w+)?$")  # "AB-12-3", "0402", "8.5"
MANY = 3  # one code can be a name, such as "PS3" or "WD-40". Three or more are not
BUSY = 20  # lines. Among so many, short pieces of nonsense look like names
BUSY_CERTAINTY = 0.97
SHORT = 5  # letters

OTHER_BOOK = re.compile(
    r"\b(?:author|creator|writer) of\b|\b(?:which|that) inspired\b|\binspiration for\b",
    re.IGNORECASE,
)


def without_clutter(lines: Sequence[Line]) -> list[Line]:
    codes = [line for line in lines if CODE.match(line.text.strip())]
    is_busy = len(lines) >= BUSY
    useful = [
        line for line in lines
        if not PHRASES.match(line.text) and not FORMULA.search(line.text)
        and not BINARY.match(line.text)
        and not (len(codes) >= MANY and line in codes)
        and not (is_busy and line.certainty < BUSY_CERTAINTY and len(line.text) <= SHORT)
    ]
    return useful if any(map(has_word, useful)) else list(lines)


def has_word(line: Line) -> bool:
    return sum(map(str.isalpha, line.text)) > 2


def without_other_books(lines: Sequence[Line]) -> list[Line]:
    """Without "From the author of Harvest" and "The novel that inspired the film Harvest".

    That is the title of another book or of a film. It often goes on in the next lines, with letters
    of about the same size. lines: from top to bottom.
    """
    kept, before = [], None
    for line in lines:
        goes_on = (
            before is not None
            and line.y - before.y < 2.5 * before.height
            and before.height / 1.4 < line.height < 1.3 * before.height
        )
        if OTHER_BOOK.search(line.text) or goes_on:
            before = line
        else:
            kept.append(line)
            before = None
    return kept
