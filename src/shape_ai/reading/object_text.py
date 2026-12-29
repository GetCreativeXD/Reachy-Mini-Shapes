"""Read what is written on the object, and leave out other writing, such as a shirt behind it."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
import re

import cv2
import numpy as np

from shape_ai.data.preprocess import center_square
from shape_ai.describe.locate import SIDE, locate
from shape_ai.model.outline_finder import OutlineFinder

from .clutter import without_clutter
from .round_text import add_round_text
from .text_reader import Line, TextReader

ROOM = 0.05  # look a little past the outline, which is never exact
# The largest letters must be at least this high, compared with the object. Smaller print, such
# as the sticker on a banana, does not name the thing.
LARGE_ENOUGH = 0.035
MAIN_SIZE = 0.4  # compared with the largest letters. Titles and names are printed large
MOST_LINES = 6
CLEAR = 0.85  # certainty that a line needs before we say it or look it up
MIN_LETTERS = 3
NEAR = 1.0  # a gap of so many letter heights is still the same thing
FILLS_BOX = 0.8  # a circle fills 0.79 of the box around it, a book almost 1
THREE_EQUAL = re.compile(r"(.)\1\1")


class ObjectReader:
    def __init__(self, reader: TextReader, outlines: OutlineFinder | None) -> None:
        self.reader = reader
        self.outlines = outlines

    @classmethod
    def load(cls, folder: Path, outline_file: Path) -> "ObjectReader":
        outlines = OutlineFinder(outline_file) if outline_file.exists() else None
        return cls(TextReader(folder), outlines)

    def read(self, image: np.ndarray, shape: str | None) -> list[Line]:
        """The lines on the object in an RGB picture. shape is the answer of ShapeCNN."""
        view = center_square(image)
        thing = locate(view, shape, self.outlines)
        # We don't know where it is, or it seems to be a drawing, which may be a part of a cover.
        if thing is None or thing.is_drawing:
            return self.reader.read(view, colors=True)
        # locate() works on a small copy. We read the full picture, where small print is sharp.
        zoom = view.shape[0] / SIDE
        left, top, right, bottom = thing.box
        room = ROOM * max(right - left, bottom - top)
        x1, y1 = (max(0, int((side - room) * zoom)) for side in (left, top))
        x2, y2 = (int((side + room) * zoom) for side in (right, bottom))
        cutout = view[y1:y2, x1:x2]
        lines = add_round_text(self.reader, cutout, self.reader.read(cutout, colors=True))
        points, *_ = cv2.findContours(
            thing.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        outline = whole_outline(np.vstack(points))
        lines = [
            line for line in lines
            if cv2.pointPolygonTest(
                outline, ((line.x + x1) / zoom, (line.y + y1) / zoom), True
            ) > -room
        ]
        # From here on, x and y are places in the whole view.
        lines = [replace(line, x=line.x + x1, y=line.y + y1) for line in lines]
        around = self.reader.read(view, thorough=False)
        lines = add_connected(lines, around, tuple(side * zoom for side in thing.box))
        smallest = LARGE_ENOUGH * max(right - left, bottom - top) * zoom
        return lines if any(line.height >= smallest for line in lines) else []


def add_connected(
    lines: Sequence[Line], around: Sequence[Line], box: tuple[float, float, float, float]
) -> list[Line]:
    """Also keep the lines that go on where the outline stops.

    Of a cover with two colors, the outline sometimes holds only one half. A line close to it
    belongs to the same thing, and then the next line may be close to that one. Writing on a
    shirt is mostly further away. box: left, top, right, bottom of the outline.
    """
    kept, left_over = list(lines), [line for line in around if line.certainty >= CLEAR]
    box = np.array(box, float)
    grew = True
    while grew:
        grew = False
        for line in list(left_over):
            half_width = 0.25 * line.height * len(line.text)  # letters are about half as wide
            x1, x2 = line.x - half_width, line.x + half_width
            gap = max(box[1] - line.y, line.y - box[3], 0) - line.height / 2
            shared = min(x2, box[2]) - max(x1, box[0])
            if gap > NEAR * line.height or shared < half_width:
                continue
            left_over.remove(line)
            grew = True
            if not any(is_same_line(line, other) for other in kept):
                kept.append(line)
            top, bottom = line.y - line.height / 2, line.y + line.height / 2
            box = np.hstack([np.minimum(box[:2], (x1, top)), np.maximum(box[2:], (x2, bottom))])
    return sorted(kept, key=lambda line: line.y)


def is_same_line(one: Line, other: Line) -> bool:
    """Was this line also found in the other look?"""
    height = max(one.height, other.height)
    longest = max(len(one.text), len(other.text))
    return abs(one.y - other.y) < 0.5 * height and abs(one.x - other.x) < 0.25 * height * longest


def whole_outline(points: np.ndarray) -> np.ndarray:
    """The outline without dents. Of a book with a bright picture, a corner is sometimes missing,
    so something that almost fills a rectangle becomes that rectangle."""
    hull = cv2.convexHull(points).astype(np.float32)
    box = cv2.minAreaRect(hull)
    if cv2.contourArea(hull) >= FILLS_BOX * box[1][0] * box[1][1]:
        return cv2.boxPoints(box).astype(np.float32)
    return hull


def main_lines(lines: Sequence[Line], most: int = MOST_LINES) -> list[Line]:
    """The few lines with the largest letters, from top to bottom: usually the name.

    Words around a circle are often a name too, however small, so they always count.
    Formulas and codes never do: see clutter.py.
    """
    clear: dict[str, Line] = {}  # the same words twice count once
    for line in without_clutter(lines):
        letters = sum(letter.isalnum() for letter in line.text)
        if line.certainty >= CLEAR and letters >= MIN_LETTERS:
            clear.setdefault(line.text.lower(), line)
    if not clear:
        return []
    # A large number, such as the 150 in "150 Activities", must not hide the words next to it.
    with_words = [line for line in clear.values() if any(map(str.isalpha, line.text))]
    largest = max(line.height for line in with_words or clear.values())
    main = [
        line for line in clear.values() if line.on_circle or line.height >= MAIN_SIZE * largest
    ]
    main = sorted(main, key=lambda line: (line.on_circle, line.height), reverse=True)[:most]
    return sorted(main, key=lambda line: line.y)


def easy_to_say(text: str) -> str:
    """"STARQUEST" becomes "Starquest": some voices spell words in capitals letter by letter.

    Short words without a vowel, such as "DVD", stay as they are: those should be spelled.
    So do words with three equal letters, such as "AAA".
    """
    words = (
        word.capitalize() if word.isupper() and (len(word) > 3 or set(word) & set("AEIOU"))
        and not THREE_EQUAL.search(word)
        else word for word in text.split()
    )
    return " ".join(words).strip(" .,:;-")


def quote(lines: Sequence[Line]) -> str:
    """The main lines as part of a sentence: "Starquest Legends"."""
    return " ".join(easy_to_say(line.text) for line in main_lines(lines))


def words_sentence(lines: Sequence[Line]) -> str | None:
    """What to say about the writing, or None if nothing could be read."""
    words = quote(lines)
    return f'On it I read: "{words}".' if words else None
