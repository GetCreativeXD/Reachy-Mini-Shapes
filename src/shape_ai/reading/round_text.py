"""Read words that run around a circle, such as the name on a coaster or a bottle cap.

The networks read straight lines only. So we first look for a circle that the text lies on. Then
we unroll it, like peeling the label off a jar: every direction from the middle becomes a column,
and every distance from the middle becomes a row. Now the words are straight.

The circle of text is often not in the middle of the thing, and other text lies around it. So we
try a few circles and keep the one on which the most can be read.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .text_reader import Line, TextReader

SMALLEST, LARGEST = 0.1, 0.55  # the radius of the circle, compared with the size of the thing
GUESSES = 3000  # circles through three random text pixels
PIXELS = 1200  # so many text pixels are compared with every circle
THICK = 0.06  # text pixels this close to a circle, compared with its radius, lie on it
DIRECTIONS = 36  # we look at the circle in steps of 10 degrees
MIN_SCORE = 6.0  # lower means: this text does not lie on a circle
TRIES = 4  # circles that we really read

INNER, OUTER = 0.65, 1.35  # the ring that we unroll, compared with the radius
MIN_CERTAINTY = 0.93  # stricter than for straight lines, since unrolling bends the letters
MIN_LETTERS = 3


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float
    score: float


def find_circles(points: np.ndarray, size: float) -> list[Circle]:
    """Circles that many text pixels lie on, the best first. points has one x, y per row.

    This is called RANSAC: guess many times from very little data, and keep the guesses that
    the rest of the data agrees with. Three points are enough to draw a circle.
    """
    if len(points) < 50:
        return []
    chance = np.random.default_rng(0)  # always the same guesses, so the same answer
    a, b, c = (points[chance.integers(len(points), size=GUESSES)].astype(float) for _ in range(3))
    b, c = b - a, c - a  # now a is the zero point, which makes the formula shorter
    twice_area = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    usable = np.abs(twice_area) > 1e-6  # three points on a straight line give no circle
    a, b, c, twice_area = a[usable], b[usable], c[usable], twice_area[usable]
    b2, c2 = (b**2).sum(axis=1), (c**2).sum(axis=1)
    x = (c[:, 1] * b2 - b[:, 1] * c2) / twice_area
    y = (b[:, 0] * c2 - c[:, 0] * b2) / twice_area
    radius = np.hypot(x, y)
    fits = (radius > SMALLEST * size) & (radius < LARGEST * size)
    some = points[chance.integers(len(points), size=PIXELS)]
    circles = [
        Circle(cx, cy, r, _score(some, cx, cy, r))
        for cx, cy, r in zip((x + a[:, 0])[fits], (y + a[:, 1])[fits], radius[fits])
    ]
    different: list[Circle] = []
    for circle in sorted(circles, key=lambda each: each.score, reverse=True):
        if circle.score < MIN_SCORE or len(different) == TRIES:
            break
        if all(_distance(circle, other) > 0.2 for other in different):
            different.append(circle)
    return different


def _score(points: np.ndarray, x: float, y: float, radius: float) -> float:
    """High if there is text in many directions, and if much of all the text is on the circle."""
    right, down = points[:, 0] - x, points[:, 1] - y
    on = np.abs(np.hypot(right, down) - radius) < THICK * radius
    directions = np.arctan2(down[on], right[on]) * DIRECTIONS / (2 * np.pi)
    return len(np.unique(directions.astype(int))) * float(on.mean()) ** 0.5


def _distance(one: Circle, other: Circle) -> float:
    """How different two circles are, compared with their size."""
    apart = np.hypot(one.x - other.x, one.y - other.y) + abs(one.radius - other.radius)
    return apart / max(one.radius, other.radius)


def unroll(image: np.ndarray, circle: Circle) -> np.ndarray:
    """The ring as a strip: outside on top, going around clockwise, starting at the right."""
    edge, around = round(OUTER * circle.radius), round(2 * np.pi * circle.radius)
    # warpPolar makes one row for each direction, and one column for each distance.
    rows = cv2.warpPolar(image, (edge, around), (circle.x, circle.y), edge, cv2.INTER_CUBIC)
    strip = cv2.rotate(rows, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return strip[: edge - round(INNER * circle.radius)]


def read_ring(reader: TextReader, image: np.ndarray, circle: Circle) -> list[Line]:
    """The words on one circle. Their x and y are places in the picture again."""
    strip = unroll(image, circle)
    height, around = strip.shape[:2]
    # A strip has a start and an end, but a ring does not. A second copy completes the words
    # that were cut in two.
    strip = np.hstack([strip, strip])
    window = 4 * height  # overlapping pieces, so every word is whole in one of them
    found = []
    for start in range(0, around, window // 2):
        for line in reader.read(strip[:, start:start + window], thorough=False):
            letters = sum(letter.isalnum() for letter in line.text)
            if line.certainty >= MIN_CERTAINTY and letters >= MIN_LETTERS:
                # With the space after it, a letter on a ring is a bit wider than it is high.
                width = letters * 1.2 * line.height
                found.append((letters, line, (line.x + start) % around, width))
    # A word is in more than one piece. We keep the longest reading of each place.
    kept: list[tuple] = []
    for each in sorted(found, key=lambda each: (each[0], each[1].certainty), reverse=True):
        if not any(_same_part(each, other, around) for other in kept):
            kept.append(each)
    lines = []
    for _, line, place, _ in kept:
        # We turned the ring, so it runs clockwise from the right-hand side.
        angle = 2 * np.pi * place / around
        lines.append(replace(
            line, x=circle.x + circle.radius * float(np.cos(angle)),
            y=circle.y + circle.radius * float(np.sin(angle)), on_circle=True,
        ))
    return lines


def _same_part(one: tuple, other: tuple, around: int) -> bool:
    apart = abs(one[2] - other[2])
    return min(apart, around - apart) < max(one[3], other[3]) / 2


def add_round_text(reader: TextReader, image: np.ndarray, lines: list[Line]) -> list[Line]:
    """The straight lines, plus the words on a circle if there is one."""
    best, best_circle = [], None
    for circle in find_circles(reader.text_pixels(image), max(image.shape[:2])):
        ring = read_ring(reader, image, circle)
        if _letters(ring) > _letters(best):
            best, best_circle = ring, circle
    if best_circle is None:
        return lines

    def on_ring(line: Line) -> bool:
        distance = np.hypot(line.x - best_circle.x, line.y - best_circle.y)
        return INNER < distance / best_circle.radius < OUTER

    # Pieces of the curved words were also read as straight lines, with some mistakes. If the
    # ring gave clearly fewer letters than those, the text was not curved after all. The same if
    # it gave a single word: a straight word also fits on a large circle.
    straight = [line for line in lines if on_ring(line)]
    if straight and len(best) < 2 or _letters(best) < 0.8 * _letters(straight):
        return lines
    others = [line for line in lines if not on_ring(line)]
    return sorted([*others, *best], key=lambda line: line.y)


def _letters(lines: list[Line]) -> int:
    return sum(letter.isalnum() for line in lines for letter in line.text)
