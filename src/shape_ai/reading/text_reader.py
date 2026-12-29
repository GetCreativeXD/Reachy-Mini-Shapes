"""Find lines of text in a picture and read them.

Two networks work one after the other:
1. The finder gives every pixel a number from 0 to 1: how much it looks like text.
2. The reader gets one straightened line of text. For each thin slice of it, from left to
   right, it says which character it sees.
OpenCV runs both on this computer, so nothing goes online and no extra package is needed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .model_files import get_models, read_characters

# The finder looks twice, at these sizes (multiples of 32). In the small picture, large words
# come apart better. In the large one, it also sees small print.
FINDER_SIDES = (640, 960)
IS_TEXT = 0.3  # a pixel with more than this belongs to text
SURE_TEXT = 0.5  # the average that an area needs
GROW = 1.6  # the finder marks only the core of a line, so we make each area larger
READER_HEIGHT = 48  # the reader wants every line to be this high
MIN_CERTAINTY = 0.75  # lines that were read with less certainty are mostly nonsense
MIN_OTHER = 0.6  # such a reading is only a hint for the search, see Line.others
CERTAIN = 0.95  # above this, a reading is almost always right
MIN_COLORS = 12  # of 255 steps between the 2% most green and the 2% most red parts
GRAIN = 9  # pixels; the blur against wood grain
TOO_DIFFERENT = 2.5  # one line so many times higher than another: huge letters next to small print
TRY_TURNED = 0.9  # below this, the line may be upside down


@dataclass(frozen=True)
class Line:
    text: str
    certainty: float  # 0 to 1, the average over the characters
    x: float  # the middle of the line, in pixels
    y: float
    height: float  # how large the letters are, in pixels
    on_circle: bool = False  # runs around a circle; see round_text.py
    others: tuple[str, ...] = ()  # what other looks read here. One of them may be right


class TextReader:
    def __init__(self, folder: Path) -> None:
        finder_file, reader_file = get_models(folder)
        self.finder = cv2.dnn.readNetFromONNX(str(finder_file))
        self.reader = cv2.dnn.readNetFromONNX(str(reader_file))
        characters = read_characters(reader_file)
        # The networks also know Chinese and Japanese. We only expect Latin letters, and with
        # fewer choices fewer mistakes are possible. U+0250 is where the Latin letters end.
        self.places = [
            place for place, character in enumerate(characters)
            if character < "\u0250" or character in "’‘“”–—"
        ]
        self.characters = [characters[place] for place in self.places]

    def read(
        self, image: np.ndarray, thorough: bool = True, colors: bool = False
    ) -> list[Line]:
        """All lines of text in an RGB picture, from top to bottom.

        thorough: look at several sizes, and also with more contrast. False is faster.
        colors: look once more at the colors only, see color_contrasts().
        """
        picture = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # these networks learned with BGR
        is_sign = str.isalnum
        looks = [
            (picture, side, is_sign) for side in (FINDER_SIDES if thorough else FINDER_SIDES[:1])
        ]
        if thorough:
            faded = more_contrast(picture)
            looks += [(faded, side, is_sign) for side in FINDER_SIDES]
        if colors:
            # A pattern can look like a row of digits here, so only lines with letters count.
            looks += [(look, FINDER_SIDES[0], str.isalpha) for look in color_contrasts(picture)]
        found = []
        for picture, side, counts in looks:
            for box in self._find(picture, side):
                text, certainty = self._read_box(picture, box)
                if certainty >= MIN_OTHER and any(map(counts, text)):
                    found.append((certainty, text, box))
        # Most lines were found several times. Of the certain ones we keep the longest, because a
        # part of a word can be read just as certainly. "PLE" is a perfect reading of a piece of
        # "APPLE". Of the others we keep the one that was read with the most certainty.
        lines, taken = [], []
        for certainty, text, box in sorted(found, key=how_good, reverse=True):
            if certainty >= MIN_CERTAINTY and not any(same_place(box, other) for other in taken):
                taken.append(box)
                (x, y), (_, height), _ = box
                others = {
                    other for _, other, place in found if other != text and same_place(box, place)
                }
                lines.append(Line(text, certainty, x, y, height, others=tuple(sorted(others))))
        return sorted(lines, key=lambda line: line.y)

    def text_pixels(self, image: np.ndarray) -> np.ndarray:
        """The places (x, y) in an RGB picture that look like text, at the smallest size."""
        textness = self._textness(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), min(FINDER_SIDES))
        rows, columns = np.nonzero(textness > IS_TEXT)
        zoom = np.array(image.shape[1::-1]) / np.array(textness.shape[::-1])
        return np.column_stack([columns, rows]) * zoom

    def _textness(self, picture: np.ndarray, side: int) -> np.ndarray:
        """How much each pixel looks like text, for the picture shrunk or enlarged to side."""
        scale = side / max(picture.shape[:2])
        height, width = (max(32, round(edge * scale / 32) * 32) for edge in picture.shape[:2])
        self.finder.setInput(to_input(cv2.resize(picture, (width, height))))
        return self.finder.forward()[0, 0]

    def _find(self, picture: np.ndarray, side: int) -> list[tuple]:
        """Boxes around the lines: ((middle x, middle y), (width, height), angle)."""
        textness = self._textness(picture, side)
        height, width = textness.shape
        areas, _ = cv2.findContours(
            (textness > IS_TEXT).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        zoom = np.array([picture.shape[1] / width, picture.shape[0] / height])
        boxes = []
        for area in areas:
            (x, y), (w, h), angle = cv2.minAreaRect(area)
            if min(w, h) < 3:
                continue
            mask = np.zeros(textness.shape, np.uint8)
            cv2.drawContours(mask, [area], -1, 1, -1)
            if textness[mask > 0].mean() < SURE_TEXT:
                continue
            extra = GROW * w * h / (w + h)
            corners = cv2.boxPoints(((x, y), (w + extra, h + extra), angle)) * zoom
            boxes.append(lying_down(cv2.minAreaRect(corners.astype(np.float32))))
        return boxes

    def _read_box(self, picture: np.ndarray, box: tuple) -> tuple[str, float]:
        """Read one box. A line that runs up, down or upside down is tried in both directions."""
        strip = cut_straight(picture, box)
        turns: Sequence[np.ndarray]
        if strip.shape[0] > 1.5 * strip.shape[1]:
            turns = [np.rot90(strip), np.rot90(strip, 3)]
        else:
            turns = [strip]
            best = self._read_strip(strip)
            if best[1] >= TRY_TURNED:
                return best
            turns = [strip, np.rot90(strip, 2)]
        return max((self._read_strip(turn) for turn in turns), key=lambda found: found[1])

    def _read_strip(self, strip: np.ndarray) -> tuple[str, float]:
        width = max(READER_HEIGHT, round(strip.shape[1] * READER_HEIGHT / strip.shape[0]))
        self.reader.setInput(to_input(cv2.resize(strip, (width, READER_HEIGHT))))
        return spell(self.reader.forward()[0][:, self.places], self.characters)


def to_input(picture: np.ndarray) -> np.ndarray:
    """Pixels from 0..255 to -1..1, and the order that networks want: colors, rows, columns."""
    return cv2.dnn.blobFromImage(picture, 1 / 127.5, mean=(127.5, 127.5, 127.5))


def lying_down(box: tuple) -> tuple:
    """The same box, described so that its angle is between -45 and 45 degrees."""
    middle, (width, height), angle = box
    while angle > 45:
        angle, width, height = angle - 90, height, width
    while angle < -45:
        angle, width, height = angle + 90, height, width
    return middle, (width, height), angle


def how_good(found: tuple) -> tuple[bool, float, float]:
    certainty, text, _ = found
    is_certain = certainty >= CERTAIN
    return is_certain, sum(map(str.isalnum, text)) if is_certain else certainty, certainty


def more_contrast(picture: np.ndarray) -> np.ndarray:
    """A second look for faded print, such as on wood. picture: blue, green, red.

    Dark ink stays dark in red light, but wood and other warm colors become bright. A little blur
    along the lines hides the grain. Then the darkest 2% become black and the brightest 2% white.
    """
    red = cv2.GaussianBlur(picture[:, :, 2], (GRAIN, 1), 0).astype(np.float32)
    dark, bright = np.percentile(red, (2, 98))
    red = np.clip((red - dark) / max(bright - dark, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.merge([red, red, red])


def color_contrasts(picture: np.ndarray) -> list[np.ndarray]:
    """Two more looks, for letters that are as dark as what is behind them, such as pink on green.

    LAB is another way to write a color: one number for the brightness, one from green to red and
    one from blue to yellow. We make a gray picture of each of the last two.
    """
    _, *colors = cv2.split(cv2.cvtColor(picture, cv2.COLOR_BGR2LAB))
    looks = []
    for color in colors:
        dark, bright = np.percentile(color, (2, 98))
        if bright - dark < MIN_COLORS:
            continue  # hardly any color, so this would only show noise
        gray = (color.astype(np.float32) - dark) / (bright - dark) * 255
        looks.append(cv2.merge([np.clip(gray, 0, 255).astype(np.uint8)] * 3))
    return looks


def same_place(one: tuple, other: tuple) -> bool:
    """Is the middle of one of these boxes inside the other box?

    Every box was made larger than its line, see GROW. So the box around huge letters often touches
    small print above it. For a small line, only the letters themselves count, not that edge.
    """
    small, large = sorted((one, other), key=lambda box: box[1][1])
    if large[1][1] > TOO_DIFFERENT * small[1][1]:
        place, (width, height), angle = large
        return _is_inside(small[0], (place, (width, height / GROW), angle))
    return _is_inside(small[0], large) or _is_inside(large[0], small)


def _is_inside(point: tuple, box: tuple) -> bool:
    return cv2.pointPolygonTest(cv2.boxPoints(box), point, False) >= 0


def cut_straight(picture: np.ndarray, box: tuple) -> np.ndarray:
    """Cut a tilted box out of the picture and turn it straight."""
    (x, y), (width, height), angle = box
    turn = cv2.getRotationMatrix2D((x, y), angle, 1)
    turn[:, 2] += width / 2 - x, height / 2 - y  # the middle of the box becomes the middle
    size = max(1, round(width)), max(1, round(height))
    return cv2.warpAffine(picture, turn, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def spell(slices: np.ndarray, characters: Sequence[str]) -> tuple[str, float]:
    """Turn "HH-EE-L-L-OO" into "HELLO". slices has one row of probabilities for each slice.

    A wide letter fills several slices, so repeats count once. Between two equal letters the
    network puts a "nothing here" (output 0). This way of writing is called CTC.
    """
    best = slices.argmax(axis=1)
    is_new = np.append(True, best[1:] != best[:-1]) & (best != 0)
    if not is_new.any():
        return "", 0.0
    text = "".join(characters[place] for place in best[is_new])
    return text.strip(), float(slices.max(axis=1)[is_new].mean())
