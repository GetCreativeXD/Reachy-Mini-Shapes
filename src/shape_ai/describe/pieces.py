"""Cut words into the pieces that CLIP knows, such as "swordfish" into "sword" and "fish".

Networks only work with numbers, so each piece has a number. CLIP starts from single letters
and joins the pair that comes first in its list, again and again ("byte pair encoding").
The list, clip_pieces.txt.gz, is OpenAI's file from github.com/openai/CLIP (MIT license).
"""

import gzip
from pathlib import Path

LIST_FILE = Path(__file__).with_name("clip_pieces.txt.gz")
LETTERS = 256
JOINS = 49152 - LETTERS - 2  # how many lines of OpenAI's list CLIP uses


class WordCutter:
    def __init__(self, list_file: Path = LIST_FILE) -> None:
        lines = gzip.open(list_file, "rt", encoding="utf-8").read().split("\n")[1 : JOINS + 1]
        joins = [tuple(line.split()) for line in lines]
        self.order = {pair: place for place, pair in enumerate(joins)}
        # CLIP numbers the visible characters first, then the same ones as the end of a word.
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        letters = [chr(code) for code in visible] + [chr(256 + i) for i in range(68)]
        names = letters + [letter + "</w>" for letter in letters]
        names += ["".join(pair) for pair in joins]
        self.number = {name: place for place, name in enumerate(names)}

    def cut_text(self, text: str) -> list[int]:
        """The piece numbers of a text in small letters, without punctuation."""
        return [piece for word in text.split() for piece in self.cut(word)]

    def cut(self, word: str) -> list[int]:
        """The piece numbers of one word in small letters."""
        parts = [*word[:-1], word[-1] + "</w>"]
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            best = min(pairs, key=lambda pair: self.order.get(pair, len(self.order)))
            if best not in self.order:
                break
            place = pairs.index(best)
            parts[place : place + 2] = ["".join(best)]
        return [self.number[part] for part in parts]
