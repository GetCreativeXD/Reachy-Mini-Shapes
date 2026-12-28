"""Recognize a brand by its logo, also when no name is printed next to it.

    object --> 14 square pieces --> CLIP's eyes --> compare with "the Nike logo", "the Apple logo"...

CLIP learned from pictures with text from the internet, and many of those show logos. So it already
knows the well-known ones, and we don't need to train. brand_names.txt is the list it can choose from.

A logo is often small. Therefore CLIP looks at the whole object and at pieces of it. And because it
must be able to say "there is no logo here", the names of ordinary things are in the list too: a
piece with only a hand on it should look like "a hand", and not like the most similar brand.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize

from shape_ai.app.result import ShapeResult
from shape_ai.data.preprocess import center_square
from shape_ai.describe.describer import shows_an_object
from shape_ai.describe.eyes import Clip, prepare
from shape_ai.describe.locate import SIDE, locate
from shape_ai.describe.names import SHARPNESS, read_names
from shape_ai.describe.pieces import WordCutter
from shape_ai.model.outline_finder import OutlineFinder

BRANDS_FILE = Path(__file__).with_name("brand_names.txt")
# Below this we say nothing. docs/logos.md shows what other limits would do.
SURE_LOGO = 0.8
# With words on the object: CLIP reads a little, and can take unknown words for a similar brand.
SURE_WITH_WORDS = 0.9
ROOM = 0.05  # look a little past the outline, which is never exact

# The average of a few ways to say it is steadier than one sentence.
LOGO_WAYS = ("the {} logo", "a photo of the {} logo", "a {} logo on a product")
OTHER_WAYS = ("a photo of {}", "a close up of {}")
# Besides the names in object_names.txt, this is what a piece without a logo can show.
OTHERS = (
    "a hand", "a wall", "a room", "a face", "a plain surface", "a wooden table", "a shirt",
    "some text", "a pattern", "a sign with words", "a street", "a person",
)
# The size of the pieces, compared with the object, and how many fit next to each other.
PIECES = ((1.0, 1), (0.6, 2), (0.4, 3))


@dataclass(frozen=True)
class Brand:
    name: str  # "Apple"
    article: str  # its article on Wikipedia, "Apple Inc."


@dataclass(frozen=True)
class Logo:
    brand: Brand
    probability: float  # compared with the other brands and things in the list


def read_brands(file: Path = BRANDS_FILE) -> list[Brand]:
    brands = []
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, article = (part.strip() for part in line.partition(" = "))
            brands.append(Brand(name, article or name))
    return brands


def cut_pieces(picture: np.ndarray) -> list[np.ndarray]:
    """The whole picture, four pieces of it and nine smaller ones. Neighbors overlap."""
    height, width = picture.shape[:2]
    pieces = []
    for share, count in PIECES:
        high, wide = max(1, int(share * height)), max(1, int(share * width))
        for top in np.linspace(0, height - high, count).astype(int):
            for left in np.linspace(0, width - wide, count).astype(int):
                pieces.append(picture[top : top + high, left : left + wide])
    return pieces


class LogoFinder:
    def __init__(
        self, clip: Clip, cutter: WordCutter, brands: Sequence[Brand],
        outlines: OutlineFinder | None,
    ) -> None:
        self.clip = clip
        self.brands = list(brands)
        self.outlines = outlines

        def meaning(names: Sequence[str], ways: Sequence[str]) -> torch.Tensor:
            # CLIP only knows small letters.
            texts = [[cutter.cut_text(way.format(name).lower()) for name in names] for way in ways]
            average = torch.stack([clip.text_meaning(text) for text in texts]).mean(dim=0)
            return normalize(average, dim=-1)

        names = [brand.name for brand in self.brands]
        others = [*read_names(), *OTHERS]
        self.meanings = torch.cat([meaning(names, LOGO_WAYS), meaning(others, OTHER_WAYS)])

    def find(self, image: np.ndarray, result: ShapeResult, has_words: bool) -> Logo | None:
        """The brand whose logo is on the object in an RGB picture. None if we are not sure.

        has_words: could the reader read something on it?
        """
        thing = locate(image, result.shape, self.outlines)
        if not shows_an_object(thing):
            return None
        view = center_square(image)
        if thing is not None:
            # locate() works on a small copy. We cut from the full picture, where a logo is sharp.
            zoom = view.shape[0] / SIDE
            left, top, right, bottom = thing.box
            room = ROOM * max(right - left, bottom - top)
            x1, y1 = (max(0, int((side - room) * zoom)) for side in (left, top))
            x2, y2 = (int((side + room) * zoom) for side in (right, bottom))
            view = view[y1:y2, x1:x2]
        logo = self.best_logo(view)
        return logo if logo.probability >= (SURE_WITH_WORDS if has_words else SURE_LOGO) else None

    def best_logo(self, picture: np.ndarray) -> Logo:
        """The brand that fits one of the pieces best, however badly."""
        pieces = torch.stack([prepare(piece) for piece in cut_pieces(picture)])
        seen = self.clip.picture_meaning(self.clip.look(pieces))
        shares = (SHARPNESS * seen @ self.meanings.T).softmax(dim=1)[:, : len(self.brands)]
        best = int(shares.amax(dim=0).argmax())
        return Logo(self.brands[best], float(shares[:, best].max()))


def logo_sentence(logo: Logo | None, words: str) -> str | None:
    """What to say about it, or None if there is none or if its name was just read aloud."""
    if logo is None or logo.brand.name.lower() in words.lower():
        return None
    return f"I think I see the logo of {logo.brand.name}."
