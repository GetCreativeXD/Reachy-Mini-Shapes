"""Guess what an object is, by comparing the picture with a list of names.

CLIP gives 512 numbers for a picture, and 512 for "a photo of a mug". If the two point in the
same direction, the text fits the picture. So we can recognize things without training on
them, only by writing their names in object_names.txt. This is called zero-shot recognition.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.functional import normalize

from .eyes import Clip
from .pieces import WordCutter

NAMES_FILE = Path(__file__).with_name("object_names.txt")

# The average of a few ways to say it is steadier than one sentence.
WAYS = ("a photo of {}", "a person holding {}", "a close up of {}")
SHARPNESS = 100  # how strongly CLIP's small differences count. CLIP learned this number


@dataclass(frozen=True)
class Guess:
    name: str
    probability: float  # compared with the other names in the list, not with everything


def read_names(file: Path = NAMES_FILE) -> list[str]:
    lines = (line.strip().lower() for line in file.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


class NameGuesser:
    def __init__(
        self, clip: Clip, cutter: WordCutter, names: list[str], ways: Sequence[str] = WAYS
    ) -> None:
        self.names = names
        self.clip = clip
        meanings = [
            clip.text_meaning([cutter.cut_text(way.format(name)) for name in names])
            for way in ways
        ]
        self.meanings = normalize(torch.stack(meanings).mean(dim=0), dim=-1)

    def guess(self, seen: torch.Tensor) -> list[Guess]:
        """All names, the most likely first. seen: Clip.look() of some views of one thing."""
        return self.guess_from_meaning(self.clip.picture_meaning(seen).mean(dim=0))

    def guess_from_meaning(self, meaning: torch.Tensor) -> list[Guess]:
        """The same for the 512 numbers that CLIP makes from those views."""
        shares = (SHARPNESS * self.meanings @ normalize(meaning, dim=-1)).softmax(dim=0).tolist()
        guesses = [Guess(name, share) for name, share in zip(self.names, shares)]
        return sorted(guesses, key=lambda guess: guess.probability, reverse=True)
