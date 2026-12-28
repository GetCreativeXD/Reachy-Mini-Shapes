"""Say what an object is by looking for similar photos, as a part of "Describe the object".

The store from step 06 is used again, with one change. There, the numbers for a picture come
from our ShapeCNN, so a coin is close to a plate: both are round. Here they come from CLIP's
eyes, so a mug is close to other mugs, whatever their color. The stored photos were named by
people. We look at the most similar ones, and let them vote.

This method is called k-nearest neighbors. It needs no training: to teach it something new,
we only add photos.

CLIP's own guess (names.py) comes first, because it knows many things that no stored photo
shows. The photos may only move votes between the things they do show. Without that rule, a
stapler would lose votes to every pencil case, only because no stapler was stored.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from shape_ai.search.store import EmbeddingStore, Match

from .clip_file import FINGERPRINT
from .names import Guess

PHOTO_KIND = "open-images"  # marks the photos of this store
VOTERS = 15  # how many similar photos vote
SHOWN = 5  # how many of them are shown
TEMPERATURE = 0.02  # small: the closest photos count much more than the others
PHOTO_WEIGHT = 0.6  # the photos' share of those votes; the rest is CLIP's own guess


@dataclass(frozen=True)
class SimilarObjects:
    guesses: list[Guess]  # what it could be, the most likely first
    matches: tuple[Match, ...]  # the most similar photos, the best first


class ObjectSearch:
    def __init__(self, store: EmbeddingStore) -> None:
        self.store = store
        self.known = {example.label for example in store.examples}

    @classmethod
    def load(cls, folder: Path) -> Self:
        return cls(EmbeddingStore.load(folder, FINGERPRINT))

    def find(self, meaning: np.ndarray, own_guesses: Sequence[Guess]) -> SimilarObjects:
        """meaning: the 512 numbers of the object. own_guesses: from NameGuesser."""
        matches = self.store.search(meaning / np.linalg.norm(meaning), VOTERS)
        best = matches[0].similarity
        strength = [np.exp((match.similarity - best) / TEMPERATURE) for match in matches]
        votes = {guess.name: guess.probability for guess in own_guesses}
        in_play = sum(votes.get(name, 0.0) for name in self.known)
        for name in self.known:
            votes[name] = (1 - PHOTO_WEIGHT) * votes.get(name, 0.0)
        for match, vote in zip(matches, strength):
            votes[match.example.label] += PHOTO_WEIGHT * in_play * float(vote) / sum(strength)
        guesses = sorted(
            (Guess(name, share) for name, share in votes.items()),
            key=lambda guess: guess.probability, reverse=True,
        )
        return SimilarObjects(guesses, tuple(matches[:SHOWN]))
