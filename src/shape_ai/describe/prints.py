"""Guess what is printed on a thing: flamingos on a cup, or a dog on a book.

This works like names.py: CLIP compares the picture with a list of texts. The list is made of
families, because CLIP often can't choose between "a bird" and "flamingos". The members of a
family share their votes. If one of them has most of the votes, its own name is said, and
otherwise the name of the family.

No training is needed. Add your own prints to FAMILIES.
"""

import torch

from .eyes import Clip
from .names import Guess, NameGuesser
from .pieces import WordCutter

WAYS = ("a thing with {} on it", "a picture of {}", "a cover with {} on it")
SURE_PRINT = 0.33  # a family with fewer votes is not mentioned
NO_PRINT = "no print"

# The name of each family, and its members. We say "a person" and guess no age or gender.
FAMILIES = {
    NO_PRINT: ["nothing", "a picture", "a hand"],
    "dogs": ["a dog", "dogs"],
    "cats": ["a cat", "cats"],
    "birds": ["a bird", "birds", "flamingos", "an owl", "a penguin"],
    "an animal": [
        "a horse", "a fish", "a dinosaur", "an elephant", "a bear", "a lion", "a butterfly",
        "a monkey", "an animal",
    ],
    "flowers or leaves": ["flowers", "a tree", "leaves"],
    "a landscape": ["a landscape", "mountains", "the sea", "the sky"],
    "buildings": ["a building", "a city", "a house", "a castle"],
    "a vehicle": ["a car", "a truck", "a train", "an airplane", "a motorcycle", "a boat"],
    "a person": ["a person", "people", "a face", "a woman", "a man", "a child"],
    "a character from a game or a story": [
        "a video game character", "a cartoon character", "a superhero", "a knight", "a robot",
        "a monster", "Mario", "Pokemon", "a ghost", "a soldier",
    ],
    "food": ["food", "fruit", "a pizza", "ice cream"],
    "a pattern": ["stripes", "dots", "stars", "a pattern"],
    "writing or a logo": ["a logo", "words", "letters", "numbers"],
    "a football player": ["a football player"],
    "a guitar": ["a guitar"],
    "a heart": ["a heart"],
    "a flag": ["a flag"],
    "a map": ["a map"],
    "a planet": ["a planet"],
}
ONLY_FAMILY = {"a person", "writing or a logo"}  # never say one member of these


class PrintGuesser:
    def __init__(self, clip: Clip, cutter: WordCutter) -> None:
        members = [member for family in FAMILIES.values() for member in family]
        self.guesser = NameGuesser(clip, cutter, members, WAYS)

    def guess(self, seen: torch.Tensor) -> Guess | None:
        """What is printed on it, or None if that is not clear. seen: close views of it."""
        votes = {guess.name: guess.probability for guess in self.guesser.guess(seen)}
        return choose_print(votes)


def choose_print(votes: dict[str, float]) -> Guess | None:
    shares = {
        family: sum(votes.get(member, 0.0) for member in members)
        for family, members in FAMILIES.items()
    }
    family = max(shares, key=shares.__getitem__)
    if family == NO_PRINT or shares[family] < SURE_PRINT:
        return None
    best = max(FAMILIES[family], key=lambda member: votes.get(member, 0.0))
    is_clear = votes[best] > 0.5 * shares[family] and family not in ONLY_FAMILY
    return Guess(best if is_clear else family, shares[family])
