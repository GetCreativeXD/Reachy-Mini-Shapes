"""Clean the training sentences, and turn words into numbers.

COCO is a public set of 118,000 photos. For each one, five people wrote what they saw.
"""

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path
import re

# The first three "words" are signals, not words.
FILLER, START, END = 0, 1, 2
SIGNALS = ["<filler>", "<start>", "<end>"]

MIN_USES = 5  # rarer words are left out: nobody can learn a word from two examples
MAX_WORDS = 14  # longer sentences are rare, and tiring to listen to

# The robot cannot know if somebody is a man or a woman, so it never learns to guess.
NEUTRAL = {
    **dict.fromkeys("man woman boy girl guy lady gentleman male female".split(), "person"),
    **dict.fromkeys("men women boys girls guys ladies males females".split(), "people"),
    **dict.fromkeys("his her".split(), "their"),
    **dict.fromkeys("he she him himself herself hers".split(), "they"),
}


def clean(sentence: str) -> list[str]:
    """"A man's red Hat." becomes ["a", "person", "s", "red", "hat"]."""
    words = [NEUTRAL.get(word, word) for word in re.findall(r"[a-z]+", sentence.lower())]
    # "A young male person" would now be "a young person person".
    return [word for word, before in zip(words, [None, *words]) if word != before]


def read_captions(file: Path) -> dict[int, list[list[str]]]:
    """The cleaned sentences for each picture number, from COCO's captions_*.json."""
    sentences: dict[int, list[list[str]]] = {}
    for entry in json.loads(file.read_text())["annotations"]:
        words = clean(entry["caption"])
        if "they" not in words:  # "holding a cup in front of they" would teach bad grammar
            sentences.setdefault(entry["image_id"], []).append(words)
    return sentences


def choose_words(sentences: Iterable[list[str]]) -> list[str]:
    """The words the writer learns, the most used first. A word's place is its number."""
    uses = Counter(word for sentence in sentences for word in sentence)
    return SIGNALS + [word for word, count in uses.most_common() if count >= MIN_USES]


def to_numbers(sentence: list[str], number: dict[str, int]) -> list[int] | None:
    """Word numbers between START and END. None if a word is unknown, or it is too long."""
    if len(sentence) > MAX_WORDS or any(word not in number for word in sentence):
        return None
    return [START, *(number[word] for word in sentence), END]
