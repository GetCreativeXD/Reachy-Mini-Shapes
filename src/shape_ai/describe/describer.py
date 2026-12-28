"""Describe a picture in depth: join the measured facts, the name and our own writer.

    ShapeCNN    -> the shape                     (already in the ShapeResult)
    locate.py   -> where the thing is
    measure.py  -> colors, size, place, tilt     facts
    prints.py   -> "flamingos"                   a guess, with CLIP
    names.py    -> "a mug"                       a guess, with CLIP
    object_search.py -> similar photos           they vote on that guess
    writer.py   -> "a person holding a mug"      a guess, with our own trained network
    wording.py  -> the sentences
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random
import zlib

import numpy as np
import torch

from shape_ai.app.result import ShapeResult
from shape_ai.data.preprocess import center_square
from shape_ai.model.outline_finder import OutlineFinder, shrink_view
from shape_ai.search.store import Match

from . import wording
from .eyes import Clip, load_clip, prepare
from .locate import Thing, locate
from .measure import COLORS, Facts, measure
from .names import Guess, NameGuesser, read_names
from .object_search import ObjectSearch
from .pieces import WordCutter
from .prints import PrintGuesser
from .writer import Author

COLOR_WORDS = {word for name in COLORS for word in name.split()} - {"light"} | {"grey", "tan"}
SHAPE_WORDS = {
    "circle": "circle", "circular": "circle", "round": "circle", "triangle": "triangle",
    "triangular": "triangle", "square": "square", "rectangle": "rectangle",
    "rectangular": "rectangle",
}
# These words are in the name list, but do not name a thing by themselves.
NOT_THINGS = set(
    "a an of s with piece slice roll pair hair paper plastic metal wooden light gift wall "
    "writing picture photo".split()
)
SMALL_WORDS = set("in on of with up to and at from by its their it that is".split())
# Room around the object, as a share of its size.
INSIDE = -0.1  # a view of the thing without its edges, to see what is printed on it
CLOSE = (0.05, 0.15)  # two close views to name it
WIDE = 0.5  # one wider view to write about
PRINT_BONUS = 0.02  # so much is the score of a sentence with a print raised, see pick_sentence
POSSIBLE = 0.03  # a name with a lower probability is as good as ruled out


@dataclass(frozen=True)
class Description:
    text: str
    examples: tuple[Match, ...] = ()  # the stored photos that look most like the object


class Describer:
    def __init__(
        self,
        clip: Clip,
        names: NameGuesser,
        author: Author,
        outlines: OutlineFinder | None,
        search: ObjectSearch | None = None,  # None: CLIP names the object alone
        prints: PrintGuesser | None = None,  # None: never say what is printed on it
    ) -> None:
        self.clip = clip
        self.names = names
        self.author = author
        self.outlines = outlines
        self.search = search
        self.prints = prints

    @classmethod
    def load(
        cls, clip_file: Path, writer_file: Path, outline_file: Path, photo_store: Path
    ) -> "Describer":
        if not writer_file.exists():  # checked first, before the large download of CLIP
            raise FileNotFoundError(f"no trained writer at {writer_file}")
        clip, cutter = load_clip(clip_file), WordCutter()
        return cls(
            clip,
            NameGuesser(clip, cutter, read_names()),
            Author.load(writer_file, clip, cutter),
            OutlineFinder(outline_file) if outline_file.exists() else None,
            ObjectSearch.load(photo_store) if photo_store.exists() else None,
            PrintGuesser(clip, cutter),
        )

    def describe(self, image: np.ndarray, result: ShapeResult) -> Description:
        """The answer to "Describe the object". result.shape is never changed here."""
        thing = locate(image, result.shape, self.outlines)
        facts = measure(thing) if thing else None
        views = look_at(image, thing)
        seen = self.clip.look(torch.stack([prepare(view) for view in views]))

        # A number made from the picture picks the words. Same picture, same description.
        seed = zlib.crc32(shrink_view(image).tobytes())
        words = Random(seed)
        is_drawing = thing is not None and thing.is_drawing
        is_photo = shows_an_object(thing)
        sentences = [wording.shape_sentence(result, is_drawing, words)]
        guesses, matches = self._recognize(seen[1:3]) if is_photo else ([], ())
        sentences.append(wording.name_sentence(guesses, words))
        sentences.append(wording.similar_sentence(matches, guesses, words))
        if facts:
            if not is_drawing:  # thin pen lines have too few pixels for a sure color
                sentences.append(wording.surface_sentence(facts, words))
            sentences.append(wording.size_sentence(facts, words))
            sentences.append(wording.pose_sentence(result.shape, facts, words))
        if is_photo:
            is_plain = facts is not None and facts.is_plain
            print_ = self.prints.guess(seen[:2]) if self.prints and not is_plain else None
            drafts = [
                (tidy(draft, result.shape, facts), score)
                for draft, score in self.author.sentences(seen[-1:], seed)
            ]
            drafts = [
                (draft, score) for draft, score in drafts
                if fits_the_facts(draft, result.shape, facts)
                and (thing is None or fits_the_guesses(draft, guesses))
            ]
            if drafts:
                best = pick_sentence(drafts, print_)
                sentences.append(
                    wording.own_sentence(name_the_print(best, print_, is_plain), words)
                )
        sentences.append(wording.certainty_sentence(result, words))
        return Description(" ".join(filter(None, sentences)), matches)

    def guess_names(self, image: np.ndarray, result: ShapeResult) -> list[Guess]:
        """What the object could be, the most likely first. Empty for a drawing or a flat shape."""
        thing = locate(image, result.shape, self.outlines)
        if not shows_an_object(thing):
            return []
        views = look_at(image, thing)[1:3]
        seen = self.clip.look(torch.stack([prepare(view) for view in views]))
        return self._recognize(seen)[0]

    def _recognize(self, seen: torch.Tensor) -> tuple[list[Guess], tuple[Match, ...]]:
        """CLIP names the object, and similar photos vote on it. seen: close views of it."""
        guesses = self.names.guess(seen)
        if self.search is None:
            return guesses, ()
        found = self.search.find(self.clip.picture_meaning(seen).mean(dim=0).numpy(), guesses)
        return found.guesses, found.matches


def shows_an_object(thing: Thing | None) -> bool:
    """False for a pen drawing and for a flat, computer-made shape. If in doubt, True."""
    return thing is None or not (thing.is_drawing or thing.is_flat_picture)


def look_at(image: np.ndarray, thing: Thing | None) -> Sequence[np.ndarray]:
    """What is inside its edges, two close views to name it, and a wider one to write about."""
    if thing is None:
        middle = center_square(image)
        return [middle] * 4
    return [thing.close_up(room) for room in (INSIDE, *CLOSE, WIDE)]


def tidy(sentence: str, shape: str | None, facts: Facts | None) -> str:
    """Leave out colors and shapes that we did not measure: "a red cup" becomes "a cup".

    Only in front of another word: in "a person holding an orange", the orange is the thing.
    """
    measured = {word for name, _ in facts.colors for word in name.split()} if facts else set()
    kept = []
    words = sentence.split()
    for word, following in zip(words, [*words[1:], "of"]):
        is_wrong = (word in COLOR_WORDS and word not in measured) or (
            word in SHAPE_WORDS and SHAPE_WORDS[word] != shape
        )
        if is_wrong and following not in SMALL_WORDS:
            continue
        if kept and kept[-1] in ("a", "an") and word not in ("a", "an"):
            kept[-1] = "an" if word[0] in "aeiou" else "a"
        kept.append(word)
    return " ".join(kept)


def pick_sentence(drafts: Sequence[tuple[str, float]], print_: Guess | None) -> str:
    """The draft with the best score. If a print is clear, a draft that has one gets a bonus."""

    def worth(draft: tuple[str, float]) -> float:
        sentence, score = draft
        return score + (PRINT_BONUS if print_ and has_print(sentence) else 0)

    return max(drafts, key=worth)[0]


def has_print(sentence: str) -> bool:
    """"a person holding a cup with a dog on it" has one. Sometimes the last word is missing."""
    start, _, details = sentence.partition(" with ")
    return "holding" in start and details.endswith((" on it", " on"))


def name_the_print(sentence: str, print_: Guess | None, is_plain: bool) -> str:
    """"... a cup with a boat on it" becomes "... a cup with what looks like flamingos on it".

    A print is small, so our writer often sees that there is one, but not what it shows. That
    is what prints.py is for. And if we measured one plain color, there is no print at all.
    """
    start, middle, _ = sentence.partition(" with ")
    if not has_print(sentence):
        return sentence
    if is_plain:
        return start
    seen = f"what looks like {print_.name}" if print_ else "a picture"
    return f"{start}{middle}{seen} on it"


def fits_the_facts(sentence: str, shape: str | None, facts: Facts | None) -> bool:
    """Is it free of colors and shapes that we did not measure, and of clumsy repetition?"""
    words = set(sentence.split())
    long_words = [word for word in sentence.split() if len(word) > 3 and word != "with"]
    if len(long_words) > len(set(long_words)):  # "a picture of a picture"
        return False
    measured = {word for name, _ in facts.colors for word in name.split()} if facts else set()
    if (words & COLOR_WORDS) - measured:
        return False
    return all(SHAPE_WORDS[word] == shape for word in words & SHAPE_WORDS.keys())


def fits_the_guesses(sentence: str, guesses: Sequence[Guess]) -> bool:
    """Is it free of things that CLIP has just ruled out?

    The writer knows only what is common in its training photos, so it calls a coaster a cup
    and a game disc a frisbee. CLIP knows more things, so its opinion counts more.
    """
    known = {word for guess in guesses for word in guess.name.split()} - NOT_THINGS
    possible = {
        word for guess in guesses if guess.probability >= POSSIBLE for word in guess.name.split()
    }
    # What is printed on the thing is another matter: a cup can have a dog on it.
    held, _, _ = sentence.partition(" with ")
    return not (set(held.split()) & known) - possible
