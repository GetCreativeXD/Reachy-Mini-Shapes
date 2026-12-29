"""One question in, one answer out: joins the commands, the app, the replies and the voice."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from shape_ai.app.pipeline import ShapeApp
from shape_ai.app.result import ShapeResult
from shape_ai.describe.describer import Description
from shape_ai.describe.names import Guess
from shape_ai.logo.finder import Logo, logo_sentence
from shape_ai.lookup.answers import NO_NAMES, SWITCHED_OFF, FactSource, tell_exactly
from shape_ai.reading.object_text import words_sentence
from shape_ai.reading.text_reader import Line
from shape_ai.search.store import Match

from .commands import Command, Intent, parse
from .replies import fixed_reply, picture_reply
from .speaker import Speaker


@dataclass(frozen=True)
class Answer:
    text: str
    examples: tuple[Match, ...] = ()  # stored pictures that look like this one
    link: str = ""  # only after "Tell me more about it": where to read on
    finished: bool = False  # True after "quit"


class PictureDescriber(Protocol):
    """Describes a picture in depth. Real one: shape_ai.describe.describer.Describer."""

    def describe(self, image: np.ndarray, result: ShapeResult) -> Description: ...
    def guess_names(self, image: np.ndarray, result: ShapeResult) -> list[Guess]: ...


class WordReader(Protocol):
    """Reads what is written on the object. Real one: shape_ai.reading.object_text.ObjectReader."""

    def read(self, image: np.ndarray, shape: str | None) -> list[Line]: ...


class BrandFinder(Protocol):
    """Recognizes a logo on the object. Real one: shape_ai.logo.finder.LogoFinder."""

    def find(self, image: np.ndarray, result: ShapeResult, has_words: bool) -> Logo | None: ...


class Conversation:
    def __init__(
        self,
        app: ShapeApp,
        speaker: Speaker,
        describer: PictureDescriber | None = None,  # None: the short, fixed description
        facts: FactSource | None = None,  # None: never look anything up online
        reader: WordReader | None = None,  # None: don't read the words on the object
        logos: BrandFinder | None = None,  # None: don't look for logos
        understand: Callable[[str], Command] = parse,  # or Understander.understand
    ) -> None:
        self.app = app
        self.speaker = speaker
        self.describer = describer
        self.facts = facts
        self.reader = reader
        self.logos = logos
        self.understand = understand

    def ask(self, question: str, image: np.ndarray, picture: str = "picture") -> Answer:
        """Answer a question about an RGB image, and start saying the answer."""
        command = self.understand(question)
        text = fixed_reply(command)
        examples: tuple[Match, ...] = ()
        link = ""
        if text is None:  # only now is the slower work of the model needed
            result = self.app.recognize(image, picture)
            if command.intent in (Intent.DESCRIBE, Intent.SIMILAR) and self.describer:
                # One answer for both: the description contains the similar photos.
                description = self.describer.describe(image, result)
                text, examples = description.text, description.examples
                # The words and the logo come first: they say best which one it is.
                words = words_sentence(self._read(image, result)) or ""
                logo = logo_sentence(self._find_logo(image, result, bool(words)), words)
                text = " ".join(filter(None, [words, logo, text]))
            elif command.intent is Intent.TELL_MORE:
                text, link = self._tell_more(image, result)
            else:
                text = picture_reply(command, result)
                if command.intent is Intent.SIMILAR:
                    examples = result.similar_examples
        self.speaker.say(text)
        return Answer(text, examples, link, finished=command.intent is Intent.QUIT)

    def _tell_more(self, image: np.ndarray, result: ShapeResult) -> tuple[str, str]:
        """Name the object, read the words and find a logo on it, on this computer.

        Only names, or a few of the largest words, go to the internet. Never the picture.
        """
        if self.facts is None:
            return SWITCHED_OFF, ""
        if self.describer is None:
            return NO_NAMES, ""
        guesses = self.describer.guess_names(image, result)
        lines = self._read(image, result)
        logo = self._find_logo(image, result, bool(words_sentence(lines)))
        return tell_exactly(guesses, lines, self.facts, logo)

    def _read(self, image: np.ndarray, result: ShapeResult) -> list[Line]:
        return self.reader.read(image, result.shape) if self.reader else []

    def _find_logo(self, image: np.ndarray, result: ShapeResult, has_words: bool) -> Logo | None:
        return self.logos.find(image, result, has_words) if self.logos else None
