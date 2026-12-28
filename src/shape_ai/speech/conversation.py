"""One question in, one answer out: joins the commands, the app, the replies and the voice."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from shape_ai.app.pipeline import ShapeApp
from shape_ai.app.result import ShapeResult
from shape_ai.describe.names import Guess
from shape_ai.lookup.answers import NO_NAMES, SWITCHED_OFF, FactSource, tell_more
from shape_ai.search.store import Match

from .commands import Intent, parse
from .replies import fixed_reply, picture_reply
from .speaker import Speaker


@dataclass(frozen=True)
class Answer:
    text: str
    examples: tuple[Match, ...] = ()  # only after "Search for similar examples"
    link: str = ""  # only after "Tell me more about it": where to read on
    finished: bool = False  # True after "quit"


class PictureDescriber(Protocol):
    """Describes a picture in depth. Real one: shape_ai.describe.describer.Describer."""

    def describe(self, image: np.ndarray, result: ShapeResult) -> str: ...
    def guess_names(self, image: np.ndarray, result: ShapeResult) -> list[Guess]: ...


class Conversation:
    def __init__(
        self,
        app: ShapeApp,
        speaker: Speaker,
        describer: PictureDescriber | None = None,  # None: the short, fixed description
        facts: FactSource | None = None,  # None: never look anything up online
    ) -> None:
        self.app = app
        self.speaker = speaker
        self.describer = describer
        self.facts = facts

    def ask(self, question: str, image: np.ndarray, picture: str = "picture") -> Answer:
        """Answer a question about an RGB image, and start saying the answer."""
        command = parse(question)
        text = fixed_reply(command)
        examples: tuple[Match, ...] = ()
        link = ""
        if text is None:  # only now is the slower work of the model needed
            result = self.app.recognize(image, picture)
            if command.intent is Intent.DESCRIBE and self.describer:
                text = self.describer.describe(image, result)
            elif command.intent is Intent.TELL_MORE:
                text, link = self._tell_more(image, result)
            else:
                text = picture_reply(command, result)
            if command.intent is Intent.SIMILAR:
                examples = result.similar_examples
        self.speaker.say(text)
        return Answer(text, examples, link, finished=command.intent is Intent.QUIT)

    def _tell_more(self, image: np.ndarray, result: ShapeResult) -> tuple[str, str]:
        """Name the object on this computer. Only that name goes to the internet."""
        if self.facts is None:
            return SWITCHED_OFF, ""
        if self.describer is None:
            return NO_NAMES, ""
        return tell_more(self.describer.guess_names(image, result), self.facts)
