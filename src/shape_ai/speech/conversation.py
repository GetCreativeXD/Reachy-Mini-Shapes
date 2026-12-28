"""One question in, one answer out: joins the commands, the app, the replies and the voice."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from shape_ai.app.pipeline import ShapeApp
from shape_ai.app.result import ShapeResult
from shape_ai.search.store import Match

from .commands import Intent, parse
from .replies import fixed_reply, picture_reply
from .speaker import Speaker


@dataclass(frozen=True)
class Answer:
    text: str
    examples: tuple[Match, ...] = ()  # only after "Search for similar examples"
    finished: bool = False  # True after "quit"


class PictureDescriber(Protocol):
    """Describes a picture in depth. Real one: shape_ai.describe.describer.Describer."""

    def describe(self, image: np.ndarray, result: ShapeResult) -> str: ...


class Conversation:
    def __init__(
        self,
        app: ShapeApp,
        speaker: Speaker,
        describer: PictureDescriber | None = None,  # None: the short, fixed description
    ) -> None:
        self.app = app
        self.speaker = speaker
        self.describer = describer

    def ask(self, question: str, image: np.ndarray, picture: str = "picture") -> Answer:
        """Answer a question about an RGB image, and start saying the answer."""
        command = parse(question)
        text = fixed_reply(command)
        examples: tuple[Match, ...] = ()
        if text is None:  # only now is the slower work of the model needed
            result = self.app.recognize(image, picture)
            if command.intent is Intent.DESCRIBE and self.describer:
                text = self.describer.describe(image, result)
            else:
                text = picture_reply(command, result)
            if command.intent is Intent.SIMILAR:
                examples = result.similar_examples
        self.speaker.say(text)
        return Answer(text, examples, finished=command.intent is Intent.QUIT)
