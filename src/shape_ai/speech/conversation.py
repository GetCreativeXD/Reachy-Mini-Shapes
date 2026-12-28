"""One question in, one answer out: joins the commands, the app, the replies and the voice."""

from dataclasses import dataclass

import numpy as np

from shape_ai.app.pipeline import ShapeApp
from shape_ai.search.store import Match

from .commands import Intent, parse
from .replies import fixed_reply, picture_reply
from .speaker import Speaker


@dataclass(frozen=True)
class Answer:
    text: str
    examples: tuple[Match, ...] = ()  # only after "Search for similar examples"
    finished: bool = False  # True after "quit"


class Conversation:
    def __init__(self, app: ShapeApp, speaker: Speaker) -> None:
        self.app = app
        self.speaker = speaker

    def ask(self, question: str, image: np.ndarray, picture: str = "picture") -> Answer:
        """Answer a question about an RGB image, and start saying the answer."""
        command = parse(question)
        text = fixed_reply(command)
        examples: tuple[Match, ...] = ()
        if text is None:  # only now is the slower work of the model needed
            result = self.app.recognize(image, picture)
            text = picture_reply(command, result)
            if command.intent is Intent.SIMILAR:
                examples = result.similar_examples
        self.speaker.say(text)
        return Answer(text, examples, finished=command.intent is Intent.QUIT)
