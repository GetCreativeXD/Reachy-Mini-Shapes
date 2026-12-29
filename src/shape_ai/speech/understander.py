"""Work out what a person wants, also when the words are new. A small network of our own.

    question --> CLIP's reader --> 512 numbers --> our network --> how likely is each intent?

CLIP learned what words mean from millions of texts, and we already have it for the descriptions.
It gives "Who makes this?" and "What company is it from?" similar numbers. Our network only has to
learn which numbers belong to which intent, so a few hundred examples are enough. This is transfer
learning, as in the sentence writer.

One of the answers is OTHER: talk that is not meant for the robot, such as a television.
"""

import logging
from pathlib import Path
import re

import torch
from torch import nn

from shape_ai.data.config import CLASS_NAMES
from shape_ai.describe.eyes import TEXT_WIDTH, Clip
from shape_ai.describe.pieces import WordCutter

from .commands import LOOK_WORDS, Command, Intent
from .wordings import OTHER, SHAPE_WORDS, simplify

logger = logging.getLogger(__name__)

ANSWERS = ("WHAT_SHAPE", "DESCRIBE", "FIND", "SIMILAR", "TELL_MORE", "HELP", "QUIT", OTHER)
SURE = 0.6  # below this, ask back
SURE_TO_QUIT = 0.8  # stopping by mistake is more annoying than asking back
YES_WORDS = {"yes", "yeah", "yep", "sure", "okay", "ok", "please", "correct", "right"}
MAX_PIECES = 60  # CLIP reads at most 77 pieces of words


class IntentNetwork(nn.Module):
    """Two layers. Dropout hides numbers at random while it learns, against learning by heart."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(TEXT_WIDTH, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, len(ANSWERS)),
        )

    def forward(self, meanings: torch.Tensor) -> torch.Tensor:
        # The 512 numbers are tiny, about 0.04 each. Larger ones are easier to learn from.
        return self.layers(meanings * 8)


def read_meanings(clip: Clip, cutter: WordCutter, sentences: list[str]) -> torch.Tensor:
    """CLIP's 512 numbers for every sentence."""
    pieces = [cutter.cut_text(simplify(sentence))[:MAX_PIECES] for sentence in sentences]
    groups = [clip.text_meaning(pieces[i : i + 256]) for i in range(0, len(pieces), 256)]
    return torch.cat(groups)


class Understander:
    def __init__(self, network: IntentNetwork, clip: Clip) -> None:
        self.network = network.eval()
        self.clip = clip
        self.cutter = WordCutter()
        self._offer: Command | None = None  # what it asked back, waiting for a "yes"

    @classmethod
    def load(cls, path: Path, clip: Clip) -> "Understander | None":
        if not path.exists():
            logger.warning(
                "I only understand fixed wordings, because %s is missing. "
                "Run: python scripts/train_understander.py", path.name
            )
            return None
        network = IntentNetwork()
        network.load_state_dict(torch.load(path, weights_only=True))
        return cls(network, clip)

    def understand(self, question: str) -> Command:
        """The command that is meant. When it is not sure, `guess` says what it could be."""
        offer, self._offer = self._offer, None
        if offer and is_yes(question):
            return offer
        command, sureness = self._best(question)
        if command is None:
            return Command(Intent.NOT_UNDERSTOOD)
        if sureness >= (SURE_TO_QUIT if command.intent is Intent.QUIT else SURE):
            return command
        # "Should I check for a certain shape?" makes no sense if we don't know which one.
        if command.intent is Intent.FIND and command.shape is None:
            command = Command(Intent.WHAT_SHAPE)
        self._offer = command
        return Command(Intent.NOT_UNDERSTOOD, guess=command.intent)

    def score(self, sentence: str, alone: bool = True) -> float:
        """How surely is this sentence for the robot? 0 means: it is other talk.

        alone  whether it was the only sentence. Otherwise "Stop." does not count.
        """
        if self._offer and is_yes(sentence):
            return 1.0
        command, sureness = self._best(sentence)
        if command is None or (command.intent is Intent.QUIT and not alone):
            return 0.0
        return sureness

    def _best(self, question: str) -> tuple[Command | None, float]:
        """The most likely command, or None for other talk, and how sure the network is."""
        if not simplify(question):
            return None, 1.0
        with torch.no_grad():
            meaning = read_meanings(self.clip, self.cutter, [question])
            chances = self.network(meaning).softmax(dim=1)[0]
        best = int(chances.argmax())
        if ANSWERS[best] == OTHER:
            return None, float(chances[best])
        return add_shape(Intent[ANSWERS[best]], question), float(chances[best])


def is_yes(sentence: str) -> bool:
    words = simplify(sentence).split()
    return bool(words) and words[0] in YES_WORDS and len(words) <= 3


def add_shape(intent: Intent, question: str) -> Command:
    """The network knows that you look for a shape. Which one is simply one of the words."""
    words = simplify(question).split()
    names = [SHAPE_WORDS.get(word, word.removesuffix("s")) for word in words]
    shapes = set(names) & set(CLASS_NAMES)
    if intent is Intent.WHAT_SHAPE and len(shapes) == 1 and "shape" not in words:
        return Command(Intent.FIND, shapes.pop())
    if intent is not Intent.FIND:
        return Command(intent)
    if len(shapes) == 1:
        return Command(Intent.FIND, shapes.pop())
    # Two shapes, "a square or a rectangle?", or none at all: say which one it is. Only after
    # "find a star" do we know that it is a shape we cannot find.
    if shapes or not (LOOK_WORDS & set(words) or re.search(r"\ba \w+$", " ".join(words))):
        return Command(Intent.WHAT_SHAPE)
    return Command(Intent.FIND, None)
