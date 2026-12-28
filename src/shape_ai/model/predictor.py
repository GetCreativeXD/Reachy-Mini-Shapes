"""Classify one image with a trained checkpoint. Later stages should use this class."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from shape_ai.data.config import ANSWER_NAMES, UNKNOWN_NAME
from shape_ai.data.preprocess import center_square, to_model_input

from .checkpoint import load_checkpoint
from .drawing_finder import copy_largest_drawing
from .outline_finder import OutlineFinder

# The networks for held objects lie next to the shape model, and are used when the file is there.
OUTLINE_FILE = "outline_finder.pt"

# A starting guess, not a proven value. Raise it for fewer wrong answers and
# more "I'm not sure"; lower it for the opposite.
DEFAULT_THRESHOLD = 0.80

# When it is not sure, it looks closer: at the middle square of the picture, and then at
# the middle 75% and 55% of that square. A small drawing then fills more of the view.
CLOSER_LOOKS: tuple[float, ...] = (1.0, 0.75, 0.55)

# Square or rectangle? A print, or a hand next to the object, can fool the network that sees
# the whole picture. If the outline says the other one of the two, is at least this
# sure, and is surer than that network, it wins.
OUTLINE_WINS = 0.90
SQUARE_OR_RECTANGLE = ("square", "rectangle")


@dataclass(frozen=True)
class Prediction:
    """The network's answer. `label` is None when the reply is "not sure"."""

    label: str | None
    best_guess: str
    confidence: float
    probabilities: dict[str, float]
    # The part of the picture behind this answer, if it is not the whole picture.
    view: np.ndarray | None = field(default=None, repr=False, compare=False)

    def sentence(self) -> str:
        """A fixed reply, with no language model involved."""
        if self.label is None:
            return "I'm not sure."
        return f"I see a {self.label}. I am {self.confidence:.0%} confident."


class ShapePredictor:
    """Load a checkpoint once, then classify as many images as you like."""

    def __init__(self, checkpoint_path: Path, threshold: float = DEFAULT_THRESHOLD) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.model, _ = load_checkpoint(checkpoint_path)
        self.threshold = threshold
        outline_path = checkpoint_path.with_name(OUTLINE_FILE)
        self.outlines = OutlineFinder(outline_path) if outline_path.exists() else None

    def predict(self, image: np.ndarray) -> Prediction:
        """Classify an RGB uint8 image of shape (height, width, 3).

        It looks up to six times, and the first sure answer counts:

        1. At a clean copy of the largest pen drawing, if there is one anywhere in the
           picture. This look only counts when it names a shape: the "drawing" may be a
           crease in a hand.
        2. At the whole picture. "Unknown" counts as a sure answer from here on.
        3. At the middle of the picture, closer and closer.
        4. At the outline of the object that is held up, see outline_finder.py. Like the
           first look, it only counts when it names a shape.
           It can also correct a square to a rectangle, or the other way round.

        Every extra look is one more chance to be wrong, so looks at a part of the picture
        must be surer: 90% when the threshold is 80%. If no look is sure enough, the
        answer about the whole picture stays.
        """
        closer_threshold = (1 + self.threshold) / 2
        copy = copy_largest_drawing(image)
        if copy is not None:
            drawing = self._look(copy, closer_threshold)
            if drawing.label is not None:
                return replace(drawing, view=copy)

        answer = self._look_at_picture(image, closer_threshold)
        if self.outlines is None or answer.label not in (None, *SQUARE_OR_RECTANGLE):
            return answer
        found = self.outlines.predict(image, has_drawing=copy is not None)
        if found is None:
            return answer
        probabilities, silhouette = found
        needed = self.threshold if answer.label is None else max(OUTLINE_WINS, answer.confidence)
        held = decide(probabilities, needed)
        if held.label is None or held.label == answer.label:
            return answer
        if answer.label is None or held.label in SQUARE_OR_RECTANGLE:
            return replace(held, view=silhouette)
        return answer

    def _look_at_picture(self, image: np.ndarray, closer_threshold: float) -> Prediction:
        """Looks 2 and 3: the whole picture, then its middle."""
        first = self._look(image, self.threshold)
        if first.confidence >= self.threshold:
            return first

        middle = center_square(image)
        for share in CLOSER_LOOKS:
            view = cut_middle(middle, share)
            closer = self._look(view, closer_threshold)
            if closer.confidence >= closer_threshold:
                return replace(closer, view=view)
        return first

    def _look(self, image: np.ndarray, threshold: float) -> Prediction:
        batch = torch.from_numpy(to_model_input(image)).unsqueeze(0)  # a batch of one
        with torch.no_grad():
            probabilities = self.model(batch).softmax(dim=1)[0]
        return decide(probabilities, threshold)


def cut_middle(square: np.ndarray, share: float) -> np.ndarray:
    """Keep only the middle of a square picture. share=0.75 keeps 75% of each side."""
    side = len(square)
    kept = max(1, round(side * share))
    start = (side - kept) // 2
    return square[start : start + kept, start : start + kept]


def decide(probabilities: torch.Tensor, threshold: float) -> Prediction:
    """Turn the five probabilities into an answer, or into "not sure".

    There are two reasons to be unsure: "unknown" is the most likely answer, or no
    answer is likely enough.

    Only our own networks' probabilities are used. Similarity search (shape_ai.search)
    may explain an answer but must never pick the class.
    """
    best = int(probabilities.argmax())
    confidence = float(probabilities[best])
    name = ANSWER_NAMES[best]
    return Prediction(
        label=name if confidence >= threshold and name != UNKNOWN_NAME else None,
        best_guess=name,
        confidence=confidence,
        probabilities={n: float(p) for n, p in zip(ANSWER_NAMES, probabilities)},
    )
