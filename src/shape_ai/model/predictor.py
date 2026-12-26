"""Classify one image with a trained checkpoint. Later stages should use this class."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from shape_ai.data.config import ANSWER_NAMES, UNKNOWN_NAME
from shape_ai.data.preprocess import to_model_input

from .checkpoint import load_checkpoint

# A starting guess, not a proven value. Raise it for fewer wrong answers and
# more "I'm not sure"; lower it for the opposite.
DEFAULT_THRESHOLD = 0.80


@dataclass(frozen=True)
class Prediction:
    """The network's answer. `label` is None when the reply is "not sure"."""

    label: str | None
    best_guess: str
    confidence: float
    probabilities: dict[str, float]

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

    def predict(self, image: np.ndarray) -> Prediction:
        """Classify an RGB uint8 image of shape (height, width, 3)."""
        batch = torch.from_numpy(to_model_input(image)).unsqueeze(0)  # a batch of one
        with torch.no_grad():
            probabilities = self.model(batch).softmax(dim=1)[0]
        return decide(probabilities, self.threshold)


def decide(probabilities: torch.Tensor, threshold: float) -> Prediction:
    """Turn the five probabilities into an answer, or into "not sure".

    There are two reasons to be unsure: "unknown" is the most likely answer, or no
    answer is likely enough.

    Only the CNN's own probabilities are used. Similarity search, when it is
    added, may explain an answer but must never pick the class.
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
