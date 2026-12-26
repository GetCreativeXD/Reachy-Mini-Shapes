"""Measure a trained network on images it has never seen."""

from dataclasses import dataclass

import torch

from shape_ai.data.config import CLASS_NAMES

from .dataset import ShapeDataset
from .network import ShapeCNN


@dataclass(frozen=True)
class Mistake:
    file: str
    truth: str
    guess: str
    confidence: float


@dataclass(frozen=True)
class Evaluation:
    image_count: int
    accuracy: float  # share correct when the network must always answer
    confusion: list[list[int]]  # rows = truth, columns = guess, in CLASS_NAMES order
    recall: dict[str, float]  # of all real circles, how many were called circle?
    precision: dict[str, float]  # of everything called circle, how much really was?
    f1: dict[str, float]  # one number that is high only if both of those are high
    threshold: float
    answered: int  # images at or above the confidence threshold
    answered_accuracy: float | None  # share correct among those
    mistakes: list[Mistake]
    confidences: list[float]  # one per image, in the dataset's order


@torch.no_grad()
def evaluate(model: ShapeCNN, dataset: ShapeDataset, threshold: float) -> Evaluation:
    model.eval()
    probabilities = torch.cat([model(b) for b in dataset.images.split(128)]).softmax(dim=1)
    confidence, guesses = probabilities.max(dim=1)
    correct = guesses == dataset.labels

    size = len(CLASS_NAMES)
    confusion = torch.zeros(size, size, dtype=torch.int64)
    for truth, guess in zip(dataset.labels, guesses):
        confusion[truth, guess] += 1
    hits = confusion.diag()

    recall = _divide(hits, confusion.sum(dim=1))
    precision = _divide(hits, confusion.sum(dim=0))
    f1 = _divide(2 * precision * recall, precision + recall)

    answered = confidence >= threshold
    return Evaluation(
        image_count=len(dataset),
        accuracy=float(correct.float().mean()),
        confusion=confusion.tolist(),
        recall=_by_class(recall),
        precision=_by_class(precision),
        f1=_by_class(f1),
        threshold=threshold,
        answered=int(answered.sum()),
        answered_accuracy=(
            float(correct[answered].float().mean()) if answered.any() else None
        ),
        confidences=confidence.tolist(),
        mistakes=[
            Mistake(
                file=f"{CLASS_NAMES[dataset.labels[i]]}/{dataset.paths[i].name}",
                truth=CLASS_NAMES[dataset.labels[i]],
                guess=CLASS_NAMES[guesses[i]],
                confidence=round(float(confidence[i]), 4),
            )
            for i in torch.nonzero(~correct).flatten().tolist()
        ],
    )


def _divide(top: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
    """Divide, giving 0 instead of an error when a class was never seen or guessed."""
    return torch.where(bottom > 0, top / bottom, 0.0)


def _by_class(values: torch.Tensor) -> dict[str, float]:
    return dict(zip(CLASS_NAMES, values.tolist()))
