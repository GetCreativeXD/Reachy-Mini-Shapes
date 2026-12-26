"""Put the CNN's answer and the similar examples side by side.

Rule for the whole project: the CNN's answer is never changed here. The examples can
only support it or raise a doubt, and then we show that doubt.
"""

from collections import Counter
from dataclasses import dataclass

from shape_ai.model.predictor import Prediction

from .store import Match


@dataclass(frozen=True)
class Evidence:
    prediction: Prediction  # exactly what the CNN said
    matches: list[Match]
    supporting: int  # how many matches have the label the CNN found most likely

    @property
    def agrees(self) -> bool:
        """Do more than half of the similar examples support the CNN?"""
        return self.supporting * 2 > len(self.matches)

    def sentence(self) -> str:
        """The CNN's reply first, then what the examples add."""
        found = Counter(match.example.label for match in self.matches)
        listed = ", ".join(f"{count} {label}" for label, count in found.most_common())
        verdict = "support" if self.agrees else "do not support"
        return (
            f"{self.prediction.sentence()}\n"
            f"Similar examples: {listed}. They {verdict} the model's best guess, "
            f"{self.prediction.best_guess}."
        )


def compare(prediction: Prediction, matches: list[Match]) -> Evidence:
    supporting = sum(match.example.label == prediction.best_guess for match in matches)
    return Evidence(prediction, matches, supporting)
