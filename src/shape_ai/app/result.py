"""The answer for one picture, in one fixed form that every output understands."""

from dataclasses import asdict, dataclass

from shape_ai.search.store import Match


@dataclass(frozen=True)
class ShapeResult:
    picture: str  # where the picture came from, such as a file path or "webcam 0"
    shape: str | None  # the CNN's answer, or None when it is not sure
    best_guess: str  # what the CNN found most likely, even when it is not sure
    confidence: float  # the CNN's probability for best_guess, from 0 to 1
    similar_examples: tuple[Match, ...]  # from the vector search; extra information only
    message: str  # the sentence for people, now printed and later spoken

    def to_dict(self) -> dict:
        """Only simple types, ready for JSON. The numbers are rounded for reading."""
        return {
            "picture": self.picture,
            "shape": self.shape,
            "best_guess": self.best_guess,
            "confidence": round(self.confidence, 4),
            "similar_examples": [
                {**asdict(match.example), "similarity": round(match.similarity, 4)}
                for match in self.similar_examples
            ],
            "message": self.message,
        }
