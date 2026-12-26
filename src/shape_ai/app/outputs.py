"""Ways to give a result to people or to other programs."""

import json

from .result import ShapeResult


class ConsoleOutput:
    """Print the result as text to read."""

    def show(self, result: ShapeResult) -> None:
        print(result.picture)
        print(f"  {result.message}")
        # When the CNN is not sure, say what the number belongs to.
        if result.shape is None:
            print(f"  Best guess: {result.best_guess}, {result.confidence:.1%}")
        else:
            print(f"  Confidence: {result.confidence:.1%}")
        if result.similar_examples:
            print("  Similar examples:")
        for match in result.similar_examples:
            kind = match.example.kind.replace("_", " ")
            print(f"    {match.similarity:.3f}  {kind:20} {match.example.path}")


class JsonOutput:
    """Print one line of JSON per picture, for other programs to read."""

    def show(self, result: ShapeResult) -> None:
        print(json.dumps(result.to_dict()))
