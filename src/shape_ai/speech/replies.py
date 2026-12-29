"""The fixed answers: the same question about the same result always gives the same words.

Every answer about the picture starts from ShapeResult, which the CNN has filled in. The
similar examples are only counted, and can never change which shape is named.
"""

from collections import Counter

from shape_ai.app.result import ShapeResult
from shape_ai.data.config import UNKNOWN_NAME

from .commands import Command, Intent

FACTS = {
    "circle": "A circle is round and has no corners.",
    "triangle": "A triangle has three straight sides and three corners.",
    "square": "A square has four equal sides and four right angles.",
    "rectangle": "This kind of rectangle has four right angles, and two sides are longer.",
}

HELP = (
    "I can answer four questions. What shape do you see? Describe the object. "
    "Tell me more about it. Find a triangle."
)
NOT_UNDERSTOOD = "I did not understand that. Ask for help to hear what you can ask."
# How to ask back when the network has an idea, but is not sure.
OFFERS = {
    Intent.WHAT_SHAPE: "name the shape",
    Intent.DESCRIBE: "describe the object",
    Intent.FIND: "check for a certain shape",
    Intent.SIMILAR: "show similar photos",
    Intent.TELL_MORE: "look up more about it",
    Intent.HELP: "explain what you can ask",
    Intent.QUIT: "stop the program",
}
GOODBYE = "Goodbye."


def fixed_reply(command: Command) -> str | None:
    """The answer to a command that needs no picture, or None if it does need one."""
    if command.guess:
        offer = OFFERS[command.guess]
        return f"I'm not sure what you mean. Should I {offer}? Say yes, or use other words."
    if command.intent is Intent.FIND and command.shape is None:
        return "I can only find circles, triangles, squares and rectangles."
    return {
        Intent.HELP: HELP,
        Intent.QUIT: GOODBYE,
        Intent.NOT_UNDERSTOOD: NOT_UNDERSTOOD,
    }.get(command.intent)


def picture_reply(command: Command, result: ShapeResult) -> str:
    """The answer to a command about the picture."""
    if command.intent is Intent.DESCRIBE:
        return describe(result)
    if command.intent is Intent.FIND:
        return find(command.shape, result)
    if command.intent is Intent.SIMILAR:
        return similar(result)
    return result.message


def describe(result: ShapeResult) -> str:
    """The short description. shape_ai.describe makes the long one."""
    # Rounded down, and never 100: a model can be wrong even when it is very sure.
    percent = min(99, int(result.confidence * 100))
    if result.shape is not None:
        return f"{result.message} {FACTS[result.shape]} I am {percent} percent sure."
    if result.best_guess == UNKNOWN_NAME:
        return f"{result.message} It is probably none of the four shapes I know."
    return (
        f"{result.message} My best guess is a {result.best_guess}, "
        f"but I am only {percent} percent sure."
    )


def find(shape: str | None, result: ShapeResult) -> str:
    if result.shape is None:
        return f"I'm not sure, so I can't say if it is a {shape}."
    if result.shape == shape:
        return f"Yes, I see a {shape}."
    return f"No, I see a {result.shape}, not a {shape}."


def similar(result: ShapeResult) -> str:
    """Only for talk.py --short. The long description has similar photos of its own."""
    matches = result.similar_examples
    if not matches:
        return "I have no stored pictures to compare with."
    counts = Counter(match.example.label for match in matches).most_common()
    *first, last = [count_shapes(number, label) for label, number in counts]
    listed = f"{', '.join(first)} and {last}" if first else last
    return f"{result.message} The most similar pictures I know show {listed}."


def count_shapes(number: int, label: str) -> str:
    name = "unknown shape" if label == UNKNOWN_NAME else label
    return f"{number} {name}" + ("" if number == 1 else "s")
