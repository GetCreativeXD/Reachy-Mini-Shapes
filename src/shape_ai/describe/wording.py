"""Put the facts and the guesses into sentences.

Which sentences are said depends on what stands out in the picture: a tilted box gets a
sentence about its tilt, a straight one does not. For most facts there are a few ways to say
them. The choice comes from the picture itself, so the same picture always gives the same
answer, and another picture usually gets other words.
"""

from collections import Counter
from collections.abc import Sequence
from random import Random

from shape_ai.app.result import ShapeResult
from shape_ai.data.config import UNKNOWN_NAME
from shape_ai.search.store import Match

from .measure import Facts
from .names import Guess

SURE_NAME = 0.55  # "It looks like a mug."
MAYBE_NAME = 0.28  # "It might be a mug or a cup."
NEARLY_AS_SIMILAR = 0.05  # photos further behind the best one are not mentioned
MOSTLY = 0.65  # a color with this share is named alone
STRAIGHT = 8  # degrees; people do not notice a smaller tilt
ON_ITS_CORNER = 33

FRACTIONS = [
    (0.05, "only a small part"), (0.08, "about a fifteenth"), (0.12, "about a tenth"),
    (0.18, "about a sixth"), (0.22, "about a fifth"), (0.29, "about a quarter"),
    (0.40, "about a third"), (0.60, "about half"), (1.01, "most"),
]


def shape_sentence(result: ShapeResult, is_drawing: bool, words: Random) -> str:
    if result.shape is None:
        if result.best_guess == UNKNOWN_NAME:
            return "I'm not sure about the shape. It is probably none of the four I know."
        return f"I'm not sure about the shape. My best guess is a {result.best_guess}."
    if is_drawing:
        return words.choice([
            f"I see a {result.shape}, drawn by hand with thin lines.",
            f"I see a drawing of a {result.shape}.",
            f"Somebody drew a {result.shape} here.",
        ])
    return f"I see a {result.shape}."


def name_sentence(guesses: Sequence[Guess], words: Random) -> str | None:
    """What the object is. The words show how unsure this is; it is never said as a fact."""
    if not guesses or guesses[0].probability < MAYBE_NAME:
        return None
    first = guesses[0].name.replace(" s cube", "'s cube")
    if guesses[0].probability >= SURE_NAME:
        return words.choice([f"It looks like {first}.", f"I think it is {first}."])
    if len(guesses) > 1 and guesses[1].probability >= guesses[0].probability / 2:
        first += " or " + guesses[1].name.replace(" s cube", "'s cube")
    return words.choice([f"It might be {first}.", f"It could be {first}, but I'm not certain."])


def similar_sentence(
    matches: Sequence[Match], guesses: Sequence[Guess], words: Random
) -> str | None:
    """What the most similar stored photos show, if at least two of them agree.

    If all five show something else, nothing in the store is really like this object. The same
    is true if we are sure that it is a game disc, and the photos show cameras.
    """
    if not matches:
        return None
    limit = matches[0].similarity - NEARLY_AS_SIMILAR
    counts = Counter(match.example.label for match in matches if match.similarity >= limit)
    names = [name for name, count in counts.most_common() if count > 1]
    is_sure = guesses and guesses[0].probability >= SURE_NAME
    if not names or (is_sure and guesses[0].name not in names):
        return None
    if len(names) == 1:
        listed = names[0]
    else:
        listed = f"{', '.join(names[:-1])} and {names[-1]}"
    return words.choice([
        f"The most similar photos I know show {listed}.",
        f"It reminds me of my photos of {listed}.",
    ])


def surface_sentence(facts: Facts, words: Random) -> str | None:
    names = [name for name, _ in facts.colors]
    if not names:
        return "It has many colors, and none of them stands out."
    if facts.colors[0][1] >= MOSTLY or len(names) == 1:
        colors, start = names[0], words.choice(["It is mostly", "Most of it is"])
        if facts.is_plain:
            return words.choice([
                f"It is plain {colors}, with nothing printed on it.",
                f"It is {colors} all over, without a pattern.",
            ])
    else:
        colors = ", ".join(names[:-1]) + " and " + names[-1]
        start = words.choice(["I can see the colors", "Its main colors are"])
    if facts.is_busy:
        return f"{start} {colors}, " + words.choice([
            "with a lot of detail on it.", "and its surface is full of detail.",
        ])
    return f"{start} {colors}."


def size_sentence(facts: Facts, words: Random) -> str:
    fraction = next(text for limit, text in FRACTIONS if facts.size < limit)
    # In the camera picture, left is also left for the robot.
    side = "to my left" if facts.x < 0.4 else "to my right" if facts.x > 0.6 else ""
    height = "high up" if facts.y < 0.38 else "low down" if facts.y > 0.62 else ""
    place = " and ".join(part for part in (height, side) if part) or words.choice(
        ["in the middle", "right in front of me"]
    )
    return words.choice([
        f"It is {place}, and fills {fraction} of my view.",
        f"It takes up {fraction} of what I see, {place}.",
    ])


def pose_sentence(shape: str | None, facts: Facts, words: Random) -> str | None:
    """How long and how tilted it is. Only for shapes where people would notice."""
    if shape not in ("square", "rectangle"):
        return None
    parts = []
    if shape == "rectangle" and facts.ratio >= 1.15:
        parts.append(f"is about {facts.ratio:.1f} times as long as it is wide")
    if abs(facts.tilt) >= ON_ITS_CORNER:
        parts.append("stands on one of its corners")
    elif abs(facts.tilt) >= STRAIGHT:
        side = "right" if facts.tilt > 0 else "left"
        parts.append(f"leans about {round(abs(facts.tilt) / 5) * 5} degrees to my {side}")
    elif shape == "rectangle":
        parts.append(words.choice(["stands upright", "is held upright"]) if facts.tall
                     else "lies on its long side")
    return f"It {' and '.join(parts)}." if parts else None


def own_sentence(sentence: str | None, words: Random) -> str | None:
    """The sentence from our own writer. It can be wrong, so it is said as an impression."""
    if sentence is None:
        return None
    start = words.choice([
        "In my own words:", "If I had to write a caption:", "My caption for this picture:",
    ])
    return f"{start} {sentence}."


def certainty_sentence(result: ShapeResult, words: Random) -> str | None:
    if result.best_guess == UNKNOWN_NAME:
        return None  # the first sentence has said it all
    # Rounded down, and never 100: a model can be wrong even when it is very sure.
    percent = min(99, int(result.confidence * 100))
    if result.shape is None:
        return f"I am only {percent} percent sure about that shape."
    return words.choice([
        f"I am {percent} percent sure about the shape.",
        f"About the shape, I am {percent} percent sure.",
    ])
