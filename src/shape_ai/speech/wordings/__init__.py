"""Example sentences for every kind of question, and the code that reads them.

train.txt is short because one line can stand for many sentences:

    (can|could) you describe (it|this)   ->   can you describe it, could you describe it, ...
    find a {shape}                       ->   find a circle, find a triangle, ...
"""

from itertools import product
from pathlib import Path
import re

from shape_ai.data.config import CLASS_NAMES

FOLDER = Path(__file__).parent
OTHER = "OTHER"  # talk that is not for the robot

# Other words for our shapes.
SHAPE_WORDS = {"round": "circle", "circular": "circle", "triangular": "triangle",
               "rectangular": "rectangle"}


def read_wordings(name: str) -> dict[str, list[str]]:
    """The lines of "train" or "test", for each intent."""
    lines: dict[str, list[str]] = {}
    for line in (FOLDER / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            intent = line.strip("[]")
            lines[intent] = []
        elif line and not line.startswith("#"):
            lines[intent].append(line)
    return lines


def write_out(line: str) -> list[str]:
    """All sentences that one line stands for."""
    line = line.replace("{shape_word}", f"({'|'.join(SHAPE_WORDS)})")
    line = line.replace("{shape}", f"({'|'.join(CLASS_NAMES)})")
    # Splitting on (...) puts the choices at the odd places.
    parts = re.split(r"\(([^)]*)\)", line)
    choices = [part.split("|") if i % 2 else [part] for i, part in enumerate(parts)]
    return [" ".join("".join(words).split()) for words in product(*choices)]


def simplify(sentence: str) -> str:
    """Small letters without punctuation, because Whisper and people write differently."""
    return " ".join(re.findall(r"[a-z]+", re.sub("['’]", "", sentence.lower())))
