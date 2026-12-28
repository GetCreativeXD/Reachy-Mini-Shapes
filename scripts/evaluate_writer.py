"""Score our sentence writer on photos it never trained on.

    python scripts/evaluate_writer.py --coco data/coco

Five people described each photo. For every important word that our writer uses, we check if
at least one of them used it too. To see what luck alone would give, we also compare with
people's sentences about a different photo. Results go to reports/writer. See
docs/descriptions.md.

If scripts/build_photo_store.py has run, a second test follows: photos of people who hold
something, from Open Images. How often does the sentence say what they hold?
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from build_photo_store import LIST, read_list  # noqa: E402

from shape_ai.describe.captions import read_captions  # noqa: E402
from shape_ai.describe.eyes import load_clip  # noqa: E402
from shape_ai.describe.pieces import WordCutter  # noqa: E402
from shape_ai.describe.writer import Author, write  # noqa: E402

# Words that say nothing about the picture.
SMALL_WORDS = set(
    "a an the of in on at to with and is are it its their that this there by from for up down "
    "some while as next near s other his her has have be into over out off two one".split()
)


def right_words(sentence: str, people: list[list[str]]) -> tuple[int, int]:
    """How many important words did people use too, and how many are there?"""
    used = {word for words in people for word in words}
    important = [word for word in sentence.split() if word not in SMALL_WORDS]
    return sum(word in used for word in important), len(important)


def share(pairs: list[tuple[int, int]]) -> float:
    return sum(right for right, _ in pairs) / max(1, sum(count for _, count in pairs))


def score_held_things(author: Author, folder: Path, count: int) -> dict:
    """Only photos that the writer and the photo store never saw."""
    photos = read_list(LIST)
    seen = np.load(folder / "seen.npy", mmap_mode="r")
    rows = [
        row for row, photo in enumerate(photos)
        if photo.is_test and photo.held and seen[row].any()
    ]
    rows = np.random.default_rng(7).permutation(rows)[:count]
    named = []
    for row in tqdm(rows):
        picture = torch.from_numpy(seen[row : row + 1].astype(np.float32))
        sentence = author.sentences(picture, seed=int(row))[0][0]
        # "a pair of scissors" counts as named if the sentence has "scissors".
        named.append(photos[row].name.split()[-1] in sentence.split())
    return {"photos of held things": len(rows), "held thing is named": round(np.mean(named), 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the sentence writer.")
    parser.add_argument("--coco", type=Path, default=PROJECT / "data" / "coco")
    parser.add_argument("--writer", type=Path, default=PROJECT / "models" / "writer.pt")
    parser.add_argument("--clip", type=Path, default=PROJECT / "models" / "clip" / "ViT-B-32.pt")
    parser.add_argument("--photos", type=int, default=300)
    parser.add_argument("--objects", type=Path, default=PROJECT / "data" / "lessons" / "objects")
    parser.add_argument("--reports", type=Path, default=PROJECT / "reports" / "writer")
    args = parser.parse_args()

    author = Author.load(args.writer, load_clip(args.clip), WordCutter())
    seen = np.load(args.coco / "val2017_seen.npy", mmap_mode="r")
    order = json.loads((args.coco / "val2017_order.json").read_text())
    people = read_captions(args.coco / "annotations" / "captions_val2017.json")
    rows = np.random.default_rng(7).choice(len(order), args.photos, replace=False)

    chosen, first, luck, examples = [], [], [], []
    for place, row in enumerate(tqdm(rows)):
        picture = torch.from_numpy(seen[row : row + 1].astype(np.float32))
        best = author.sentences(picture, seed=int(row))[0][0]
        # The first sentence it wrote, without any choosing.
        draft = " ".join(author.words[w] for w in write(author.writer, picture, 40, int(row))[0][0])
        about = people.get(order[row], [])
        another = people.get(order[rows[place - 1]], [])
        chosen.append(right_words(best, about))
        first.append(right_words(draft, about))
        luck.append(right_words(best, another))
        examples.append({"photo": order[row], "ours": best,
                         "person": " ".join(about[0]) if about else ""})

    scores = {
        "photos": args.photos,
        "right words, sentence chosen by CLIP": round(share(chosen), 3),
        "right words, first draft": round(share(first), 3),
        "right words by luck, another photo": round(share(luck), 3),
        "different sentences": len({example["ours"] for example in examples}),
    }
    if (args.objects / "seen.npy").exists():
        scores |= score_held_things(author, args.objects, args.photos)
    print(json.dumps(scores, indent=2))
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "scores.json").write_text(
        json.dumps({"scores": scores, "examples": examples[:40]}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
