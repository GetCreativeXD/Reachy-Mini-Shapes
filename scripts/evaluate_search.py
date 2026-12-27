"""Measure how good the similar examples are. See docs/vector_search.md.

    python scripts/evaluate_search.py --split validation    while experimenting
    python scripts/evaluate_search.py                       the final test score
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from evaluate_cnn import stressed_images  # noqa: E402
from shape_ai.data.build import load_image  # noqa: E402
from shape_ai.data.config import ANSWER_NAMES  # noqa: E402
from shape_ai.data.preprocess import to_model_input  # noqa: E402
from shape_ai.model.checkpoint import load_checkpoint  # noqa: E402
from shape_ai.model.dataset import ShapeDataset  # noqa: E402
from shape_ai.model.predictor import DEFAULT_THRESHOLD, decide  # noqa: E402
from shape_ai.search.embeddings import embed_batch, model_fingerprint, normalize  # noqa: E402
from shape_ai.search.evidence import compare  # noqa: E402
from shape_ai.search.store import DEFAULT_ENGINE, ENGINES, EmbeddingStore  # noqa: E402

COUNT = 5  # the plan asks for the five nearest examples
SHAPES = PROJECT / "data" / "shapes"
EXTRA = PROJECT / "data" / "extra"
SCENES = PROJECT / "data" / "scenes"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the similarity search.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE)
    args = parser.parse_args()

    model, _ = load_checkpoint(PROJECT / "models" / "shape_cnn.pt")
    model_id = model_fingerprint(model)
    try:
        store = EmbeddingStore.load(PROJECT / "models" / "vector_store", model_id, args.engine)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
    # The same examples, but compared pixel by pixel. If the network's embedding were
    # no better than this, there would be no reason to use it.
    # One picture at a time: all of them together would need several gigabytes of memory.
    stored_pixels = np.concatenate([
        pixels(torch.from_numpy(to_model_input(load_image(PROJECT / e.path)))[None])
        for e in store.examples
    ])
    pixel_store = EmbeddingStore(stored_pixels, store.examples, "pixels", args.engine)

    clean, extra, scenes = (ShapeDataset(d, args.split) for d in (SHAPES, EXTRA, SCENES))
    image_sets = {
        "clean": (clean.images, clean.labels),
        "shadow": (stressed_images(clean, SHAPES, args.split, "shadow"), clean.labels),
        "noise": (stressed_images(clean, SHAPES, args.split, "noise"), clean.labels),
        "outlined and unknown": (extra.images, extra.labels),
        "busy room": (scenes.images, scenes.labels),
    }

    report = {}
    print(f"{args.split} images, {COUNT} examples each, {len(store)} stored\n")
    print(f"{'':22}{'same label as the truth':>30}{'supports':>12}")
    print(f"{'':22}{'embedding':>15}{'raw pixels':>15}{'the CNN':>12}")
    for name, (images, labels) in image_sets.items():
        truths = [ANSWER_NAMES[label] for label in labels]
        matches = store.search_many(embed_batch(model, images), COUNT)
        with torch.no_grad():
            scores = torch.cat([model(part) for part in images.split(128)])
        predictions = [decide(p, DEFAULT_THRESHOLD) for p in scores.softmax(dim=1)]
        evidence = [compare(p, m) for p, m in zip(predictions, matches)]

        # Only confident shape names matter here: "I'm not sure" is not a wrong claim.
        named = [(e, e.prediction.label == t) for e, t in zip(evidence, truths)
                 if e.prediction.label is not None]
        row = report[name] = {
            "images": len(truths),
            "embedding_same_label": same_label(matches, truths),
            "pixels_same_label": same_label(
                pixel_store.search_many(pixels(images), COUNT), truths
            ),
            "supports_cnn": sum(e.agrees for e in evidence) / len(evidence),
            "named_wrong": sum(not right for _, right in named),
            "named_wrong_and_doubted": sum(not e.agrees for e, right in named if not right),
            "named_right": sum(right for _, right in named),
            "named_right_but_doubted": sum(not e.agrees for e, right in named if right),
        }
        print(
            f"{name:22}{row['embedding_same_label']:15.1%}"
            f"{row['pixels_same_label']:15.1%}{row['supports_cnn']:12.1%}"
        )

    print("\nWhen the CNN named a shape, did the examples raise a doubt?")
    for name, row in report.items():
        print(
            f"  {name:22}wrong answers doubted: {row['named_wrong_and_doubted']}"
            f" of {row['named_wrong']};  right answers doubted:"
            f" {row['named_right_but_doubted']} of {row['named_right']}"
        )

    path = PROJECT / "reports" / "search" / f"{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"\nSaved to {path}")


def pixels(images: torch.Tensor) -> np.ndarray:
    """Use the gray picture itself as the "embedding", with its average brightness removed."""
    gray = images.mean(dim=1).flatten(start_dim=1)
    return normalize((gray - gray.mean(dim=1, keepdim=True)).numpy())


def same_label(all_matches: list, truths: list[str]) -> float:
    """Share of retrieved examples that have the right label ("precision at 5")."""
    hits = [m.example.label == t for matches, t in zip(all_matches, truths) for m in matches]
    return sum(hits) / len(hits)


if __name__ == "__main__":
    main()
