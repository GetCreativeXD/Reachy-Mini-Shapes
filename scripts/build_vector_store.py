"""Embed the training images and save them for similarity search. See docs/vector_search.md.

    python scripts/build_vector_store.py

Run it again after training a new model or generating new images.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.config import ANSWER_NAMES  # noqa: E402
from shape_ai.data.extra import kind_of  # noqa: E402
from shape_ai.model.checkpoint import load_checkpoint  # noqa: E402
from shape_ai.model.dataset import ShapeDataset  # noqa: E402
from shape_ai.search.embeddings import embed_batch, model_fingerprint  # noqa: E402
from shape_ai.search.store import EmbeddingStore, Example  # noqa: E402

# Sets that may be missing: your own photos and the photos of real objects.
OPTIONAL = ("photos", "objects")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the store of similar examples.")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--output", type=Path, default=PROJECT / "models" / "vector_store")
    args = parser.parse_args()

    model, _ = load_checkpoint(args.checkpoint)
    vectors: list[np.ndarray] = []
    examples: list[Example] = []
    # Only the training split: validation and test images must stay unseen, or the
    # search could "find" the very picture we are testing it with.
    for name in ("shapes", "extra", "scenes", "flatshapenet", "photos", "objects"):
        folder = PROJECT / "data" / name
        if name in OPTIONAL and not (folder / "train").is_dir():
            continue
        dataset = ShapeDataset(folder, "train", complete=name not in OPTIONAL)
        vectors.append(embed_batch(model, dataset.images))
        examples += [
            Example(
                path=path.relative_to(PROJECT).as_posix(),
                label=ANSWER_NAMES[label],
                kind=kind_of(path),
            )
            for path, label in zip(dataset.paths, dataset.labels)
        ]

    # Building needs no search, so it does not need FAISS either.
    store = EmbeddingStore(
        np.concatenate(vectors), examples, model_fingerprint(model), engine="numpy"
    )
    store.save(args.output)
    size = sum(file.stat().st_size for file in args.output.iterdir()) / 1e6
    print(f"Stored {len(store)} examples of {store.vectors.shape[1]} numbers each")
    print(f"Saved to {args.output} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
