"""Name the shape in a picture and show the stored examples that look like it.

    python scripts/find_similar.py photo.png
    python scripts/find_similar.py photo.png --count 10

See docs/vector_search.md.
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.model.predictor import ShapePredictor  # noqa: E402
from shape_ai.search.embeddings import embed_image, model_fingerprint  # noqa: E402
from shape_ai.search.evidence import compare  # noqa: E402
from shape_ai.search.plots import plot_similar  # noqa: E402
from shape_ai.search.store import DEFAULT_ENGINE, ENGINES, EmbeddingStore  # noqa: E402
from shape_ai.sources import FileSource, SourceError  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Find stored images that look similar.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--count", type=int, default=5, help="how many examples to show")
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--store", type=Path, default=PROJECT / "models" / "vector_store")
    parser.add_argument(
        "--picture", type=Path, default=PROJECT / "reports" / "similar.png"
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")

    try:
        image = FileSource(args.image).read()
        predictor = ShapePredictor(args.checkpoint)
        store = EmbeddingStore.load(
            args.store, model_fingerprint(predictor.model), args.engine
        )
    except (SourceError, FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))

    # Two separate questions. The second answer never changes the first.
    prediction = predictor.predict(image)  # which shape is it?
    seen = image if prediction.view is None else prediction.view  # after a closer look
    matches = store.search(embed_image(predictor.model, seen), args.count)  # what is like it?

    evidence = compare(prediction, matches)
    print(evidence.sentence())
    for match in matches:
        print(f"  {match.similarity:.3f}  {match.example.kind:20} {match.example.path}")
    plot_similar(seen, evidence, PROJECT, args.picture)
    print(f"Picture: {args.picture}")


if __name__ == "__main__":
    main()
