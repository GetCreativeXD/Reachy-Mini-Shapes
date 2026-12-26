"""The vector database: embeddings, plus the facts that belong to each one.

FAISS only knows vectors and answers with row numbers ("row 812 is closest"). This
class keeps a list of examples in the same order, to turn row 812 back into an image
path and a label.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np

# The ways to search that work on this computer, the default first. Both find the same
# matches. On a Mac, FAISS and PyTorch each load their own copy of OpenMP (a library for
# using several processor cores), and Python stops with "OMP: Error #15". So there we
# always search with NumPy and never load FAISS.
ENGINES = ("numpy",) if sys.platform == "darwin" else ("faiss", "numpy")
DEFAULT_ENGINE = ENGINES[0]


@dataclass(frozen=True)
class Example:
    """What we remember about one stored image (its "metadata")."""

    path: str  # relative to the project folder, so the project can be moved
    label: str  # circle, triangle, square, rectangle or unknown
    kind: str  # more precise, such as "outlined_circle" or "star"


@dataclass(frozen=True)
class Match:
    """One search result."""

    example: Example
    similarity: float  # cosine similarity, at most 1. This is not a probability.


class EmbeddingStore:
    """Search embeddings by similarity.

    vectors   (N, D), every row scaled to length 1 by embeddings.normalize
    examples  N entries, in the same order as the rows
    model_id  the fingerprint of the model that made the vectors
    engine    one of ENGINES; both give the same matches
    """

    def __init__(
        self,
        vectors: np.ndarray,
        examples: list[Example],
        model_id: str,
        engine: str = DEFAULT_ENGINE,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"on this computer, engine must be one of {ENGINES}")
        if vectors.ndim != 2 or len(vectors) != len(examples) or not examples:
            raise ValueError("need one row of numbers for each example, and at least one")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
            raise ValueError("every vector must have length 1; use normalize() first")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.examples = examples
        self.model_id = model_id
        self._index = _build_faiss_index(self.vectors) if engine == "faiss" else None

    def __len__(self) -> int:
        return len(self.examples)

    def search(self, vector: np.ndarray, count: int = 5) -> list[Match]:
        """Return the `count` most similar examples, best first."""
        return self.search_many(vector[None, :], count)[0]

    def search_many(self, vectors: np.ndarray, count: int = 5) -> list[list[Match]]:
        """Search for several embeddings at once: one list of matches per row."""
        if count < 1:
            raise ValueError("count must be at least 1")
        if vectors.ndim != 2 or vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError(f"expected rows of {self.vectors.shape[1]} numbers")
        count = min(count, len(self))
        queries = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._index is not None:
            scores, rows = self._index.search(queries, count)
        else:
            # The whole idea of vector search in three lines: compare with every
            # stored vector, sort (minus: largest first), keep the best few.
            all_scores = queries @ self.vectors.T
            rows = np.argsort(-all_scores, axis=1, kind="stable")[:, :count]
            scores = np.take_along_axis(all_scores, rows, axis=1)
        return [
            [Match(self.examples[r], float(s)) for r, s in zip(row, score)]
            for row, score in zip(rows, scores)
        ]

    def save(self, folder: Path) -> None:
        """Write vectors.npy and examples.json."""
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        details = {
            "model_id": self.model_id,
            "examples": [asdict(example) for example in self.examples],
        }
        (folder / "examples.json").write_text(json.dumps(details, indent=1) + "\n", "utf-8")

    @classmethod
    def load(cls, folder: Path, model_id: str, engine: str = DEFAULT_ENGINE) -> "EmbeddingStore":
        """Read a saved store, and refuse it if another model made it."""
        if not (folder / "examples.json").exists():
            raise FileNotFoundError(
                f"no vector store in {folder}; run scripts/build_vector_store.py first"
            )
        details = json.loads((folder / "examples.json").read_text("utf-8"))
        if details["model_id"] != model_id:
            raise ValueError(
                "the vector store was made by a different model (did you train again?); "
                "run scripts/build_vector_store.py"
            )
        examples = [Example(**example) for example in details["examples"]]
        return cls(np.load(folder / "vectors.npy"), examples, model_id, engine)


def _build_faiss_index(vectors: np.ndarray):
    """Put the vectors in a FAISS index.

    "Flat" means it compares with every stored vector, so the result is exact.
    "IP" is inner product, another name for dot product. Our vectors have length 1,
    so that is the cosine similarity. With millions of images you would pick an index
    that skips most comparisons and accepts a small chance of missing a match.
    """
    # Imported only when used, because loading it can crash a Mac (see ENGINES).
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index
