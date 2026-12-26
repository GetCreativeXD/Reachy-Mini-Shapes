"""Connect the vector store to the application: picture in, similar examples out."""

import numpy as np

from shape_ai.model.network import ShapeCNN
from shape_ai.search.embeddings import embed_image
from shape_ai.search.store import EmbeddingStore, Match


class StoreExampleFinder:
    """The store only understands embeddings, so the picture is embedded first."""

    def __init__(self, model: ShapeCNN, store: EmbeddingStore, count: int = 5) -> None:
        self.model = model  # must be the model that made the store
        self.store = store
        self.count = count

    def find(self, image: np.ndarray) -> list[Match]:
        return self.store.search(embed_image(self.model, image), self.count)
