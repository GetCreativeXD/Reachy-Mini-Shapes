"""Turn images into embeddings: lists of 256 numbers that similar shapes share."""

import hashlib

import numpy as np
import torch

from shape_ai.data.preprocess import to_model_input
from shape_ai.model.network import ShapeCNN


@torch.no_grad()
def embed_batch(model: ShapeCNN, images: torch.Tensor) -> np.ndarray:
    """Embed (N, 3, 160, 160) prepared images. Returns (N, 256), each row of length 1."""
    model.eval()  # as in prediction: no dropout, and BatchNorm keeps its learned averages
    return normalize(torch.cat([model.embed(part) for part in images.split(128)]).numpy())


def embed_image(model: ShapeCNN, image: np.ndarray) -> np.ndarray:
    """Embed one RGB uint8 image of any size. Returns 256 numbers."""
    return embed_batch(model, torch.from_numpy(to_model_input(image)).unsqueeze(0))[0]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so only its direction is left.

    Multiplying two such rows number by number and adding everything up (the "dot
    product") gives their cosine similarity: 1 means the same direction, 0 means
    nothing in common.
    """
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(lengths, 1e-12)).astype(np.float32)


def model_fingerprint(model: ShapeCNN) -> str:
    """A short code for these exact weights.

    Training again gives the 256 numbers new meanings. Comparing embeddings from two
    different models gives nonsense without any error, so the store checks this code.
    """
    digest = hashlib.sha256()
    for name, weights in model.state_dict().items():
        digest.update(name.encode())
        digest.update(weights.cpu().numpy().tobytes())
    return digest.hexdigest()[:16]
