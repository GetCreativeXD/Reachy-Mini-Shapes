"""Draw a picture next to the stored examples that look most like it."""

from pathlib import Path

import numpy as np
import torch

from shape_ai.data.build import load_image
from shape_ai.data.preprocess import to_model_input
from shape_ai.model.plots import plot_examples

from .evidence import Evidence


def plot_similar(image: np.ndarray, evidence: Evidence, project: Path, path: Path) -> None:
    """Save the asked image first, then each match with its similarity."""
    pictures, captions = [image], [f"YOUR IMAGE\nCNN: {evidence.prediction.label or 'not sure'}"]
    for match in evidence.matches:
        pictures.append(load_image(project / match.example.path))
        kind = match.example.kind.replace("_", " ")
        captions.append(f"{kind}\nsimilarity {match.similarity:.3f}")
    prepared = [torch.from_numpy(to_model_input(picture)) for picture in pictures]
    plot_examples(prepared, captions, path, columns=len(prepared))
