"""Save a trained network to a file and load it back."""

from pathlib import Path

import torch

from shape_ai.data.config import ANSWER_NAMES

from .network import ShapeCNN


def save_checkpoint(
    path: Path,
    model: ShapeCNN,
    result: dict,
    training_config: dict,
    dataset_fingerprints: dict[str, str] | None = None,
) -> None:
    """Store the weights together with what is needed to use and understand them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": model.state_dict(),
            "answer_names": list(ANSWER_NAMES),
            "result": result,  # epoch number, losses and accuracies
            "training_config": training_config,
            "dataset_fingerprints": dataset_fingerprints or {},
        },
        path,
    )


def load_checkpoint(path: Path) -> tuple[ShapeCNN, dict]:
    """Rebuild the network, ready for prediction, plus the stored details."""
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}; train a model first")
    # weights_only=True refuses files that try to run code while loading.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # .get: checkpoints from before the "unknown" answer do not have this entry.
    if checkpoint.get("answer_names") != list(ANSWER_NAMES):
        raise ValueError(
            f"{path} was trained with other answers, "
            f"but the project now uses {list(ANSWER_NAMES)}; train again"
        )
    model = ShapeCNN(len(ANSWER_NAMES))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model, checkpoint
