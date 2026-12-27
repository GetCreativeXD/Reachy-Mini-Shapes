"""The training loop: show images, measure the error, adjust the network, repeat."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from shape_ai.data.config import ANSWER_NAMES
from shape_ai.seed import set_seed

from .checkpoint import save_checkpoint
from .dataset import ShapeDataset, add_shadow_and_noise, dataset_fingerprint
from .network import ShapeCNN


# How much smaller or larger a photo may get in training. Objects already fill most of
# their picture, so they mostly get smaller. Larger, their edges would fall outside it.
PHOTO_ZOOM = (0.8, 1.4)
OBJECT_ZOOM = (0.5, 1.15)


@dataclass(frozen=True)
class TrainingConfig:
    """The settings you choose. The network's weights are what training chooses."""

    seed: int = 42
    epochs: int = 36  # one epoch = every training image seen once
    batch_size: int = 32  # images looked at before each adjustment
    learning_rate: float = 0.003  # peak size of each adjustment
    warm_up_share: float = 0.4  # shadow and noise reach full use after 40% of the epochs
    weight_decay: float = 0.01  # gently pulls weights toward 0, against memorizing
    # Show every webcam photo this often per epoch. There are thousands of drawn pictures
    # and perhaps a hundred photos; shown once, the photos would hardly count.
    photo_repeats: int = 5
    object_repeats: int = 3  # the same for photos of real objects, of which there are more


@dataclass(frozen=True)
class EpochResult:
    """What we record after each epoch; the training curves are drawn from these."""

    epoch: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float


def pick_device() -> torch.device:
    """Use a graphics card if there is one, otherwise the normal processor."""
    if torch.cuda.is_available():  # NVIDIA
        # NVIDIA cards need this setting to give repeatable results.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple
        return torch.device("mps")
    return torch.device("cpu")


def train(
    data_dir: Path,
    extra_dir: Path,
    checkpoint_path: Path,
    config: TrainingConfig,
    device: torch.device,
    more_dirs: Sequence[Path] = (),
    photos_dir: Path | None = None,
    objects_dir: Path | None = None,
) -> list[EpochResult]:
    """Train a new network and keep the version that does best on validation images.

    `more_dirs` are further sets of drawn pictures, such as data/scenes. Your own photos
    are optional, and so is each of their splits: you may have test photos only. Photos of
    real objects are optional too.
    """
    set_seed(config.seed)
    drawn_dirs = [data_dir, extra_dir, *more_dirs]
    train_parts = [ShapeDataset(folder, "train", augment=True) for folder in drawn_dirs]
    if photos_dir and (photos_dir / "train").is_dir():
        photos = ShapeDataset(photos_dir, "train", augment=True, zoom=PHOTO_ZOOM, complete=False)
        train_parts += [photos] * config.photo_repeats
    if objects_dir:
        objects = ShapeDataset(objects_dir, "train", augment=True, zoom=OBJECT_ZOOM)
        train_parts += [objects] * config.object_repeats
    train_set = ConcatDataset(train_parts)
    validation_set = make_validation_set(
        data_dir, extra_dir, more_dirs, photos_dir, objects_dir
    )
    # Shuffling matters: otherwise the first batches would hold only circles.
    train_loader = DataLoader(train_set, config.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=128)

    model = ShapeCNN(len(ANSWER_NAMES)).to(device)
    # Cross-entropy is small when the correct class gets a high probability and
    # grows quickly when the network is confident and wrong.
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Start with small steps, speed up, then slow down to settle.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, total_steps=config.epochs * len(train_loader)
    )

    fingerprints = {folder.name: dataset_fingerprint(folder) for folder in drawn_dirs}
    history: list[EpochResult] = []
    best_loss = float("inf")
    for epoch in range(1, config.epochs + 1):
        # Easy images first, then more and more shadow and noise, like a school course.
        # Starting with the hardest images, the network learned nothing for a long time.
        effect_share = min(1.0, (epoch - 1) / (config.warm_up_share * config.epochs))
        for part in train_parts:
            part.effect_share = effect_share
        train_loss, train_accuracy = _train_one_epoch(
            model, train_loader, loss_function, optimizer, scheduler
        )
        validation_loss, validation_accuracy = _validate(
            model, validation_loader, loss_function
        )
        result = EpochResult(
            epoch, train_loss, train_accuracy, validation_loss, validation_accuracy
        )
        history.append(result)

        # Save only when validation improves. If the network later starts to
        # memorize the training images, we still have the better, earlier one.
        saved = validation_loss < best_loss
        if saved:
            best_loss = validation_loss
            save_checkpoint(checkpoint_path, model, asdict(result), asdict(config), fingerprints)
        print(
            f"epoch {epoch:3d}/{config.epochs}  "
            f"train loss {train_loss:.3f} acc {train_accuracy:6.1%}  "
            f"validation loss {validation_loss:.3f} acc {validation_accuracy:6.1%}"
            f"{'  saved' if saved else ''}",
            flush=True,
        )
    return history


def make_validation_set(
    data_dir: Path,
    extra_dir: Path,
    more_dirs: Sequence[Path] = (),
    photos_dir: Path | None = None,
    objects_dir: Path | None = None,
) -> ConcatDataset:
    """Clean images, the same ones with shadow and noise, and the other sets.

    The effects are random but drawn only once, so every epoch is judged on exactly
    the same pictures.
    """
    clean = ShapeDataset(data_dir, "validation")
    spoiled = torch.stack([add_shadow_and_noise(image) for image in clean.images])
    parts = [clean, TensorDataset(spoiled, clean.labels), ShapeDataset(extra_dir, "validation")]
    parts += [ShapeDataset(folder, "validation") for folder in more_dirs]
    if photos_dir and (photos_dir / "validation").is_dir():
        parts.append(ShapeDataset(photos_dir, "validation", complete=False))
    if objects_dir:
        parts.append(ShapeDataset(objects_dir, "validation"))
    return ConcatDataset(parts)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[float, float]:
    model.train()  # BatchNorm and dropout behave differently in training and evaluation
    loss_sum, correct, seen = 0.0, 0, 0
    device = next(model.parameters()).device
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()  # 1. forget the previous batch's gradients
        scores = model(images)  # 2. forward: make a guess
        loss = loss_function(scores, labels)  # 3. how wrong was it?
        loss.backward()  # 4. backward: how did each weight contribute?
        optimizer.step()  # 5. nudge every weight to reduce the loss
        scheduler.step()  # 6. adjust the size of the next nudge

        loss_sum += loss.item() * len(labels)
        correct += int((scores.argmax(dim=1) == labels).sum())
        seen += len(labels)
    return loss_sum / seen, correct / seen


@torch.no_grad()  # we only measure here, so no gradients are needed
def _validate(
    model: nn.Module, loader: DataLoader, loss_function: nn.Module
) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    device = next(model.parameters()).device
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores = model(images)
        loss_sum += loss_function(scores, labels).item() * len(labels)
        correct += int((scores.argmax(dim=1) == labels).sum())
        seen += len(labels)
    return loss_sum / seen, correct / seen
