"""Draw the training curves, the confusion matrix and example images as PNG files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import torch  # noqa: E402

from shape_ai.data.config import ANSWER_NAMES  # noqa: E402

from .training import EpochResult  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


def plot_training_curves(history: list[EpochResult], path: Path) -> None:
    """Loss (lower is better) and accuracy (higher is better), epoch by epoch."""
    epochs = [r.epoch for r in history]
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(10, 4))
    loss_axis.plot(epochs, [r.train_loss for r in history], color=BLUE, lw=2, label="training")
    loss_axis.plot(
        epochs, [r.validation_loss for r in history], color=ORANGE, lw=2, label="validation"
    )
    best = min(history, key=lambda r: r.validation_loss)
    loss_axis.plot(
        best.epoch, best.validation_loss, "o", color=ORANGE, ms=8, mec="white", mew=2,
        label=f"saved checkpoint (epoch {best.epoch})",
    )
    loss_axis.set_title("Loss", color=TEXT, loc="left")
    loss_axis.set_ylim(bottom=0)

    accuracy_axis.plot(
        epochs, [100 * r.train_accuracy for r in history], color=BLUE, lw=2, label="training"
    )
    accuracy_axis.plot(
        epochs, [100 * r.validation_accuracy for r in history],
        color=ORANGE, lw=2, label="validation",
    )
    accuracy_axis.set_title("Accuracy (%)", color=TEXT, loc="left")
    accuracy_axis.set_ylim(0, 102)
    for axis in (loss_axis, accuracy_axis):
        axis.set_xlabel("epoch", color=MUTED)
        axis.grid(axis="y", color=GRID, lw=0.8)
        axis.tick_params(colors=MUTED, length=0)
        axis.spines[:].set_visible(False)
        axis.legend(frameon=False, labelcolor=TEXT)
    _save(figure, path)


def plot_confusion_matrix(confusion: list[list[int]], path: Path) -> None:
    """Rows are the truth, columns the guess. Perfect = only the diagonal is filled."""
    # Leave out rows without images, such as "unknown" in the clean test set.
    used = [i for i, row in enumerate(confusion) if sum(row)]
    confusion = [confusion[i] for i in used]
    figure, axis = plt.subplots(figsize=(6, 1 + 0.9 * len(used)))
    row_totals = [max(1, sum(row)) for row in confusion]
    shares = [[n / total for n in row] for row, total in zip(confusion, row_totals)]
    axis.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
    for row, counts in enumerate(confusion):
        for column, count in enumerate(counts):
            dark = shares[row][column] > 0.5
            axis.text(
                column, row, str(count), ha="center", va="center",
                color="white" if dark else TEXT, fontsize=13,
            )
    axis.set_xticks(range(len(ANSWER_NAMES)), ANSWER_NAMES, color=TEXT)
    axis.set_yticks(range(len(used)), [ANSWER_NAMES[i] for i in used], color=TEXT)
    axis.set_xlabel("what the CNN said", color=MUTED)
    axis.set_ylabel("what it really was", color=MUTED)
    axis.set_title("Number of images", color=TEXT, loc="left")
    axis.tick_params(length=0)
    axis.spines[:].set_color(GRID)
    _save(figure, path)


def plot_examples(
    images: list[torch.Tensor], captions: list[str], path: Path, columns: int = 4
) -> None:
    """Show images with a caption each. Looking at mistakes teaches more than a score."""
    columns = min(columns, len(images))
    rows = -(-len(images) // columns)  # divide, rounding up
    figure, axes = plt.subplots(
        rows, columns, figsize=(2.6 * columns, 2.9 * rows), squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, caption in zip(axes.flat, images, captions):
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(caption, fontsize=9, color=TEXT)
    _save(figure, path, dpi=100)


def _save(figure: plt.Figure, path: Path, dpi: int = 130) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    # Photo-like pictures are saved as .jpg, which makes them about ten times smaller. That
    # matters because git keeps every old version. "quality" only affects .jpg files.
    options = {"quality": 85} if path.suffix == ".jpg" else {}
    figure.savefig(
        path, dpi=dpi, facecolor="white", bbox_inches="tight", pil_kwargs=options
    )
    plt.close(figure)
