"""Look at one training batch, exactly as the model receives it.

    python scripts/inspect_batch.py

Prints the batch's shape, value range and labels, checks them, and saves a
labeled picture of the batch to reports/training_batch.png.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from shape_ai.data.config import CLASS_NAMES
from shape_ai.data.preprocess import DEFAULT_SIZE
from shape_ai.model.dataset import ShapeDataset

PROJECT = Path(__file__).resolve().parents[1]
PICTURE = PROJECT / "reports" / "training_batch.png"


def check_batch(images: torch.Tensor, labels: torch.Tensor) -> None:
    """Stop with a clear message if the batch is not what the model expects."""
    expected = (len(labels), 3, DEFAULT_SIZE, DEFAULT_SIZE)
    if tuple(images.shape) != expected:
        raise ValueError(f"expected image shape {expected}, got {tuple(images.shape)}")
    if images.dtype != torch.float32 or labels.dtype != torch.int64:
        raise ValueError("images must be float32 and labels int64")
    if images.min() < 0 or images.max() > 1:
        raise ValueError("pixel values must be between 0 and 1")
    if labels.min() < 0 or labels.max() >= len(CLASS_NAMES):
        raise ValueError("found a label number that has no class name")


def draw_batch(images: torch.Tensor, labels: torch.Tensor, columns: int = 8) -> Image.Image:
    """Place the images in a grid with the class name under each one."""
    cell, text_height = DEFAULT_SIZE + 8, 20
    rows = -(-len(images) // columns)  # division, rounded up
    sheet = Image.new("RGB", (columns * cell, rows * (cell + text_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for position, (image, label) in enumerate(zip(images, labels)):
        left = position % columns * cell + 4
        top = position // columns * (cell + text_height) + 4
        # Undo the model layout: channels last again, and 0-1 back to 0-255.
        pixels = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        sheet.paste(Image.fromarray(pixels), (left, top))
        name = CLASS_NAMES[int(label)]
        draw.text((left, top + DEFAULT_SIZE + 2), name, fill="black", font_size=14)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect one training batch.")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "shapes")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)  # same batch every time
    dataset = ShapeDataset(args.data, "train", augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    images, labels = next(iter(loader))
    check_batch(images, labels)

    print(f"Images: {tuple(images.shape)} = (batch, color channels, height, width)")
    print(f"Values: {images.min():.3f} to {images.max():.3f}")
    counts = torch.bincount(labels, minlength=len(CLASS_NAMES)).tolist()
    print("Labels: " + ", ".join(f"{n} {name}" for name, n in zip(CLASS_NAMES, counts)))
    PICTURE.parent.mkdir(parents=True, exist_ok=True)
    draw_batch(images, labels).save(PICTURE)
    print(f"Picture: {PICTURE}")


if __name__ == "__main__":
    main()
