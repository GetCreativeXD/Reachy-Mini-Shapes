"""Load the generated shape images as PyTorch tensors, with optional augmentation."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from shape_ai.data.build import load_image
from shape_ai.data.config import CLASS_NAMES
from shape_ai.data.preprocess import to_model_input


class ShapeDataset(Dataset):
    """One split, read from data/shapes/<split>/<class name>/*.png.

    Everything is loaded into memory once, which is fine for a few thousand
    small images and makes each epoch fast.
    """

    def __init__(self, data_dir: Path, split: str, augment: bool = False) -> None:
        self.augment = augment
        self.paths: list[Path] = []
        labels: list[int] = []
        for label, name in enumerate(CLASS_NAMES):
            # sorted: the order of files on disk differs between computers.
            found = sorted((data_dir / split / name).glob("*.png"))
            if not found:
                raise FileNotFoundError(f"no .png images in {data_dir / split / name}")
            self.paths += found
            labels += [label] * len(found)
        self.labels = torch.tensor(labels)
        self.images = torch.stack(
            [torch.from_numpy(to_model_input(load_image(path))) for path in self.paths]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.augment:
            image = augment_image(image)
        return image, self.labels[index]


def augment_image(image: torch.Tensor) -> torch.Tensor:
    """Make a random variation that is still, without doubt, the same class.

    Only mirroring, quarter turns, brightness changes and swapping light with
    dark are used. Stretching would turn squares into rectangles while the label
    still said "square". The dataset itself already varies angle, size and place.
    """
    if torch.rand(1) < 0.5:
        image = image.flip(2)  # mirror left-right
    quarter_turns = int(torch.randint(0, 4, (1,)))
    image = torch.rot90(image, quarter_turns, dims=(1, 2))
    if torch.rand(1) < 0.5:
        image = 1 - image  # a negative: a dark shape on light becomes light on dark
    contrast = 0.8 + 0.4 * torch.rand(1)  # 0.8 to 1.2
    brightness = -0.1 + 0.2 * torch.rand(1)  # -0.1 to 0.1
    return ((image - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)


def dataset_fingerprint(data_dir: Path) -> str:
    """The code that identifies this exact set of images, or "unknown"."""
    info = data_dir / "dataset_info.json"
    if not info.exists():
        return "unknown"
    return json.loads(info.read_text(encoding="utf-8"))["fingerprint"]
