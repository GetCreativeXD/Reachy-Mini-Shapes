"""Load the generated shape images as PyTorch tensors, with optional augmentation."""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional
from torch.utils.data import Dataset

from shape_ai.data.build import load_image
from shape_ai.data.config import ANSWER_NAMES, UNKNOWN_NAME
from shape_ai.data.preprocess import to_model_input


class ShapeDataset(Dataset):
    """One split, read from <data_dir>/<split>/<label>/*.png.

    Works for data/shapes, and for data/extra, data/scenes, data/photos and data/objects, which
    also have an "unknown" folder.

    `complete=False` allows a class without images, which happens with a few photos.

    Everything is loaded into memory once, which is fine for a few thousand
    small images and makes each epoch fast.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str,
        augment: bool = False,
        zoom: tuple[float, float] | None = None,
        complete: bool = True,
    ) -> None:
        self.augment = augment
        # Also shift, turn and zoom, between these two sizes. For photos, as we have few.
        self.zoom = zoom
        # Share of images that may get shadow and noise. Training raises it from 0 to 1.
        self.effect_share = 1.0
        self.paths: list[Path] = []
        labels: list[int] = []
        for label, name in enumerate(ANSWER_NAMES):
            # sorted: the order of files on disk differs between computers.
            found = sorted((data_dir / split / name).glob("*.png"))
            if not found and name != UNKNOWN_NAME and complete:
                raise FileNotFoundError(f"no .png images in {data_dir / split / name}")
            self.paths += found
            labels += [label] * len(found)
        if not self.paths:
            raise FileNotFoundError(f"no .png images in {data_dir / split}")
        self.labels = torch.tensor(labels)
        self.images = torch.stack(
            [torch.from_numpy(to_model_input(load_image(path))) for path in self.paths]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.augment:
            if self.zoom:
                image = move_image(image, self.zoom)
            image = augment_image(image)
            if torch.rand(1) < self.effect_share:
                image = add_shadow_and_noise(image)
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


def move_image(
    image: torch.Tensor, zoom_range: tuple[float, float] = (0.8, 1.4)
) -> torch.Tensor:
    """Turn, zoom and shift a photo a little, as if you had held the shape differently.

    Both directions are zoomed by the same amount, so a square stays a square.
    """
    angle = 2 * math.pi * float(torch.rand(1))
    smallest, largest = zoom_range
    zoom = smallest + (largest - smallest) * float(torch.rand(1))
    shift_x, shift_y = (0.2 * torch.rand(2) - 0.1).tolist()  # up to 5% of the picture
    cos, sin = math.cos(angle) / zoom, math.sin(angle) / zoom
    # This table says, for every new pixel, where in the old picture to look.
    table = torch.tensor([[[cos, -sin, shift_x], [sin, cos, shift_y]]])
    grid = functional.affine_grid(table, [1, *image.shape], align_corners=False)
    # "border" repeats the edge color where the turned photo leaves an empty corner.
    moved = functional.grid_sample(
        image[None], grid, padding_mode="border", align_corners=False
    )
    return moved[0]


def add_shadow_and_noise(image: torch.Tensor) -> torch.Tensor:
    """Spoil an image the way a real camera might. Half get a shadow, half get noise.

    Every image gets different random effects each time it is shown, so the network
    cannot memorize them and has to rely on what stays the same: the shape.
    """
    size = image.shape[-1]
    if torch.rand(1) < 0.5:
        # The shadow's edge is a line at a random angle and place.
        angle = 2 * math.pi * torch.rand(1)
        steps = torch.linspace(-1, 1, size)
        side = steps[None, :] * angle.cos() + steps[:, None] * angle.sin()
        softness = 0.01 + 0.15 * torch.rand(1)  # from a sharp edge to a blurry one
        in_shadow = torch.sigmoid((side - (1.2 * torch.rand(1) - 0.6)) / softness)
        light_left = 0.3 + 0.5 * torch.rand(1)  # 30% to 80% of the light remains
        image = image * (1 - in_shadow * (1 - light_left))
    if torch.rand(1) < 0.5:
        strength = 0.35 * torch.rand(1)
        image = (image + torch.randn_like(image) * strength).clamp(0, 1)
    return image


def dataset_fingerprint(data_dir: Path) -> str:
    """The code that identifies this exact set of images, or "unknown"."""
    info = data_dir / "dataset_info.json"
    if not info.exists():
        return "unknown"
    return json.loads(info.read_text(encoding="utf-8"))["fingerprint"]
