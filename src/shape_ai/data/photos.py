"""Name, save and count your own webcam photos.

    data/photos/<split>/<label>/<place>_0000.png

The label is the folder, exactly as in the drawn sets, so the same code can load all of
them. The place ("desk", "kitchen") is part of the file name. Each place belongs to one
split only: photos from one spot look almost the same, and a model tested on a spot it
was trained on would get a score that is too good to be true. That mistake is called
data leakage.
"""

from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from .config import ANSWER_NAMES, SPLIT_NAMES

# How many photos of each label to take at one place.
GOALS = {"train": 10, "validation": 5, "test": 10}

# Large enough to look at and to try other model sizes later, small enough to copy.
SAVED_SIZE = 480


class PhotoAlbum:
    """The photos of one place, inside the folder with all photos."""

    def __init__(self, root: Path, split: str, place: str) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split {split!r}; choose from {', '.join(SPLIT_NAMES)}")
        if not re.fullmatch(r"[a-z0-9-]+", place):
            raise ValueError("a place name may only have small letters, digits and dashes")
        for other in SPLIT_NAMES:
            if other != split and self._find(root, other, "*", place):
                raise ValueError(
                    f"{place!r} already has {other} photos. Use another spot, with another "
                    f"name, for {split}. Otherwise the test would not be a fair one."
                )
        self.root, self.split, self.place = root, split, place
        self._saved: list[Path] = []  # by this program run, so undo touches nothing older

    @staticmethod
    def _find(root: Path, split: str, label: str, place: str) -> list[Path]:
        return sorted(root.glob(f"{split}/{label}/{place}_[0-9][0-9][0-9][0-9].png"))

    def count(self, label: str) -> int:
        return len(self._find(self.root, self.split, label, self.place))

    def save(self, image: np.ndarray, label: str) -> Path:
        """Save an RGB photo under the next free number. Never overwrites one."""
        if label not in ANSWER_NAMES:
            raise ValueError(f"unknown label {label!r}")
        used = self._find(self.root, self.split, label, self.place)
        number = int(used[-1].stem.rsplit("_", 1)[1]) + 1 if used else 0
        path = self.root / self.split / label / f"{self.place}_{number:04d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        scale = SAVED_SIZE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        Image.fromarray(image).save(path)
        self._saved.append(path)
        return path

    def undo(self) -> Path | None:
        """Delete the photo taken last, if this program run took one."""
        if not self._saved:
            return None
        path = self._saved.pop()
        path.unlink(missing_ok=True)
        return path


def summarize(root: Path) -> dict[str, dict[str, int]]:
    """Number of photos per split and label."""
    return {
        split: {label: len(list((root / split / label).glob("*.png"))) for label in ANSWER_NAMES}
        for split in SPLIT_NAMES
    }
