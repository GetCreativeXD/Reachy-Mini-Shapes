"""Read images from one file, or from every image in a folder."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .base import ImageSource, SourceError, UnreadableImageError

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FileSource(ImageSource):
    """Deliver images in file name order. Subfolders are not searched."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path).expanduser()  # turns "~" into your home folder
        if path.is_dir():
            self.paths = sorted(
                file for file in path.iterdir() if file.suffix.lower() in IMAGE_SUFFIXES
            )
            if not self.paths:
                raise SourceError(f"No images directly inside the folder: {path}")
        elif path.is_file():
            self.paths = [path]
        else:
            raise SourceError(f"No such file or folder: {path}")
        self._next = 0

    def read(self) -> np.ndarray | None:
        if self._next >= len(self.paths):
            return None
        path = self.paths[self._next]
        self._next += 1
        self.name = str(path)
        return load_rgb(path)


def load_rgb(path: Path) -> np.ndarray:
    """Load one image file as RGB uint8, fixing two common surprises."""
    try:
        with Image.open(path) as file:
            # Phones often save a photo sideways plus a note saying "turn me".
            image = ImageOps.exif_transpose(file)
            if image.has_transparency_data:
                # Transparent pixels still store a hidden color, often black. A
                # black shape would vanish, so put the image on white paper.
                image = image.convert("RGBA")
                paper = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(paper, image)
            return np.array(image.convert("RGB"))
    except OSError as error:  # Pillow's "not an image" error is an OSError too
        raise UnreadableImageError(f"Could not read {path} as an image: {error}") from error
