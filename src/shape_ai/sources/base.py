"""The promise every image source makes.

The rest of the project only uses what is defined here, so it cannot tell a
file from a webcam. That is what lets us plug in the robot camera later without
changing the model code.

The promise: read() returns an RGB image as a NumPy array of whole numbers from
0 to 255 (uint8), with shape (height, width, 3). The 3 is red, green, blue.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Self

import numpy as np


class SourceError(RuntimeError):
    """An image could not be delivered. The message says what to do about it."""


class UnreadableImageError(SourceError):
    """This one picture is damaged, but the next one from the source may be fine."""


class ImageSource(ABC):
    """Base class. "ABC" means Python refuses a source that has no read().

    Use a source in a "with" block, so a camera is always switched off after:

        with FileSource("photo.png") as source:
            image = source.read()
    """

    # What the last picture from read() is called, for messages to people. The model
    # never sees it, or it could "cheat" by reading "circle_0340.png".
    name: str = "picture"

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return the next image, or None when there are no more.

        Raises SourceError when something goes wrong.
        """

    def close(self) -> None:
        """Release the camera. Sources that hold nothing open can skip this."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[np.ndarray]:
        """Allow "for image in source". A webcam never runs out, so use break."""
        while (image := self.read()) is not None:
            yield image
