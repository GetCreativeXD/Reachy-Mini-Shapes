"""Placeholder for the Reachy Mini camera. It is filled in at step 09.

Notes for that step, to check on the real robot:
- The plan reads frames with ReachyMini().media.get_frame().
- The SDK documentation describes its camera frames as BGR, so read() will
  probably need the same BGR to RGB conversion as webcam.py.
- Cut out the middle square with center_square(), also like webcam.py.
"""

import numpy as np

from .base import ImageSource, SourceError


class RobotCameraSource(ImageSource):
    """Has the same shape as the other sources, but only says it is not ready."""

    def __init__(self) -> None:
        raise SourceError(
            "The Reachy Mini camera is not available yet. Use a file or webcam."
        )

    def read(self) -> np.ndarray:
        raise NotImplementedError  # never reached: __init__ always stops first
