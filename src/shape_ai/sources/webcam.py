"""Read live images from a webcam, using OpenCV."""

import cv2
import numpy as np

from shape_ai.data.preprocess import center_square

from .base import ImageSource, SourceError

# The first frames are often dark while the camera adjusts to the light.
WARMUP_FRAMES = 10


class WebcamSource(ImageSource):
    """Deliver the middle square of webcam frames until you stop asking.

    Index 0 is the first camera. The cropping happens here, so the photos you train on
    and the pictures the app sees are always cut in the same way.
    """

    def __init__(self, index: int = 0, warmup_frames: int = WARMUP_FRAMES) -> None:
        self.name = f"webcam {index}"
        self._camera = cv2.VideoCapture(index)
        if not self._camera.isOpened():
            self.close()
            raise SourceError(
                f"Could not open webcam {index}. Check that it is connected and that "
                "no other app is using it. On a Mac, also allow your terminal app in "
                "System Settings > Privacy & Security > Camera, then restart it."
            )
        for _ in range(warmup_frames):
            self._camera.read()

    def read(self) -> np.ndarray:
        ok, frame = self._camera.read()
        if not ok:
            raise SourceError("The webcam stopped sending images.")
        # OpenCV stores colors as blue, green, red. Without this line, a red
        # triangle would reach the model as a blue one.
        return cv2.cvtColor(center_square(frame), cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self._camera.release()
