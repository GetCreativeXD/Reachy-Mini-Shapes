"""Show the camera live in a window, so you can line up a shape before it is judged."""

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .base import ImageSource

VIEW_SIZE = 600  # pixels on your screen; the picture for the model does not depend on it
BAR = 70  # height of the text strip under the picture
ESCAPE = 27


class PreviewSource(ImageSource):
    """Wraps a camera and is a source itself, so the app does not notice the window.

    read() waits for the space key, saves the picture and returns it. It returns None, "no
    more pictures", when you press q or close the window.

    Two settings are for a conversation (shape_ai.speech). read() also returns as soon as
    question_ready() gives True. And with on_space, the space key calls that function, for
    example to start listening, and does not take the picture yet.

    A spoken question ends with a second of quiet, and by then people have often put the object
    down. So the first picture for which is_speaking() gives True is kept, and is the answer.

    Saving matters: when an answer is strange, only the picture itself can tell you why.
    """

    WINDOW = "What the camera sees"

    def __init__(
        self,
        camera: ImageSource,
        folder: Path,
        question_ready: Callable[[], bool] = lambda: False,
        on_space: Callable[[], None] | None = None,
        is_speaking: Callable[[], bool] = lambda: False,
    ) -> None:
        self.camera = camera
        self.folder = folder  # the pictures can show your home: keep it out of git
        self.question_ready = question_ready
        self.on_space = on_space
        self.is_speaking = is_speaking
        self.help_line = "Space: judge this picture    Q: stop"
        self.answer = "Hold a shape inside the box"

    def read(self) -> np.ndarray | None:
        kept: np.ndarray | None = None  # from the moment the question began
        for image in self.camera:
            cv2.imshow(self.WINDOW, draw_view(image, (self.answer, self.help_line)))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ESCAPE) or window_closed(self.WINDOW):
                return None
            space = key == ord(" ")
            if space and self.on_space:
                self.on_space()
                space = False
            ready = self.question_ready()
            if self.is_speaking():
                kept = image if kept is None else kept
            elif not ready:  # nobody speaks, or it was not a question after all
                kept = None
            if space or ready:
                image = image if kept is None else kept
                self.name = str(self._save(image))
                return image
        return None

    def _save(self, image: np.ndarray) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}.png"
        Image.fromarray(image).save(path)
        return path

    def close(self) -> None:
        self.camera.close()
        cv2.destroyAllWindows()


def window_closed(window: str) -> bool:
    return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1


def draw_view(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """The picture for the screen: mirrored, with a guide box and up to two lines of text.

    None of this is on the saved picture or on the one the model sees.
    """
    view = cv2.resize(image[:, ::-1], (VIEW_SIZE, VIEW_SIZE))  # mirrored, easier to aim
    # The shape should be inside the box, and about half as wide as the picture.
    edge = VIEW_SIZE // 8
    cv2.rectangle(view, (edge, edge), (VIEW_SIZE - edge, VIEW_SIZE - edge), (255, 255, 255), 1)
    bar = np.zeros((BAR, VIEW_SIZE, 3), dtype=np.uint8)
    for line, y in zip(lines, (28, 56)):
        cv2.putText(bar, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return cv2.cvtColor(np.vstack([view, bar]), cv2.COLOR_RGB2BGR)  # OpenCV shows BGR
