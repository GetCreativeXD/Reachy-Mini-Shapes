"""Checks for the live camera window, with a fake camera, window and keyboard."""

from pathlib import Path

import numpy as np
import pytest

from shape_ai.app.outputs import PreviewOutput
from shape_ai.app.result import ShapeResult
from shape_ai.data.build import load_image
from shape_ai.sources import ImageSource, PreviewSource, preview

NOTHING = 255  # what waitKey gives when no key is pressed


class CountingCamera(ImageSource):
    """Every frame has one color: 1, 2, 3... so we can tell which one was used."""

    frame = 0
    closed = False

    def read(self) -> np.ndarray:
        self.frame += 1
        return np.full((48, 48, 3), self.frame, dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def press(monkeypatch: pytest.MonkeyPatch):
    """Choose the keys that will be pressed, one per frame."""

    def choose(*keys: int) -> None:
        coming = iter(keys)
        monkeypatch.setattr(preview.cv2, "imshow", lambda name, view: None)
        monkeypatch.setattr(preview.cv2, "waitKey", lambda wait: next(coming))
        monkeypatch.setattr(preview.cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(preview, "window_closed", lambda window: False)

    return choose


def test_space_returns_and_saves_the_picture_on_screen(tmp_path: Path, press):
    press(NOTHING, NOTHING, ord(" "), ord(" "), ord("q"))
    camera = CountingCamera()
    with PreviewSource(camera, tmp_path) as source:
        image = source.read()
        assert image[0, 0, 0] == 3  # the frame shown when space was pressed
        assert np.array_equal(load_image(Path(source.name)), image)
        assert source.read()[0, 0, 0] == 4
        assert source.read() is None  # q
    assert camera.closed
    assert len(list(tmp_path.glob("*.png"))) == 2


def test_closing_the_window_stops(tmp_path: Path, press, monkeypatch: pytest.MonkeyPatch):
    press(NOTHING)
    monkeypatch.setattr(preview, "window_closed", lambda window: True)
    assert PreviewSource(CountingCamera(), tmp_path).read() is None
    assert not list(tmp_path.iterdir())


def test_the_answer_appears_in_the_window(tmp_path: Path):
    source = PreviewSource(CountingCamera(), tmp_path)
    PreviewOutput(source).show(
        ShapeResult("picture", "circle", "circle", 0.97, (), "I see a circle.")
    )
    assert source.answer == "I see a circle. (circle, 97%)"
