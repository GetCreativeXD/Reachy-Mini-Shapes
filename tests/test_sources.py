"""Tests for the image sources. Run with: python -m pytest tests/test_sources.py

No webcam is needed: a small fake camera stands in for the real one.
"""

import numpy as np
from PIL import Image
import pytest

from shape_ai.sources import (
    FileSource,
    ImageSource,
    RobotCameraSource,
    SourceError,
    UnreadableImageError,
    WebcamSource,
)

RED = (255, 0, 0)


def save_image(path, color=RED, size=(8, 6)):
    Image.new("RGB", size, color).save(path)
    return path


# --- Files -------------------------------------------------------------------


def test_file_follows_the_promise(tmp_path):
    with FileSource(save_image(tmp_path / "red.png")) as source:
        image = source.read()
        assert image.dtype == np.uint8
        assert image.shape == (6, 8, 3)  # height comes first
        assert tuple(image[0, 0]) == RED
        assert source.read() is None


def test_folder_is_read_in_name_order_and_skips_other_files(tmp_path):
    save_image(tmp_path / "b.png", (2, 2, 2))
    save_image(tmp_path / "a.PNG", (1, 1, 1))
    (tmp_path / "labels.csv").write_text("not an image")
    assert [image[0, 0, 0] for image in FileSource(tmp_path)] == [1, 2]


def test_transparent_background_becomes_white(tmp_path):
    drawing = Image.new("RGBA", (4, 4), (0, 0, 0, 0))  # invisible black
    drawing.putpixel((1, 1), (0, 0, 0, 255))  # one visible black pixel
    drawing.save(tmp_path / "shape.png")
    image = FileSource(tmp_path / "shape.png").read()
    assert tuple(image[0, 0]) == (255, 255, 255)
    assert tuple(image[1, 1]) == (0, 0, 0)


def test_sideways_phone_photo_is_turned(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # the orientation note: "turn me a quarter"
    Image.new("RGB", (8, 6)).save(tmp_path / "phone.jpg", exif=exif)
    assert FileSource(tmp_path / "phone.jpg").read().shape == (8, 6, 3)


def test_file_problems_give_clear_errors(tmp_path):
    with pytest.raises(SourceError, match="No such file"):
        FileSource(tmp_path / "missing.png")
    with pytest.raises(SourceError, match="No images"):
        FileSource(tmp_path)
    (tmp_path / "broken.png").write_text("this is not a picture")
    with pytest.raises(SourceError, match="Could not read"):
        FileSource(tmp_path / "broken.png").read()


def test_a_broken_picture_does_not_end_the_folder(tmp_path):
    (tmp_path / "a.png").write_text("this is not a picture")
    save_image(tmp_path / "b.png")
    source = FileSource(tmp_path)
    with pytest.raises(UnreadableImageError):
        source.read()
    assert source.name.endswith("a.png")
    assert source.read() is not None
    assert source.name.endswith("b.png")


# --- Webcam ------------------------------------------------------------------


class FakeCamera:
    """Acts like cv2.VideoCapture: gives solid red frames in OpenCV's BGR order."""

    def __init__(self, opens=True, frames=100):
        self.opens = opens
        self.frames = frames
        self.released = False

    def isOpened(self):
        return self.opens

    def read(self):
        if self.frames == 0:
            return False, None
        self.frames -= 1
        return True, np.full((6, 8, 3), (0, 0, 255), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def use_camera(monkeypatch):
    """Make WebcamSource open the fake camera we hand it."""

    def install(camera):
        monkeypatch.setattr("cv2.VideoCapture", lambda index: camera)
        return camera

    return install


def test_webcam_gives_rgb_and_switches_off(use_camera):
    camera = use_camera(FakeCamera())
    with WebcamSource() as source:
        image = source.read()
        assert image.shape == (6, 6, 3)  # the middle square of an 8x6 frame
        assert tuple(image[0, 0]) == RED
    assert camera.released


def test_webcam_problems_give_clear_errors(use_camera):
    camera = use_camera(FakeCamera(opens=False))
    with pytest.raises(SourceError, match="Could not open webcam"):
        WebcamSource()
    assert camera.released

    use_camera(FakeCamera(frames=0))
    with WebcamSource() as source, pytest.raises(SourceError, match="stopped"):
        source.read()


# --- Robot and interface -----------------------------------------------------


def test_robot_camera_says_it_is_not_available():
    assert issubclass(RobotCameraSource, ImageSource)
    with pytest.raises(SourceError, match="not available yet"):
        RobotCameraSource()


def test_a_source_without_read_is_refused():
    class Forgetful(ImageSource):
        pass

    with pytest.raises(TypeError):
        Forgetful()
