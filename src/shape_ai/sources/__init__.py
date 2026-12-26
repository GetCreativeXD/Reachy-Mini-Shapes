"""Image sources: files and webcams now, the Reachy Mini camera later."""

from .base import ImageSource, SourceError
from .file import FileSource
from .robot import RobotCameraSource
from .webcam import WebcamSource

__all__ = [
    "FileSource",
    "ImageSource",
    "RobotCameraSource",
    "SourceError",
    "WebcamSource",
]
