"""Turn a recording into text (speech-to-text) with Whisper, a ready-made model from OpenAI.

Whisper is a PyTorch network, like our own, but trained by others on a huge amount of speech.
It runs on this computer. Only the first run needs the internet, to download the model.
"""

import os
from pathlib import Path
from urllib.error import URLError

import numpy as np

from .microphone import SpeechError

# ".en" is for English only. "tiny.en" is faster and "small.en" slower; see docs/speech.md.
DEFAULT_MODEL = "base.en"

# Whisper reads this as the text just before the recording. It makes our own words more likely
# than words that only sound the same.
EXPECTED_WORDS = "What shape do you see? Find a circle, triangle, square or rectangle."


class Transcriber:
    def __init__(self, folder: Path, name: str = DEFAULT_MODEL) -> None:
        """Load the model from `folder`, or download it there the first time."""
        try:
            import certifi
            import whisper
        except ImportError as error:
            raise SpeechError(
                "Listening needs the package openai-whisper. Run: "
                "python -m pip install -r requirements.txt"
            ) from error
        # Python from python.org on a Mac may not know which websites to trust. The certifi
        # package has that list. Without it, the safe download would be refused.
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        try:
            self.model = whisper.load_model(name, device="cpu", download_root=str(folder))
        except URLError as error:
            raise SpeechError(
                f"Could not download the Whisper model. Is the internet on? ({error})"
            ) from error

    def text(self, recording: np.ndarray) -> str:
        """What was said. Expects 16,000 numbers per second, between -1 and 1."""
        # temperature=0 always picks the most likely word, so the same recording gives the
        # same text. fp16 is a shortcut for graphics cards, not for the processor.
        result = self.model.transcribe(
            recording.astype(np.float32),
            language="en",
            temperature=0,
            fp16=False,
            initial_prompt=EXPECTED_WORDS,
        )
        return result["text"].strip()
