"""Record one spoken question, and notice by itself when it is over.

Sound reaches the computer as a long row of numbers, 16,000 each second. Large numbers are
loud, numbers near zero are quiet. We cut the row into small blocks. For each block we keep how
loud it is ("level") and how surely it is a voice. voice.py uses these to find the question.
"""

from typing import Any

import numpy as np

from .voice import (
    BLOCK_SIZE, SAMPLE_RATE, VoiceDetector, all_quiet, cut_question, has_speech, question_ended
)


class SpeechError(RuntimeError):
    """Listening is not possible. The message says what to do about it."""


class Microphone:
    """Records in the background: start(), wait until `finished`, then stop()."""

    def __init__(self) -> None:
        try:
            import sounddevice  # only loaded when you want to use the microphone

            self._detector = VoiceDetector()
        except (ImportError, OSError) as error:  # OSError: its sound library is missing
            raise SpeechError(
                "The microphone needs the packages sounddevice and pysilero-vad. Run: "
                f"python -m pip install -r requirements.txt ({error})"
            ) from error
        self._sound = sounddevice
        self._stream: Any = None
        self._blocks: list[np.ndarray] = []
        self.levels: list[float] = []
        self.voices: list[float] = []

    def start(self) -> None:
        self._blocks, self.levels, self.voices = [], [], []
        self._detector.reset()
        try:
            self._stream = self._sound.InputStream(
                samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=self._keep
            )
            self._stream.start()
        except self._sound.PortAudioError as error:
            raise SpeechError(f"Could not open the microphone: {error}") from error

    def _keep(self, block: np.ndarray, *_: object) -> None:
        """sounddevice calls this for every new block, while the program does other work."""
        samples = block[:, 0].copy()
        self._blocks.append(samples)
        # The usual measure of loudness: square, average, square root ("RMS").
        self.levels.append(float(np.sqrt(np.mean(samples**2))))
        self.voices.append(self._detector.voice(samples))  # takes less than 0.001 seconds

    @property
    def finished(self) -> bool:
        return question_ended(self.voices, self.levels)

    @property
    def all_quiet(self) -> bool:
        return all_quiet(self.voices)

    @property
    def hears_speech(self) -> bool:
        return has_speech(self.voices, self.levels)

    def question(self) -> np.ndarray:
        """Only the part of the recording with the voice in front. Works before stop() too."""
        return cut_question(self._recording(), self.voices, self.levels)

    def stop(self) -> np.ndarray:
        """Switch the microphone off and return the recording. The sound is not saved."""
        if self._stream:
            self._stream.close()
            self._stream = None
        return self._recording()

    def _recording(self) -> np.ndarray:
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
