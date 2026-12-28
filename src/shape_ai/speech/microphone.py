"""Record one spoken question, and notice by itself when you have finished speaking.

Sound reaches the computer as a long row of numbers, 16,000 each second. Large numbers are
loud, numbers near zero are quiet. We cut the row into blocks of 0.05 seconds and keep one
loudness ("level") per block. Those few numbers are enough to hear where speech ends.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000  # numbers per second. Whisper was trained on this rate
BLOCKS_PER_SECOND = 20
BLOCK_SIZE = SAMPLE_RATE // BLOCKS_PER_SECOND

# All in blocks, so 20 is one second.
IGNORED = 5  # the start, where you hear the key you just pressed
SHORTEST_SPEECH = 3
PAUSE = 20  # this much quiet after speech means you have finished
WAIT_FOR_SPEECH = 100
LONGEST = 200

QUIETEST_SPEECH = 0.01  # levels go from 0 to 1; normal speech is around 0.03 to 0.2
ABOVE_ROOM = 3  # speech must be this many times louder than the room


class SpeechError(RuntimeError):
    """Listening is not possible. The message says what to do about it."""


def loud_blocks(levels: Sequence[float]) -> np.ndarray:
    """The positions of the blocks that sound like speech."""
    heard = np.array(levels[IGNORED:])
    if not len(heard):
        return heard
    # The quiet moments tell us how noisy the room is. A loud fan raises the limit.
    room = np.percentile(heard, 10)
    limit = max(QUIETEST_SPEECH, ABOVE_ROOM * room)
    return np.flatnonzero(heard > limit) + IGNORED


def has_speech(levels: Sequence[float]) -> bool:
    return len(loud_blocks(levels)) >= SHORTEST_SPEECH


def question_ended(levels: Sequence[float]) -> bool:
    """Has the person finished, or said nothing for too long?"""
    if len(levels) >= LONGEST:
        return True
    if not has_speech(levels):
        return len(levels) >= WAIT_FOR_SPEECH
    quiet_since = loud_blocks(levels)[-1] + 1
    return bool(len(levels) - quiet_since >= PAUSE)


class Microphone:
    """Records in the background: start(), wait until `finished`, then stop()."""

    def __init__(self) -> None:
        try:
            import sounddevice  # only loaded when you want to use the microphone
        except (ImportError, OSError) as error:  # OSError: its sound library is missing
            raise SpeechError(
                "The microphone needs the package sounddevice. Run: "
                f"python -m pip install -r requirements.txt ({error})"
            ) from error
        self._sound = sounddevice
        self._stream: Any = None
        self._blocks: list[np.ndarray] = []
        self.levels: list[float] = []

    def start(self) -> None:
        self._blocks, self.levels = [], []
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

    @property
    def finished(self) -> bool:
        return question_ended(self.levels)

    def stop(self) -> np.ndarray:
        """Switch the microphone off and return the recording. The sound is not saved."""
        if self._stream:
            self._stream.close()
            self._stream = None
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
