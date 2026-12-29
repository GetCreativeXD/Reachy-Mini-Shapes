"""Find the voice that asks a question between everything else the microphone hears.

Loudness alone cannot do that: a running tap is loud too. So we ask two things about every small
block of sound:

1. Is it a voice? Silero VAD answers this. It is a small ready-made neural network that learned
   from many voices and noises ("VAD" means voice activity detection).
2. Is it in front? Whoever asks is usually louder than a television in the background. So voices
   much quieter than the loudest one do not count at first.

It does not matter whose voice it is: anybody may ask. Whether the words are a question for the
robot is decided later, in understander.py.
"""

from collections.abc import Sequence

import numpy as np

SAMPLE_RATE = 16_000  # numbers per second. Whisper and Silero VAD were trained on this rate
BLOCK_SIZE = 512  # Silero VAD wants blocks of exactly this size: 0.032 seconds
BLOCKS_PER_SECOND = SAMPLE_RATE / BLOCK_SIZE


def blocks(seconds: float) -> int:
    return round(seconds * BLOCKS_PER_SECOND)


SHORTEST_SPEECH = blocks(0.1)  # "Help" is short, a click is even shorter
PAUSE = blocks(1.0)  # this much time without the front voice means the question is over
WAIT_FOR_SPEECH = blocks(5.0)
LONGEST = blocks(10.0)
MARGIN = blocks(0.3)  # kept around a question, so soft first and last letters survive

VOICE = 0.5  # Silero VAD gives 0 (surely no voice) to 1 (surely a voice)
MUCH_QUIETER = 0.4  # of the loudest voice. Then it is probably the background


def front_voice(voices: Sequence[float], levels: Sequence[float]) -> np.ndarray:
    """The positions of the blocks with a voice in front, not in the background.

    voices  for every block, how surely it is a voice
    levels  for every block, how loud it is
    """
    size = min(len(voices), len(levels))  # the microphone may be adding a block right now
    voice, level = np.array(voices[:size]), np.array(levels[:size])
    is_voice = voice > VOICE
    if not is_voice.any():
        return np.zeros(0, dtype=int)
    # Not the very loudest block, because one bump of the table should not decide.
    loudest = np.percentile(level[is_voice], 90)
    return np.flatnonzero(is_voice & (level > MUCH_QUIETER * loudest))


def has_speech(voices: Sequence[float], levels: Sequence[float]) -> bool:
    return len(front_voice(voices, levels)) >= SHORTEST_SPEECH


def question_ended(voices: Sequence[float], levels: Sequence[float]) -> bool:
    """Has the person finished, or said nothing for too long?"""
    heard = len(voices)
    if heard >= LONGEST:
        return True
    front = front_voice(voices, levels)
    if len(front) < SHORTEST_SPEECH:
        return heard >= WAIT_FOR_SPEECH
    return bool(heard - 1 - front[-1] >= PAUSE)


def all_quiet(voices: Sequence[float]) -> bool:
    """Has everybody finished, also the softer voices? A television never does: then give up."""
    return len(voices) >= LONGEST or max(voices[-PAUSE:], default=0) <= VOICE


def cut_question(
    recording: np.ndarray, voices: Sequence[float], levels: Sequence[float]
) -> np.ndarray:
    """Only the part from the first word to the last. The rest cannot confuse Whisper."""
    front = front_voice(voices, levels)
    if not len(front):
        return recording[:0]
    start = max(0, front[0] - MARGIN)
    return recording[start * BLOCK_SIZE : (front[-1] + 1 + MARGIN) * BLOCK_SIZE]


class VoiceDetector:
    """Silero VAD. It remembers the sound before, so give it the blocks in order."""

    def __init__(self) -> None:
        from pysilero_vad import SileroVoiceActivityDetector

        self._network = SileroVoiceActivityDetector()

    def reset(self) -> None:
        """Forget the last recording."""
        self._network.reset()

    def voice(self, block: np.ndarray) -> float:
        """How surely is this a voice? Expects BLOCK_SIZE numbers between -1 and 1."""
        return self._network.process_samples(block.tolist())
