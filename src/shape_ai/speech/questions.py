"""Where questions come from: typed in the terminal, spoken, or the space bar.

The rest of the program only gets text, so it cannot tell a spoken question from a typed one.
"""

from collections.abc import Callable
import select
import sys
import time

from .microphone import Microphone, has_speech
from .speaker import Speaker
from .transcriber import Transcriber

SPACE_QUESTION = "What shape do you see?"


def line_waiting() -> bool:
    """Is a line waiting in the terminal? Looks without waiting (Mac and Linux only)."""
    return bool(select.select([sys.stdin], [], [], 0)[0])


def read_line() -> str:
    """The next typed line. Control-D, which ends the input, counts as "quit"."""
    return sys.stdin.readline() or "quit"


class Questions:
    """Collects one question at a time.

    Without a microphone, only typing works. With one, an empty line starts listening.
    """

    def __init__(
        self,
        speaker: Speaker,
        microphone: Microphone | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self.speaker = speaker
        self.microphone = microphone
        self.transcriber = transcriber
        self.tell: Callable[[str], None] = print  # for messages such as "Listening..."
        self.listening = False
        self._question: str | None = None

    def ready(self) -> bool:
        """Is there a question? Never waits long, so a camera window can keep moving."""
        if self.listening:
            if self.microphone.finished:
                self._finish_listening()
        elif self._question is None and line_waiting():
            self._typed(read_line())
        return self._question is not None

    def is_speaking(self) -> bool:
        """Has somebody begun to ask a question aloud?"""
        return self.listening and has_speech(self.microphone.levels)

    def take(self) -> str:
        """The question from ready(). After this, the next one can come."""
        question, self._question = self._question, None
        return question or ""

    def wait(self) -> str:
        """Wait for the next question. For a picture file, where no window must move."""
        while self._question is None:
            if not self.listening:
                self._typed(read_line())
            elif self.microphone.finished:
                self._finish_listening()
            else:
                time.sleep(0.05)
        return self.take()

    def space_pressed(self) -> None:
        """Space in the camera window: listen, or ask the usual question if we cannot."""
        if self.microphone:
            self._listen()
        else:
            print(SPACE_QUESTION)
            self._question = SPACE_QUESTION

    def close(self) -> None:
        if self.microphone:
            self.microphone.stop()

    def _typed(self, line: str) -> None:
        if self.microphone and not line.strip():
            self._listen()
        else:
            self._question = line

    def _listen(self) -> None:
        if self.listening:
            return
        self.speaker.stop()  # or the microphone would hear our own voice
        self.microphone.start()
        self.listening = True
        self.tell("Listening...")

    def _finish_listening(self) -> None:
        self.listening = False
        recording = self.microphone.stop()
        if not recording.any():  # exactly zero, everywhere: not even the noise of a room
            self.tell(
                "The microphone is off. On a Mac, allow your terminal app in System Settings > "
                "Privacy & Security > Microphone, then restart it."
            )
        # Whisper always tries to write something, and invents words when it hears only noise.
        # So it only gets a recording in which somebody spoke.
        elif not has_speech(self.microphone.levels):
            self.tell("I heard nothing. Try again, a little louder.")
        else:
            self._question = self.transcriber.text(recording)
            print(f"You said: {self._question}")
