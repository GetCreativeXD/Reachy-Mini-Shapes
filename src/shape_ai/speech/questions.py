"""Where questions come from: typed in the terminal, spoken, or the space bar.

The rest of the program only gets text, so it cannot tell a spoken question from a typed one.
"""

from collections.abc import Callable
import re
import select
import sys
import time

from .microphone import Microphone
from .speaker import Speaker
from .transcriber import Transcriber
from .understander import Understander

SPACE_QUESTION = "What shape do you see?"
MAYBE = 0.4  # how surely a sentence must be for the robot. Between this and 0.6 it asks back
TRIES = 3  # how often it listens on after hearing only talk that was not for the robot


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
        self.understander: Understander | None = None  # None: every sentence is a question
        self.tell: Callable[[str], None] = print  # for messages such as "Listening..."
        self.listening = False
        self._question: str | None = None
        self._tries = 0
        self._wait_for_all = False

    def ready(self) -> bool:
        """Is there a question? Never waits long, so a camera window can keep moving."""
        if self.listening:
            if self._has_finished():
                self._finish_listening()
        elif self._question is None and line_waiting():
            self._typed(read_line())
        return self._question is not None

    def is_speaking(self) -> bool:
        """Has somebody begun to ask a question aloud?"""
        return self.listening and self.microphone.hears_speech

    def take(self) -> str:
        """The question from ready(). After this, the next one can come."""
        question, self._question = self._question, None
        return question or ""

    def wait(self) -> str:
        """Wait for the next question. For a picture file, where no window must move."""
        while self._question is None:
            if not self.listening:
                self._typed(read_line())
            elif self._has_finished():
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
        self._tries = 0
        self._start("Listening...")

    def _has_finished(self) -> bool:
        return self.microphone.all_quiet if self._wait_for_all else self.microphone.finished

    def _start(self, message: str) -> None:
        self.microphone.start()
        self.listening = True
        self._wait_for_all = False
        self.tell(message)

    def _finish_listening(self) -> None:
        """The voice in front has finished. Was it a question? If not, who else is talking?"""
        # Whisper always tries to write something, and invents words when it hears only noise.
        # So it only gets a recording in which somebody spoke.
        text = ""
        if self.microphone.hears_speech and not self._wait_for_all:
            text = self.transcriber.text(self.microphone.question())
            self._question = self.pick_question(text)
            if self._question is None and not self.microphone.all_quiet:
                # Perhaps somebody further away is asking. Keep recording until they are done.
                self._wait_for_all = True
                return
        self.listening = False
        recording = self.microphone.stop()
        if self._question is None and self.microphone.hears_speech:
            text = self.transcriber.text(recording)  # everybody, not only the voice in front
            self._question = self.pick_question(text)

        if self._question is not None:
            print(f"You said: {self._question}")
        elif not recording.any():  # exactly zero, everywhere: not even the noise of a room
            self.tell(
                "The microphone is off. On a Mac, allow your terminal app in System Settings > "
                "Privacy & Security > Microphone, then restart it."
            )
        elif not self.microphone.hears_speech:
            self.tell("I heard no question. Try again, a little louder.")
        else:
            self._listen_on(text)

    def _listen_on(self, text: str) -> None:
        """That was not for the robot, so the question may still come."""
        print(f'Not a question for me: "{text}"')
        self._tries += 1
        if self._tries < TRIES:
            self._start("I heard talking, but no question for me. Still listening...")
        else:
            self.tell("I heard no question for me. Start again when you want to ask.")

    def pick_question(self, text: str) -> str | None:
        """The sentence that is meant for the robot, or None if there is none.

        "Test reps. Tell me more about it. Nope." gives "Tell me more about it."
        """
        if self.understander is None:
            return text
        sentences = [part.strip() for part in re.findall(r"[^.?!]+[.?!]*", text) if part.strip()]
        if not sentences:
            return None
        # "Stop." between other sentences was probably said to somebody else.
        scores = [self.understander.score(one, alone=len(sentences) == 1) for one in sentences]
        best = max(range(len(sentences)), key=scores.__getitem__)
        return sentences[best] if scores[best] >= MAYBE else None
