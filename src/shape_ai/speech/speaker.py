"""Say a sentence aloud (text-to-speech), with the voice your computer already has.

A Mac has the command "say", and Linux can have "espeak-ng". We start that program and pass
it the sentence. Nothing has to be installed on a Mac, and no text goes to the internet.
"""

import shutil
import subprocess
import sys


def find_voice() -> str | None:
    """The speech program of this computer, or None when it has none we know."""
    names = ("say",) if sys.platform == "darwin" else ("espeak-ng", "espeak")
    return next((path for name in names if (path := shutil.which(name))), None)


class Speaker:
    """Speaks in the background, so the camera window keeps moving during an answer.

    The robot can get its own class in step 09. It needs the same three methods.
    """

    def __init__(self, program: str | None) -> None:
        self.program = program  # None: stay silent, the answers are still printed
        self._speaking: subprocess.Popen | None = None

    def say(self, text: str) -> None:
        """Start speaking. A sentence that is still being spoken is cut off."""
        self.stop()
        if self.program:
            # A list and not one string: the text can never be run as a command.
            self._speaking = subprocess.Popen([self.program, text])

    def wait(self) -> None:
        """Wait until the sentence is finished."""
        if self._speaking:
            self._speaking.wait()
            self._speaking = None

    def stop(self) -> None:
        if self._speaking:
            self._speaking.terminate()  # does nothing if it has already finished
            self.wait()
