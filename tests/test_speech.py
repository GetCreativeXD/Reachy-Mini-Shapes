"""Checks for the conversation. No sound is made: a fake voice remembers the sentences."""

import io
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image
import pytest

from shape_ai.app.result import ShapeResult
from shape_ai.describe.describer import Description
from shape_ai.search.store import Example, Match
from shape_ai.sources import ImageSource, PreviewSource, preview
from shape_ai.speech import speaker as speaker_module
from shape_ai.speech.commands import Command, Intent, parse
from shape_ai.speech.conversation import Conversation
from shape_ai.speech.questions import Questions
from shape_ai.speech.replies import picture_reply
from shape_ai.speech.speaker import Speaker, find_voice

SCRIPT = Path(__file__).parents[1] / "scripts" / "talk.py"
PICTURE = np.zeros((12, 16, 3), np.uint8)


def match(label: str) -> Match:
    return Match(Example(f"{label}.png", label, label), 0.9)


def result(shape: str | None, best_guess: str, confidence: float, *labels: str) -> ShapeResult:
    message = f"I see a {shape}." if shape else "I'm not sure."
    return ShapeResult("p", shape, best_guess, confidence, tuple(map(match, labels)), message)


TRIANGLE = result("triangle", "triangle", 0.973, "triangle", "triangle", "square")
MAYBE_SQUARE = result(None, "square", 0.45)
STRANGE = result(None, "unknown", 0.99)


class FakeApp:
    """Stands in for ShapeApp and counts how often the model is used."""

    def __init__(self, answer: ShapeResult = TRIANGLE) -> None:
        self.answer = answer
        self.used = 0

    def recognize(self, image: np.ndarray, picture: str = "picture") -> ShapeResult:
        self.used += 1
        return self.answer


class FakeVoice(Speaker):
    def __init__(self) -> None:
        super().__init__(None)
        self.said: list[str] = []

    def say(self, text: str) -> None:
        self.said.append(text)


# --- What does the question mean? --------------------------------------------


@pytest.mark.parametrize(
    ("question", "command"),
    [
        ("What shape do you see?", Command(Intent.WHAT_SHAPE)),
        ("What shape is this?", Command(Intent.WHAT_SHAPE)),
        ("what's this", Command(Intent.DESCRIBE)),
        ("What am I holding?", Command(Intent.DESCRIBE)),
        ("Is it a square or a rectangle?", Command(Intent.WHAT_SHAPE)),
        ("Describe the object.", Command(Intent.DESCRIBE)),
        ("Find a triangle.", Command(Intent.FIND, "triangle")),
        ("SEARCH FOR CIRCLES!", Command(Intent.FIND, "circle")),
        ("Is this a square?", Command(Intent.FIND, "square")),
        ("Find a star", Command(Intent.FIND, None)),
        ("Search for similar examples.", Command(Intent.SIMILAR)),
        ("Find similar triangles", Command(Intent.SIMILAR)),
        ("What can you do?", Command(Intent.HELP)),
        ("Bye!", Command(Intent.QUIT)),
        ("What time is it?", Command(Intent.NOT_UNDERSTOOD)),
        ("Move your head to the left", Command(Intent.NOT_UNDERSTOOD)),
        ("", Command(Intent.NOT_UNDERSTOOD)),
    ],
)
def test_questions_become_commands(question: str, command: Command):
    assert parse(question) == command


# --- What is the answer? -----------------------------------------------------


@pytest.mark.parametrize(
    ("command", "seen", "expected"),
    [
        (Command(Intent.WHAT_SHAPE), TRIANGLE, "I see a triangle."),
        (Command(Intent.WHAT_SHAPE), MAYBE_SQUARE, "I'm not sure."),
        (
            Command(Intent.DESCRIBE),
            TRIANGLE,
            "I see a triangle. A triangle has three straight sides and three corners. "
            "I am 97 percent sure.",
        ),
        (
            Command(Intent.DESCRIBE),
            MAYBE_SQUARE,
            "I'm not sure. My best guess is a square, but I am only 45 percent sure.",
        ),
        (
            Command(Intent.DESCRIBE),
            STRANGE,
            "I'm not sure. It is probably none of the four shapes I know.",
        ),
        (Command(Intent.FIND, "triangle"), TRIANGLE, "Yes, I see a triangle."),
        (Command(Intent.FIND, "circle"), TRIANGLE, "No, I see a triangle, not a circle."),
        (
            Command(Intent.FIND, "square"),
            MAYBE_SQUARE,
            "I'm not sure, so I can't say if it is a square.",
        ),
        (
            Command(Intent.SIMILAR),
            TRIANGLE,
            "I see a triangle. The most similar pictures I know show 2 triangles and 1 square.",
        ),
        (Command(Intent.SIMILAR), STRANGE, "I have no stored pictures to compare with."),
    ],
)
def test_answers_are_fixed(command: Command, seen: ShapeResult, expected: str):
    assert picture_reply(command, seen) == expected


def test_never_claims_to_be_100_percent_sure():
    seen = result("circle", "circle", 1.0)
    assert "99 percent" in picture_reply(Command(Intent.DESCRIBE), seen)


def test_similar_examples_cannot_change_the_shape():
    seen = result("circle", "circle", 0.9, "square", "square", "square")
    assert picture_reply(Command(Intent.SIMILAR), seen).startswith("I see a circle.")


# --- Question in, spoken answer out ------------------------------------------


def test_the_answer_is_spoken_and_examples_come_only_when_asked():
    voice = FakeVoice()
    conversation = Conversation(FakeApp(), voice)
    assert conversation.ask("What shape do you see?", PICTURE).examples == ()
    assert len(conversation.ask("Search for similar examples", PICTURE).examples) == 3
    assert voice.said[0] == "I see a triangle."


def test_the_model_only_works_when_the_picture_matters():
    app = FakeApp()
    conversation = Conversation(app, FakeVoice())
    for question in ("help", "blah", "find a star"):
        assert not conversation.ask(question, PICTURE).finished
    assert conversation.ask("quit", PICTURE).finished
    assert app.used == 0


# --- The voice ---------------------------------------------------------------


def test_a_new_sentence_cuts_off_the_old_one(tmp_path: Path):
    # A stand-in for "say" that takes 30 seconds for every sentence.
    program = tmp_path / "slow"
    program.write_text("#!/bin/sh\nexec sleep 30\n")
    program.chmod(0o755)
    speaker = Speaker(str(program))
    speaker.say("first")
    first = speaker._speaking
    speaker.say("second")
    assert first.poll() is not None  # it has ended
    speaker.stop()
    assert speaker._speaking is None


def test_a_mac_uses_say(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(speaker_module.sys, "platform", "darwin")
    monkeypatch.setattr(speaker_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert find_voice() == "/usr/bin/say"


# --- Questions by microphone -------------------------------------------------


class FakeMicrophone:
    """Has heard everything at once."""

    def __init__(self, recording: float = 0.1, hears_speech: bool = True) -> None:
        self.recording = np.full(10, recording, np.float32)
        self.hears_speech = hears_speech
        self.finished = self.all_quiet = True
        self.started = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> np.ndarray:
        return self.recording

    def question(self) -> np.ndarray:
        return self.recording


class FakeTranscriber:
    """Hears these texts, one after the other. The last one stays."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts or ["Find a circle."])

    def text(self, recording: np.ndarray) -> str:
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


class FakeUnderstander:
    """Everything with "tell" or "stop" is a question, "tell" most surely."""

    def score(self, sentence: str, alone: bool = True) -> float:
        if "stop" in sentence.lower():
            return 0.7 if alone else 0.0
        return 0.9 if "tell" in sentence.lower() else 0.0


def listening(microphone: FakeMicrophone, *texts: str) -> tuple[Questions, list[str]]:
    questions = Questions(FakeVoice(), microphone, FakeTranscriber(*texts))
    questions.understander = FakeUnderstander()
    told: list[str] = []
    questions.tell = told.append
    questions.space_pressed()
    return questions, told


def test_an_empty_line_starts_listening(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    microphone = FakeMicrophone()
    assert Questions(FakeVoice(), microphone, FakeTranscriber()).wait() == "Find a circle."
    assert microphone.started == 1


def test_typing_still_works_with_a_microphone(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("help\n"))
    microphone = FakeMicrophone()
    assert Questions(FakeVoice(), microphone, FakeTranscriber()).wait() == "help\n"
    assert microphone.started == 0


def test_the_window_keeps_moving_while_you_speak():
    microphone = FakeMicrophone()
    microphone.finished = False
    questions = Questions(FakeVoice(), microphone, FakeTranscriber())
    questions.space_pressed()
    questions.space_pressed()  # pressing twice does not start twice
    assert not questions.ready()
    microphone.finished = True
    assert questions.ready()
    assert questions.take() == "Find a circle."
    assert microphone.started == 1


@pytest.mark.parametrize(
    ("microphone", "message"),
    [(FakeMicrophone(hears_speech=False), "heard no question"), (FakeMicrophone(0.0), "Privacy")],
)
def test_silence_is_explained_and_never_becomes_a_question(microphone, message: str):
    questions, told = listening(microphone)
    assert not questions.ready()
    assert message in told[-1]


def test_stray_words_around_a_question_are_dropped():
    # This is what the program heard in one of Ben's tests.
    questions, _ = listening(FakeMicrophone(), "Test reps. Tell me more about it. Nope.")
    assert questions.ready()
    assert questions.take() == "Tell me more about it."


def test_it_listens_on_after_talk_that_was_not_for_the_robot():
    microphone = FakeMicrophone()
    questions, told = listening(
        # Each recording is heard twice: the voice in front, and then everybody.
        microphone, "Dinner is ready.", "Dinner is ready.", "Tell me about this."
    )
    assert not questions.ready()
    assert questions.listening and "Still listening" in told[-1]
    assert questions.ready()
    assert questions.take() == "Tell me about this."
    assert microphone.started == 2


def test_a_television_does_not_keep_it_listening_forever():
    microphone = FakeMicrophone()
    questions, told = listening(microphone, "Dinner is ready.")
    while questions.listening:
        assert not questions.ready()
    assert microphone.started == 3
    assert "Start again" in told[-1]


def test_a_softer_voice_is_heard_when_the_loud_one_asked_nothing():
    microphone = FakeMicrophone()
    microphone.all_quiet = False
    questions, _ = listening(microphone, "Dinner is ready.", "Tell me about this.")
    assert not questions.ready()  # the softer voice is still talking
    microphone.all_quiet = True
    assert questions.ready()
    assert microphone.started == 1


def test_stop_only_counts_when_it_is_all_you_said():
    questions, _ = listening(FakeMicrophone())
    assert questions.pick_question("Stop.") == "Stop."
    assert questions.pick_question("Nope. Stop.") is None


# --- The command -------------------------------------------------------------


@pytest.fixture
def run_talk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Run scripts/talk.py with typed lines, a fake app and no sound."""

    def run(typed: str, *arguments: object) -> int:
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--mute", "--short", *map(str, arguments)])
        monkeypatch.setattr(sys, "stdin", io.StringIO(typed))
        monkeypatch.setattr("shape_ai.app.build.build_app", lambda config: FakeApp())
        with pytest.raises(SystemExit) as stopped:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        return stopped.value.code

    return run


def test_talk_about_a_file(run_talk, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    path = tmp_path / "a.png"
    Image.fromarray(PICTURE).save(path)
    # The input ends without "quit", as with Control-D.
    assert run_talk("What shape do you see?\nfind similar examples\n", path) == 0
    shown = capsys.readouterr().out
    assert "Robot: I see a triangle." in shown
    assert "square.png" in shown
    assert "Goodbye" in shown


def test_talk_explains_a_folder_and_a_missing_file(
    run_talk, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert run_talk("", tmp_path) == 1
    assert "not a folder" in capsys.readouterr().err
    assert run_talk("", tmp_path / "missing.png") == 1
    assert "No such file" in capsys.readouterr().err


class OneColorCamera(ImageSource):
    def read(self) -> np.ndarray:
        return PICTURE


def test_talk_with_the_camera(
    run_talk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    # Frame 1: nothing. Frame 2: a typed question. Frame 3: the space bar. Then q.
    ready = iter([False, True, False])
    keys = iter([255, 255, ord(" "), ord("q")])
    shown: list[str] = []
    monkeypatch.setattr("select.select", lambda *_: ([1] if next(ready) else [], [], []))
    monkeypatch.setattr("shape_ai.sources.WebcamSource", OneColorCamera)
    monkeypatch.setattr(preview, "draw_view", lambda image, lines: shown.append(lines[0]))
    monkeypatch.setattr(preview, "window_closed", lambda window: False)
    monkeypatch.setattr(preview.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(preview.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(preview.cv2, "destroyAllWindows", lambda: None)

    assert run_talk("Find a circle\n", "--webcam", "--save-to", tmp_path) == 0
    text = capsys.readouterr().out
    assert "Robot: No, I see a triangle, not a circle." in text
    assert "Robot: I see a triangle." in text
    assert shown[-1] == "I see a triangle."  # the window shows the answer too
    assert len(list(tmp_path.glob("*.png"))) == 2  # one picture per question


def test_a_typed_question_takes_the_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(preview.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(preview.cv2, "waitKey", lambda _: 255)
    monkeypatch.setattr(preview, "window_closed", lambda window: False)
    source = PreviewSource(OneColorCamera(), tmp_path, question_ready=lambda: True)
    assert np.array_equal(source.read(), PICTURE)


# --- The long description ----------------------------------------------------


MUG = Match(Example("1.jpg", "a mug", "open-images"), 0.9)


class FakeDescriber:
    def describe(self, image: np.ndarray, result: ShapeResult) -> Description:
        return Description(f"A long description of a {result.shape}.", (MUG,))


def test_similar_examples_are_a_part_of_the_description():
    conversation = Conversation(FakeApp(), FakeVoice(), FakeDescriber())
    answers = [
        conversation.ask(question, PICTURE)
        for question in ("Describe the object", "Search for similar examples")
    ]
    assert answers[0] == answers[1]
    assert answers[0].examples == (MUG,)


def test_only_describe_uses_the_long_description():
    voice = FakeVoice()
    conversation = Conversation(FakeApp(), voice, FakeDescriber())
    conversation.ask("Describe the object", PICTURE)
    conversation.ask("What shape do you see?", PICTURE)
    assert voice.said == ["A long description of a triangle.", "I see a triangle."]


def test_a_spoken_question_uses_the_picture_from_its_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Ben put the cup down before the pause that ends a question was over."""

    class NumberedCamera(ImageSource):
        name = "numbered camera"
        number = 0

        def read(self) -> np.ndarray:
            self.number += 1
            return np.full((12, 16, 3), self.number, np.uint8)

    monkeypatch.setattr(preview.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(preview.cv2, "waitKey", lambda _: 255)
    monkeypatch.setattr(preview, "window_closed", lambda window: False)
    # Frame 1: quiet. 2 and 3: somebody speaks. 4: the question is understood. 5: typed.
    speaking = iter([False, True, True, False, False])
    ready = iter([False, False, False, True, True])
    source = PreviewSource(
        NumberedCamera(), tmp_path, lambda: next(ready), is_speaking=lambda: next(speaking)
    )
    assert source.read()[0, 0, 0] == 2
    assert source.read()[0, 0, 0] == 5  # the kept picture is not used again
