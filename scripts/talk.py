"""Ask questions about a picture and hear the answers. You type, the computer speaks.

    python scripts/talk.py photo.png
    python scripts/talk.py --webcam
    python scripts/talk.py photo.png --mute

You can ask: "What shape do you see?", "Describe the object", "Find a triangle" and "Search
for similar examples". Type "quit" to stop.

--webcam opens the camera window. Type in the terminal, and the picture of that moment is
judged. In the window, space asks "What shape do you see?" and q stops. Every picture is saved
in data/webcam, which git ignores. See docs/speech.md.
"""

import argparse
import logging
from pathlib import Path
import select
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.app.build import AppConfig, build_app  # noqa: E402
from shape_ai.sources import FileSource, PreviewSource, SourceError, WebcamSource  # noqa: E402
from shape_ai.speech.conversation import Answer, Conversation  # noqa: E402
from shape_ai.speech.speaker import Speaker, find_voice  # noqa: E402

PROMPT = "You: "
SPACE_QUESTION = "What shape do you see?"


def question_typed() -> bool:
    """Is a line waiting in the terminal? Looks without waiting (Mac and Linux only)."""
    return bool(select.select([sys.stdin], [], [], 0)[0])


def read_line() -> str:
    """The next typed line. Control-D, which ends the input, counts as "quit"."""
    return sys.stdin.readline() or "quit"


def show(answer: Answer) -> None:
    print(f"Robot: {answer.text}")
    for match in answer.examples:
        print(f"    {match.similarity:.3f}  {match.example.path}")


def talk_about_file(path: Path, conversation: Conversation) -> None:
    """Every question is about the same picture."""
    if path.is_dir():
        raise SourceError("Give one picture, not a folder.")
    with FileSource(path) as source:
        image = source.read()
    finished = False
    while not finished:
        print(PROMPT, end="", flush=True)
        answer = conversation.ask(read_line(), image, str(path))
        show(answer)
        finished = answer.finished


def talk_with_camera(folder: Path, conversation: Conversation) -> None:
    """Every question is about what the camera sees at that moment."""
    if sys.platform == "win32":
        raise SourceError("On Windows, use a picture file: --webcam needs a Mac or Linux.")
    with PreviewSource(WebcamSource(), folder, question_typed) as source:
        print(PROMPT, end="", flush=True)
        # read() keeps the window moving until there is a question, or None for "stop".
        while (image := source.read()) is not None:
            if question_typed():
                question = read_line()
            else:  # the space bar was pressed in the window
                question = SPACE_QUESTION
                print(question)
            answer = conversation.ask(question, image, source.name)
            show(answer)
            if answer.finished:
                break
            # The window has room for one short line, so it gets the first sentence.
            source.answer = answer.text.split(". ")[0].rstrip(".") + "."
            print(PROMPT, end="", flush=True)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about a picture.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("path", nargs="?", type=Path, help="an image")
    choice.add_argument("--webcam", action="store_true", help="ask about the live camera")
    parser.add_argument("--mute", action="store_true", help="only print the answers")
    parser.add_argument(
        "--save-to", type=Path, default=PROJECT / "data" / "webcam",
        help="where the webcam pictures go",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--store", type=Path, default=PROJECT / "models" / "vector_store")
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")

    voice = None if args.mute else find_voice()
    if voice is None and not args.mute:
        print("No voice found on this computer, so the answers are only printed.")
    speaker = Speaker(voice)
    try:
        conversation = Conversation(build_app(AppConfig(args.checkpoint, args.store)), speaker)
        print('Ask a question, such as "What shape do you see?". Type help or quit.')
        if args.webcam:
            print("Click the terminal before you type. In the window: space asks, q stops.")
            talk_with_camera(args.save_to, conversation)
        else:
            talk_about_file(args.path, conversation)
        speaker.wait()  # let "Goodbye" finish
    except (SourceError, FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # Control-C is a normal way to stop
        print()
    finally:
        speaker.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
