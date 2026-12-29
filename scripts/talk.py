"""Ask questions about a picture, typed or spoken, and hear the answers.

    python scripts/talk.py photo.png
    python scripts/talk.py --webcam
    python scripts/talk.py --webcam --listen
    python scripts/talk.py photo.png --mute

You can ask: "What shape do you see?", "Describe the object", "Tell me more about it" and "Find a
triangle". Your own words work too, such as "Who makes this?". See docs/understanding.md. Type
"quit" to stop.

"Tell me more about it" is the only question that uses the internet. It sends the name of the
object, or the largest words on it, to Wikipedia, Open Library, and lists of companies and
products, never a picture. --offline switches it off. See docs/reading.md.

If there is writing on the object, both "Describe the object" and "Tell me more about it" read it.
The first time, this downloads two reading networks (27 MB) to models/reader. See docs/reading.md.

Both also look for the logo of a well-known brand, without the internet. See docs/logos.md.

"Describe the object" gives a long answer: colors, size, place, what the object might be, similar
photos from models/photo_store, and a sentence written by our own network. The similar photos are
drawn in reports/similar_objects.png. No picture leaves this computer. The first time, it
downloads CLIP (354 MB) to models/clip. --short keeps the short description and needs no
download. See docs/descriptions.md.

--listen switches the microphone on. Press enter without typing, say your question, and stop
speaking. The first time, it downloads the speech model Whisper (145 MB) to models/whisper.

--webcam opens the camera window. The picture of the moment you start to ask is judged. In the
window, q stops, and space starts listening. Without --listen, space asks "What shape do you
see?". Every picture is saved in data/webcam, which git ignores. See docs/speech.md.
"""

import argparse
import logging
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.app.build import AppConfig, build_app  # noqa: E402
from shape_ai.describe.describer import Describer  # noqa: E402
from shape_ai.describe.examples import draw_examples  # noqa: E402
from shape_ai.describe.object_search import PHOTO_KIND  # noqa: E402
from shape_ai.describe.pieces import WordCutter  # noqa: E402
from shape_ai.logo.finder import LogoFinder, read_brands  # noqa: E402
from shape_ai.lookup.wikipedia import Wikipedia  # noqa: E402
from shape_ai.reading.object_text import ObjectReader  # noqa: E402
from shape_ai.sources import FileSource, PreviewSource, SourceError, WebcamSource  # noqa: E402
from shape_ai.speech.commands import parse  # noqa: E402
from shape_ai.speech.conversation import Answer, Conversation  # noqa: E402
from shape_ai.speech.microphone import Microphone, SpeechError  # noqa: E402
from shape_ai.speech.questions import Questions  # noqa: E402
from shape_ai.speech.speaker import Speaker, find_voice  # noqa: E402
from shape_ai.speech.transcriber import DEFAULT_MODEL, Transcriber  # noqa: E402
from shape_ai.speech.understander import Understander  # noqa: E402

PROMPT = "You: "
PHOTO_STORE = PROJECT / "models" / "photo_store"
EXAMPLES_PICTURE = PROJECT / "reports" / "similar_objects.png"


def first_sentence(text: str) -> str:
    """The camera window has room for one short line."""
    return text.split(". ")[0].rstrip(".") + "."


def show(answer: Answer) -> None:
    print(f"Robot: {answer.text}")
    for match in answer.examples:
        print(f"    {match.similarity:.3f}  {match.example.label:16} {match.example.path}")
    if answer.examples and answer.examples[0].example.kind == PHOTO_KIND:
        if draw_examples(answer.examples, PHOTO_STORE / "photos.zip", EXAMPLES_PICTURE):
            print(f"    Similar photos: {EXAMPLES_PICTURE.relative_to(PROJECT)}")
    if answer.link:
        print(f"    Read more: {answer.link}")


def load_describer(folder: Path) -> Describer | None:
    """Everything for the long description. Without it, the program still works."""
    print("Loading the models for descriptions...")
    try:
        return Describer.load(
            folder / "clip" / "ViT-B-32.pt", folder / "writer.pt", folder / "outline_finder.pt",
            PHOTO_STORE,
        )
    except (FileNotFoundError, ConnectionError) as error:
        print(f"Descriptions stay short: {error}")
        return None


def load_reader(folder: Path) -> ObjectReader | None:
    """The networks that read words. Without them, the program still works."""
    print("Loading the models for reading...")
    try:
        return ObjectReader.load(folder / "reader", folder / "outline_finder.pt")
    except ConnectionError as error:
        print(f"I can't read the words on objects: {error}")
        return None


def talk_about_file(path: Path, questions: Questions, conversation: Conversation) -> None:
    """Every question is about the same picture."""
    if path.is_dir():
        raise SourceError("Give one picture, not a folder.")
    with FileSource(path) as source:
        image = source.read()
    finished = False
    while not finished:
        print(PROMPT, end="", flush=True)
        answer = conversation.ask(questions.wait(), image, str(path))
        show(answer)
        finished = answer.finished


def talk_with_camera(folder: Path, questions: Questions, conversation: Conversation) -> None:
    """Every question is about what the camera sees at that moment."""
    if sys.platform == "win32":
        raise SourceError("On Windows, use a picture file: --webcam needs a Mac or Linux.")
    with PreviewSource(
        WebcamSource(), folder, questions.ready, questions.space_pressed, questions.is_speaking
    ) as source:
        if questions.microphone:
            source.help_line = "Space: ask aloud    Q: stop"

        def tell(message: str) -> None:
            """Show a message in the terminal, and its start in the window."""
            print(message)
            source.answer = first_sentence(message)

        questions.tell = tell
        print(PROMPT, end="", flush=True)
        # read() keeps the window moving until there is a question, or None for "stop".
        while (image := source.read()) is not None:
            answer = conversation.ask(questions.take(), image, source.name)
            show(answer)
            if answer.finished:
                break
            source.answer = first_sentence(answer.text)
            print(PROMPT, end="", flush=True)
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about a picture.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("path", nargs="?", type=Path, help="an image")
    choice.add_argument("--webcam", action="store_true", help="ask about the live camera")
    parser.add_argument("--listen", action="store_true", help="also ask with your voice")
    parser.add_argument(
        "--whisper", default=DEFAULT_MODEL, metavar="MODEL",
        help="tiny.en is faster, small.en slower (default: %(default)s)",
    )
    parser.add_argument("--short", action="store_true", help="give only short descriptions")
    parser.add_argument("--offline", action="store_true", help="never look things up online")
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
    questions = Questions(speaker)
    try:
        if args.listen:
            print("Loading the speech model...")
            transcriber = Transcriber(PROJECT / "models" / "whisper", args.whisper)
            questions = Questions(speaker, Microphone(), transcriber)
        app = build_app(AppConfig(args.checkpoint, args.store))
        describer = None if args.short else load_describer(PROJECT / "models")
        reader = None if args.short else load_reader(PROJECT / "models")
        facts = None if args.offline else Wikipedia()
        # The logos need CLIP, which the describer has loaded already.
        logos = describer and LogoFinder(
            describer.clip, WordCutter(), read_brands(), describer.outlines
        )
        # It needs CLIP too. Without it, fixed rules look for certain words.
        understander = describer and Understander.load(
            PROJECT / "models" / "understander.pt", describer.clip
        )
        questions.understander = understander
        understand = understander.understand if understander else parse
        conversation = Conversation(
            app, speaker, describer, facts, reader, logos, understand
        )
        print('Ask a question, such as "What shape do you see?". Type help or quit.')
        if args.listen:
            print("To ask aloud, press enter without typing, and speak.")
        if args.webcam:
            print("Click the terminal before you type. In the window: space asks, q stops.")
            talk_with_camera(args.save_to, questions, conversation)
        else:
            talk_about_file(args.path, questions, conversation)
        speaker.wait()  # let "Goodbye" finish
    except (SourceError, SpeechError, FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # Control-C is a normal way to stop
        print()
    finally:
        questions.close()
        speaker.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
