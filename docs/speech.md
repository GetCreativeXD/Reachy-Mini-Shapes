# Talk about the picture

Type a question about a picture and hear the answer. This is the first part of step 08.
Asking with your own voice comes next.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pytest tests/test_speech.py                                 # checks, no sound
python scripts/talk.py data/shapes/test/triangle/triangle_0340.png    # one picture
python scripts/talk.py --webcam                                       # live camera
```

Turn your sound on. Add `--mute` to only print the answers.

With `--webcam`, first click the terminal, then hold up a shape, type your question and press
enter. The picture of that moment is judged. In the camera window, space asks "What shape do you
see?" and `q` stops. Each question saves its picture in `data/webcam/`, which git ignores.

## What you can ask

| Question | Example of an answer |
| --- | --- |
| What shape do you see? | "I see a triangle." |
| Describe the object | "I see a triangle. A triangle has three straight sides and three corners. I am 97 percent sure." |
| Find a triangle | "Yes, I see a triangle." or "No, I see a circle, not a triangle." |
| Search for similar examples | "I see a triangle. The most similar pictures I know show 4 triangles and 1 square." |
| Help | The list of questions |
| Quit | "Goodbye." |

Other words work too, such as "what's this" or "is it a square?". "Find a triangle" is about the
one picture it sees now. It does not wait for a triangle or look around the room.

## How it fits together

```text
question --> parse() --> Command --> ShapeApp (the CNN) --> fixed reply --> Speaker
 typed        rules      one of 7       same as step 07      a sentence     your computer's
                         intents                                            voice
```

The model still decides which shape it is. Speech only chooses how to say it.

## Ideas to learn here

**Intent.** People ask the same thing in many ways. The app turns a sentence into one of seven
intents, such as `FIND`, and only then acts. Voice assistants work in the same way.

**Rules before a language model.** `parse()` looks for words, in a fixed order. It is easy to
test and explain, but it misses questions we did not think of. A language model would understand
more, and could also make things up.

**A closed list keeps the robot safe.** "Move your head" gives "I did not understand that",
because there is no such intent. When the robot can move, each movement must be added by hand.

**Text-to-speech.** Turning text into sound. We use the voice your computer already has: `say`
on a Mac, `espeak-ng` on Linux. It needs no installation on a Mac and no internet.

**Working in the background.** `Speaker` starts the voice as a separate program and does not wait
for it. That is why the camera window keeps moving. A new answer cuts off the old one.

**"97 percent sure" is not a promise.** It is the number the CNN gives its own answer. A model
can be very sure and wrong, so the app never says 100.

## Checked

- `tests/test_speech.py` covers the questions, the answers, the camera and the voice, with fakes.
- On Claude's Linux computer, the real model answered all four questions about a triangle picture,
  and questions typed next to a real window worked, with a picture in place of the camera.
- Not checked by Claude: the sound itself, the Mac and a real webcam.
- `--webcam` does not work on Windows, and Windows has no voice here yet. Picture files do work.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/speech/commands.py` | Turns a question into an intent |
| `src/shape_ai/speech/replies.py` | All the fixed answers |
| `src/shape_ai/speech/speaker.py` | Says a sentence aloud |
| `src/shape_ai/speech/conversation.py` | One question in, one answer out |
| `src/shape_ai/sources/preview.py` | The camera window, which now also reacts to a typed question |
| `scripts/talk.py` | The command |
| `tests/test_speech.py` | Automatic checks |

A good reading order is `conversation.py`, `commands.py`, `replies.py`, `speaker.py`.

## Try it yourself

- Ask something it does not understand, and add the words to `parse()`. Which list or rule fits?
- Change a fact in `replies.py` and run the tests. Which one fails, and why is that useful?
- Run `say "I see a triangle"` in the Mac terminal. That is all that `Speaker` does.
