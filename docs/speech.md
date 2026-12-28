# Talk about the picture

Ask a question about a picture, typed or with your own voice, and hear the answer. This is
step 08 of the plan.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pytest tests/test_speech.py                                 # checks, no sound
python scripts/talk.py data/shapes/test/triangle/triangle_0340.png    # one picture
python scripts/talk.py --webcam                                       # live camera
python scripts/talk.py --webcam --listen                              # and your voice
```

Turn your sound on. Add `--mute` to only print the answers.

With `--webcam`, first click the terminal, then hold up a shape, type your question and press
enter. The picture of that moment is judged, so keep holding the object until the answer comes. In the camera window, space asks "What shape do you
see?" and `q` stops. Each question saves its picture in `data/webcam/`, which git ignores.

## Ask with your voice

Install the new packages once: `python -m pip install -r requirements.txt`. The first start with
`--listen` also downloads the speech model, 145 MB, to `models/whisper/`. After that it works
without the internet.

1. Press space in the camera window, or press enter in the terminal without typing.
2. When it says "Listening...", ask your question.
3. Stop speaking. After one second of quiet it answers. The camera picture of
   the moment you *started* to speak counts, so you may already lower the object while it thinks.

The terminal shows `You said: ...`, so you can see whether a strange answer came from the ears or
from the eyes. Typing still works. The sound is not saved or sent anywhere.

On a Mac, the first time, allow your terminal app to use the microphone. If you missed the
question: System Settings > Privacy & Security > Microphone, then restart the terminal app.

## What you can ask

| Question | Example of an answer |
| --- | --- |
| What shape do you see? | "I see a triangle." |
| Describe the object, or: What is this? | Colors, size, place, what it might be, and a sentence by our own network. See [descriptions.md](descriptions.md) |
| Tell me more about it | "It looks like a mug. Wikipedia says: ..." Uses the internet. See [lookup.md](lookup.md) |
| Find a triangle | "Yes, I see a triangle." or "No, I see a circle, not a triangle." |
| Search for similar examples | "I see a triangle. The most similar pictures I know show 4 triangles and 1 square." |
| Help | The list of questions |
| Quit | "Goodbye." |

Other words work too, such as "what's this" or "is it a square?". "Find a triangle" is about the
one picture it sees now. It does not wait for a triangle or look around the room.

## How it fits together

```text
Microphone --> Transcriber (Whisper) --+
                                       v
question --> parse() --> Command --> ShapeApp (the CNN) --> fixed reply --> Speaker
 typed        rules      one of 8       same as step 07      a sentence     your computer's
                         intents                                            voice
```

The model still decides which shape it is. Speech only chooses how to say it.

## Ideas to learn here

**Intent.** People ask the same thing in many ways. The app turns a sentence into one of eight
intents, such as `FIND`, and only then acts. Voice assistants work in the same way.

**Speech-to-text.** Whisper is a PyTorch network made by OpenAI. It gets a picture of the sound
(time from left to right, high and low tones from top to bottom) and writes the words. Our shape
CNN we trained ourselves; for speech we use a ready-made model, because training one takes many
thousands of hours of recordings.

**Knowing when you are done.** `microphone.py` measures how loud each 0.05 seconds is. Speech is
clearly louder than the quiet moments. One second of quiet after speech ends the question.

**A model can invent things.** Given only noise, the small Whisper model wrote "I'm going to do a
little bit of a little bit of a..." again and again. So a recording without speech never reaches it.

**A hint for the model.** We tell Whisper which words to expect, such as "triangle". Without the
hint it once heard "Find a triangle" as "I'm the Tri-Angle".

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

- `tests/test_speech.py` covers the questions, the answers, the camera, the voice and the
  microphone, with fakes.
- Ben tried typed questions on the Mac on 2026-12-27, with a picture file and with the webcam. Both
  worked.
- Whisper was tested with 20 recordings of a computer voice, 10 questions in 2 voices:

  | Model | Right without the hint | Right with the hint | Time on Claude's computer |
  | --- | --- | --- | --- |
  | `tiny.en`, 76 MB | 18 | 19 | 0.2 s |
  | **`base.en`, 145 MB (used)** | 17 | 18 | 0.4 s |
  | `small.en`, 484 MB | 18 | 18 | 1.1 s |

  With so few recordings, the three are equally good. `base.en` heard "Help" as "Hell", twice.
  We did not take `tiny.en`, because with the hint it was the one that invented words from noise.
  Try another one with `--whisper tiny.en`.
- The whole chain also worked on Linux with a virtual microphone and a picture in place of the
  camera.
- On Claude's Linux computer, the real model answered all four questions about a triangle picture,
  and questions typed next to a real window worked, with a picture in place of the camera.
- Ben asked with a real voice on the Mac on 2026-12-28, and it worked. We have not counted how
  often it mishears a real voice.
- Paste one question at a time with `--webcam`. A second pasted line may wait.
- `--webcam` does not work on Windows, and Windows has no voice here yet. Picture files do work.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/speech/commands.py` | Turns a question into an intent |
| `src/shape_ai/speech/replies.py` | All the fixed answers |
| `src/shape_ai/describe/` | The long description, see [descriptions.md](descriptions.md) |
| `src/shape_ai/speech/speaker.py` | Says a sentence aloud |
| `src/shape_ai/speech/microphone.py` | Records, and notices the end of a question |
| `src/shape_ai/speech/transcriber.py` | Turns the recording into text with Whisper |
| `src/shape_ai/speech/questions.py` | Collects typed and spoken questions in one place |
| `src/shape_ai/speech/conversation.py` | One question in, one answer out |
| `src/shape_ai/sources/preview.py` | The camera window, which now also reacts to a question |
| `scripts/talk.py` | The command |
| `tests/test_speech.py` | Automatic checks |

A good reading order is `conversation.py`, `commands.py`, `replies.py`, `speaker.py`,
`questions.py`, `microphone.py`, `transcriber.py`.

## Try it yourself

- Ask something it does not understand, and add the words to `parse()`. Which list or rule fits?
- Change a fact in `replies.py` and run the tests. Which one fails, and why is that useful?
- Ask the same question from close by and from across the room. When does Whisper start to fail?
- Run `say "I see a triangle"` in the Mac terminal. That is all that `Speaker` does.
