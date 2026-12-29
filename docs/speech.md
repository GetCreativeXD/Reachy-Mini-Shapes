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

## Background sounds

It tries to answer a question and ignore everything else. Anybody may ask, not only you: nothing
checks whose voice it is.

| Sound | What happens |
| --- | --- |
| Tap, vacuum cleaner, music, cat, keyboard | Not a voice, so it cannot start or stretch a question. A very loud one still makes words hard to hear |
| Soft television or talk in the background | Mostly ignored, because the voice in front is louder |
| Stray words, such as "Test reps. Tell me more about it. Nope." | Only the sentence that is a question for the robot counts |
| Talk that is no question for the robot | It says so and listens on, at most two more times |
| Somebody further away who asks | Heard, when the louder voice did not ask anything |
| A television almost as loud as you | **Often fails.** Come closer, or turn it down |
| Somebody nearby who happens to say "What is this?" to another person | **Taken as a question.** The words are the same |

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

Your own words work too, such as "What am I holding?" or "Who makes this?". When it is not sure, it asks
back. See [understanding.md](understanding.md). "Find a triangle" is about the
one picture it sees now. It does not wait for a triangle or look around the room.

## How it fits together

```text
Microphone --> voice.py --> Transcriber --> pick the sentence --+
 sound          voices       (Whisper)       for the robot       |
                                                                 v
question --> understand() --> Command --> ShapeApp (the CNN) --> fixed reply --> Speaker
typed        network    one of 8       same as step 07      a sentence     your computer's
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

**Voice or noise?** Loudness was our first idea: speech is louder than a quiet room. But a running
tap is loud too. Now Silero VAD, a small ready-made network, says for every 0.03 seconds how surely
it hears a voice. One second without the voice in front ends the question.

**A model can invent things.** Given only noise, the small Whisper model wrote "I'm going to do a
little bit of a little bit of a..." again and again. So a recording without speech never reaches it.

**A hint for the model.** We tell Whisper which words to expect, such as "triangle". Without the
hint it once heard "Find a triangle" as "I'm the Tri-Angle".

**From rules to a network.** Our first version looked for fixed words. That is easy to explain, but it
misses questions we did not think of. Now a small network that we train works out what you mean. It
can only choose from the closed list, so it cannot make things up like a language model could.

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
- **Background sounds,** before and after voice.py and the new network. Each row has 20 questions by
  four computer voices, mixed with sound. "Loud" means as loud as the voice, "medium" about half:

  | Background | Understood before | Understood now | Seconds until it knew you were done, before and now |
  | --- | --- | --- | --- |
  | Quiet room | 20 | 20 | 1.0 and 0.9 |
  | Quiet room, very soft voice | 0 | 16 | |
  | Doing the dishes, softer than the voice | 16 | 17 | 1.4 and 1.5 |
  | Exercise bike, medium | 8 | 12 | 1.5 and 1.8 |
  | Running tap, medium | 1 | 12 | 2.6 and 2.3 |
  | Running tap, loud | 0 | 10 | 2.7 and 1.8 |
  | Music, medium | 20 | 20 | 7.7 and 1.1 |
  | A person meowing like a cat, medium | 16 | 16 | 1.8 and 1.7 |
  | Loose words by real people, soft | 18 | 20 | 2.6 and 1.1 |
  | News on television, soft | 17 | 17 | 4.6 and 1.8 |
  | News on television, a third as loud | 13 | 13 | 7.7 and 5.1 |
  | News on television, medium | 8 | 7 | 7.7 and 8.5 |

  In loud noise the program does notice the question, but Whisper mishears the words. A longer
  question is easier than "Help". So next to a loud television nothing has improved.
- 19 of 20 questions from a softer voice were understood after a louder voice had said something else.
- With no question at all, 30 seconds of noise, music, a cat or television news never became a
  question. Loose words without sentences did: it then mostly asked what was meant.
- All of this used computer voices. A real room with real people is still to be tested.
- Ben asked with a real voice on the Mac on 2026-12-28, and it worked. We have not counted how
  often it mishears a real voice.
- Paste one question at a time with `--webcam`. A second pasted line may wait.
- `--webcam` does not work on Windows, and Windows has no voice here yet. Picture files do work.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/speech/commands.py` | The list of intents, and the old rules for fixed words |
| `src/shape_ai/speech/understander.py` | The network that works out what you mean, see [understanding.md](understanding.md) |
| `src/shape_ai/speech/voice.py` | Finds the voice between other sounds |
| `src/shape_ai/speech/replies.py` | All the fixed answers |
| `src/shape_ai/describe/` | The long description, see [descriptions.md](descriptions.md) |
| `src/shape_ai/speech/speaker.py` | Says a sentence aloud |
| `src/shape_ai/speech/microphone.py` | Records one question |
| `src/shape_ai/speech/transcriber.py` | Turns the recording into text with Whisper |
| `src/shape_ai/speech/questions.py` | Collects typed and spoken questions, and picks the sentence for the robot |
| `src/shape_ai/speech/conversation.py` | One question in, one answer out |
| `src/shape_ai/sources/preview.py` | The camera window, which now also reacts to a question |
| `scripts/talk.py` | The command |
| `tests/test_speech.py`, `tests/test_voice.py` | Automatic checks |

A good reading order is `conversation.py`, `commands.py`, `replies.py`, `speaker.py`,
`questions.py`, `microphone.py`, `voice.py`, `transcriber.py`.

## Try it yourself

- Ask something it does not understand, and teach it the new words. See [understanding.md](understanding.md).
- Change a fact in `replies.py` and run the tests. Which one fails, and why is that useful?
- Ask the same question from close by and from across the room. When does Whisper start to fail?
- Run `say "I see a triangle"` in the Mac terminal. That is all that `Speaker` does.
