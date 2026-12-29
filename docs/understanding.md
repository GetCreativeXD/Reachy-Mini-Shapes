# Understand questions in your own words

You no longer need the exact sentences. "Who makes this?" and "Tell me something about this" now
look the object up, just like "Tell me more about it".

## Try it

```bash
python scripts/train_understander.py            # trains and tests the network, about half a minute
python scripts/talk.py --webcam --listen        # uses it
python -m pytest tests/test_understander.py     # checks
```

The trained network is `models/understander.pt`. `talk.py --short` does not load CLIP, so it uses
the old fixed rules in `commands.py`. The same happens when the file is missing.

## What it can tell apart

| Answer | Some ways to ask |
| --- | --- |
| Name the shape | "What kind of shape is this?", "How many corners does it have?" |
| Describe the object | "What am I holding?", "What does it look like?" |
| Look for one shape | "Could this be a circle?", "Is it round?" |
| Similar photos | "Have you seen anything like this before?" |
| Look it up online | "Who makes this?", "What is this book about?", "When was it made?" |
| Help | "What can I ask you?" |
| Stop | "Goodbye", "We're done here" |
| Other talk, not for the robot | "Dinner is ready", "Nope", a television |

- **When it is not sure,** it asks: "I'm not sure what you mean. Should I describe the object?" Say or
  type "yes", or use other words. When you speak, press space first.
- **When you speak and it was no question for the robot,** it says so and listens on, at most two
  more times.

"Who makes this?" gives the same answer as "Tell me more about it": everything it found. It does not
pick out only the maker yet.

## How it works

```text
question --> CLIP's reader --> 512 numbers --> our network --> 8 chances --> the highest one
             ready-made        the meaning     we train this    add up to 1    if it is 60% or more
```

- **Examples.** [train.txt](../src/shape_ai/speech/wordings/train.txt) holds the wordings we wrote, for
  every answer. `(can|could) you describe (it|this)` stands for four sentences.
- **Meaning as numbers.** CLIP already learned what words mean, for the descriptions. Sentences that
  mean the same get similar numbers, also when they share no word. So our network can understand
  words that are not in its examples.
- **Our network** has two layers and 134,000 weights. It learns which numbers belong to which answer.
- **Transfer learning** is the name for this: a large network trained by others gives the numbers, a
  small one of our own learns our task. The sentence writer works the same way.
- **An answer for "none of these".** Without it, every sentence would become one of the seven
  commands. We gave it many examples of daily talk.
- **The words decide, not the voice.** Anybody may ask. Nothing checks who is speaking.

## The score

On 102 wordings in [test.txt](../src/shape_ai/speech/wordings/test.txt). The network never learned from
them:

| | Right | Asked back | Wrong |
| --- | --- | --- | --- |
| **Our network** | **91** | **9** | **2** |
| The fixed rules from before | 52 | 0 | 50 |

Claude wrote the learning sentences and the test sentences, so they may be alike in style. Your own
questions are the real test. The two mistakes are in `reports/understander.json`.

## Teach it a new wording

1. Add a line to `train.txt`, under the right answer.
2. Run `python scripts/train_understander.py`.
3. Look at the score. Did the other answers stay right?

Never copy a sentence from `test.txt` to `train.txt`. The score would go up, but the network would
not be any better. The script leaves such sentences out of the training.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/speech/understander.py` | The network, and the decision to act, ask back or ignore |
| `src/shape_ai/speech/wordings/` | The sentences, and the code that reads them |
| `scripts/train_understander.py` | Trains and tests the network |
| `src/shape_ai/speech/commands.py` | The list of things it can do, and the old fixed rules |
| `src/shape_ai/speech/replies.py` | How it asks back |
| `tests/test_understander.py` | Automatic checks |
