# Describe the object, in depth

"Describe the object" used to give a fixed answer. Now it says what is really in the picture,
and every picture gets its own description. Part of it comes from a small network that we
trained ourselves to write sentences.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pytest tests/test_describe.py                               # checks
python scripts/talk.py data/shapes/test/triangle/triangle_0340.png    # one picture
python scripts/talk.py --webcam --listen                              # camera and voice
```

Then ask "Describe the object". The first start downloads CLIP, 354 MB, to `models/clip/`. After
that it works without the internet, and no picture leaves your computer. `models/writer.pt`, our
trained writer, must be there too. If one of them is missing, the description stays short.

Add `--short` to get the old short description, for example to compare.

## What it says

A book held up to the webcam:

> I see a rectangle. I think it is a book. Its main colors are white and blue, with a lot of
> detail on it. It takes up about a quarter of what I see, in the middle. It is about 1.2 times as
> long as it is wide and is held upright. If I had to write a caption: a person is holding up a book
> with a dog on it. About the shape, I am 83 percent sure.

A drawing on a notebook page:

> Somebody drew a rectangle here. It is in the middle, and fills about a tenth of my view. It is
> about 1.7 times as long as it is wide and stands upright. I am 99 percent sure about the shape.

A sentence about tilt only comes when the object is tilted, and a name only when the guess is
good enough. For most facts there are a few ways to say them. The picture itself picks one, so
the same picture always gets the same answer.

| Part of the answer | Where it comes from | How sure is it? |
| --- | --- | --- |
| "I see a square." | Our ShapeCNN, as before | It says its own percentage |
| Colors, size, place, tilt | Measured in the pixels | Mostly right if the object was found |
| "It looks like a mug." | CLIP compares the picture with a list of names, and similar photos vote | A guess |
| "The most similar photos I know show ..." | A search in 15,000 stored photos | What the photos show is sure. That yours is the same thing is not |
| "In my own words: ..." | **Our own writer** | A guess, and sometimes wrong |
| "... with what looks like flamingos on it" | Our writer sees that there is a print, CLIP says what it shows | A guess |

"To my left" is the robot's left. The camera window is a mirror, so on your screen it is on the
right.

## Add your own things

Open `src/shape_ai/describe/object_names.txt` and add a line, such as `a tennis racket`. Start
the program again and hold it up. No training is needed.

If you also want photos to vote for it, you need examples: see "Similar photos" below.

## Similar photos

`models/photo_store/` holds 15,473 photos of 113 kinds of things, such as mugs, books and remotes.
The program looks up the five that look most like your object. If they agree with each other, the
answer mentions them. They are always drawn in `reports/similar_objects.png`, so you can check them. This works without
the internet. "Search for similar examples" gives the same full description.

This is the vector search of step 06 with other numbers. There, the numbers come from ShapeCNN,
so a coin is close to a plate: both are round. Here they come from CLIP, so a mug is close to
other mugs.

**The photos also help to name the object.** The 15 closest ones vote, and closer photos count
more. This is called **k-nearest neighbors**. The photos can only move votes between things they
know. A stapler does not lose to a pencil case just because no stapler was stored.

The photos are from Open Images, license CC BY 2.0. The list with every photographer is
`src/shape_ai/describe/named_photos.csv.gz`. The photos stay out of git. To build the store
yourself: `python scripts/build_photo_store.py`, about 20 minutes.

## What is printed on it

Ben held up a cup with flamingos. Our writer said "a cup with a boat on it": it saw the print, but
a print is too small for it to recognize. So `prints.py` does that part. It asks CLIP to choose
from a list, in the same way as for the names. Birds, owls and flamingos are one family and share
their votes, because CLIP often can't choose between them. If no family gets a third of the votes,
the answer only says "with a picture on it". Add your own prints to `FAMILIES`.

## How it fits together

```text
             +-> locate.py -> measure.py ------------> colors, size, place, tilt --+
             |       |                                                             v
picture -----+       +-> close-ups -> CLIP's eyes -+-> names.py ---> a name ----> wording.py -> answer
             |                                     |        ^                      ^
             |                                     +-> object_search.py            |
             |                                     |   similar photos vote         |
             |                                     +-> writer.py -> 40 sentences   |
             |                                             CLIP picks one ---------+
             |                                             prints.py names the print
             +-> ShapeCNN -> the shape --------------------------------------------+
```

The shape still comes only from ShapeCNN. Nothing here can change it.

## Ideas to learn here

**Generative AI.** The networks before this one choose from a list of five answers. The writer
makes something new: a sentence. It does that one word at a time. Given the picture and "a person
holding a", it gives every word it knows a probability, and we draw one. This is how ChatGPT
works too. Ours has 11 million weights and knows 10,000 words. ChatGPT is thousands of times
larger.

**Training data.** COCO has 118,000 photos, and five people described each one. The writer sees
a photo and half a sentence, and must guess the next word. The real sentence is the right answer,
so nobody has to label anything extra.

**Transfer learning.** To learn to see from zero, we would need millions of pictures. So our
writer uses the eyes of CLIP, a ready-made model from OpenAI, and we only train the part that
writes. We never change CLIP itself.

**Attention.** While it writes "red", the writer can look at another part of the picture than
while it writes "table". `Look` in `writer.py` is that step, in about 20 lines.

**Zero-shot recognition.** CLIP turns pictures and texts into the same kind of numbers. So it can
recognize a coaster by the words "a coaster", without training on photos of coasters.

**Hallucination.** A writer can invent things that are not there, because it learned what people
*usually* write. We do three things against that:

1. It writes 40 sentences, and CLIP helps to pick the one that fits the picture best.
2. A sentence is thrown away if it has a color or shape that we did not measure, or a thing that
   CLIP ruled out. For a coaster, the writer liked to say "a cup".
3. The answer says "in my own words" or "it might be", and never presents a guess as a fact.

**Bias.** People wrote "man" or "woman" in the training sentences, only from looks. We replaced
such words with "person", so the robot does not learn to guess that.

## Results

**Our writer,** on photos it never trained on (`reports/writer/scores.json`):

| Test | First training | Now |
| --- | --- | --- |
| 300 photos of held things: the sentence names the thing | 51% | **85%** |
| 300 everyday COCO photos: important words that people used too | 66% | 64% |
| The same by luck, compared with another photo | 9% | 9% |

For the second row, five people described each photo. We checked for each important word of our
sentence if at least one of them used it too. A word that nobody used is not always wrong, but it
often is.

**Training.** The first training had four rounds on 118,000 everyday photos. The loss on new photos
went from 2.23 to 2.01, and the last round hardly helped. More of the same would not have solved
the real problem: few of those photos look like a webcam picture. So the second training used
other pictures: 16,000 practice pictures of a person holding a thing, and photos of named things
from Open Images. Everyday photos stayed in the mix. The loss on them still rose a little, to
2.05. That is the price: it is better at held things, and a bit worse at streets and beaches.

**The name, on 37 photos from the internet**, such as coins, pizzas and clocks. It said "It looks
like" 25 times, and 23 were right. The program had not seen these photos before, but they are easy:
one clear object each.

**The name, on 1,343 photos of single things:** right for 79% without the similar photos, and for
85% with them. "It looks like ..." was right 94% of the time (`reports/photo_store.json`).

**Ben's 43 held objects of December 27.** For 40 of them a sentence passed all checks, and 31 of
those were true, by Claude's own count. Before the second training, about 6 in 10 were true. These
pictures helped to build this part, so new objects will probably score lower.

An answer takes about 1 second on Claude's computer.

## Train the writer yourself

You do not need this to use it. It needs about 40 GB of free space for a while.

```bash
mkdir -p data/coco
cd data/coco
curl -O https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
cd ../..
python scripts/prepare_captions.py --split val2017       # 1 minute
python scripts/prepare_captions.py --split train2017     # 30 minutes
python scripts/train_writer.py                           # 95 minutes
python scripts/build_photo_store.py                      # 20 minutes, downloads photos
python scripts/prepare_lessons.py                        # 15 minutes
python scripts/train_writer.py --start-from models/writer.pt \
    --lessons data/lessons/held data/lessons/objects --epochs 2 --rate 2e-4   # 45 minutes
python scripts/evaluate_writer.py                        # 10 minutes
```

The times are from Claude's computer with 4 processor cores and no graphics card. The training
keeps the version that did best on photos it never saw. The second training keeps the last round.

**Licenses.** The COCO sentences are CC BY 4.0. The photos belong to people on Flickr, each with
its own license, so we keep them out of git. CLIP's code, weights and word list are from
[github.com/openai/CLIP](https://github.com/openai/CLIP), MIT license.

## Weak spots

- **Flat things look alike to our writer.** A movie case becomes "a book", and a stone tile "a box".
  Its practice cards and boxes have only a few names.
- **Many sentences sound alike,** such as "a person holding a card with a picture on it". They are
  true more often than before, but less colorful.
- **Colors depend on the light.** We correct for warm lamps, but a white plate in a dim room is
  still called gray.
- **Drawings and clean drawn pictures** get no name and no sentence from the writer, only facts.
- If the object cannot be found, there are no colors, size or place. That happened with a Rubik's
  cube and a shiny black box.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/describe/describer.py` | Joins all the parts. Start reading here |
| `src/shape_ai/describe/locate.py` | Finds the object or the drawing |
| `src/shape_ai/describe/measure.py` | Colors, print, size, place and tilt |
| `src/shape_ai/describe/names.py` | Guesses what the object is |
| `src/shape_ai/describe/object_names.txt` | The names it can guess. Add your own |
| `src/shape_ai/describe/object_search.py` | Finds similar photos and lets them vote |
| `src/shape_ai/describe/prints.py` | Guesses what is printed on the object |
| `src/shape_ai/describe/examples.py` | Draws the similar photos |
| `src/shape_ai/data/held_things.py` | Makes practice pictures of a person holding a thing |
| `src/shape_ai/describe/writer.py` | **Our network that writes sentences** |
| `src/shape_ai/describe/captions.py` | Cleans the training sentences |
| `src/shape_ai/describe/wording.py` | Turns facts and guesses into sentences |
| `src/shape_ai/describe/eyes.py` | CLIP, built from its parts |
| `src/shape_ai/describe/clip_file.py` | Downloads CLIP and reads its weights safely |
| `src/shape_ai/describe/pieces.py` | Cuts words into the pieces CLIP knows |
| `scripts/prepare_captions.py` | Lets CLIP look at all training photos once |
| `scripts/build_photo_store.py` | Builds the store of similar photos |
| `scripts/prepare_lessons.py` | Makes 16,000 practice pictures of held things |
| `scripts/train_writer.py` | Trains the writer |
| `scripts/evaluate_writer.py` | Scores it on new photos |
| `tests/test_describe.py` | Automatic checks |

## Try it yourself

- Ask for a description, turn the object by 20 degrees and ask again. What changes?
- Set `BOLDNESS` in `writer.py` to 0.2 and then to 1.2. Which sentences are safer, and which are
  more fun?
- Set `SENTENCES` to 1, so that CLIP cannot choose. How often is the sentence wrong now?
