# The shape dataset

This step draws 1,600 labeled pictures for the classifier to learn from: 400
each of circles, triangles, squares and rectangles, one shape per picture.

![Sample images, with what the model receives below each one](dataset_preview.png)

## Run it

First follow the setup in the main README, and activate the virtual environment.
Then run these from the project folder:

```bash
python scripts/generate_dataset.py              # create data/shapes/ (about 10 seconds)
python scripts/generate_dataset.py --verify     # redraw every image and compare
python scripts/generate_dataset.py --preview    # redraw docs/dataset_preview.png
python -m pytest tests/test_dataset.py          # run the tests
```

The first command never overwrites. To make a different dataset, choose another
folder: `python scripts/generate_dataset.py --seed 7 --output data/shapes_seed7`.

To see a training batch the way the model does:

```bash
python scripts/inspect_batch.py                 # prints checks, saves reports/training_batch.png
```

## Files

| File | What it does |
|---|---|
| `src/shape_ai/data/config.py` | Every setting: seed, counts, sizes, square and rectangle rule |
| `src/shape_ai/data/generator.py` | Draws one image from a seed, class and number |
| `src/shape_ai/data/preprocess.py` | Resizes any image for the model without stretching it |
| `src/shape_ai/data/build.py` | Saves the dataset, checks it, draws the preview |
| `scripts/generate_dataset.py` | The command you run |
| `scripts/inspect_batch.py` | Checks and draws one training batch |
| `tests/test_dataset.py` | Checks the promises made on this page |

The images go to `data/shapes/<split>/<class>/`. `labels.csv` beside them lists
the facts used to draw each image. `dataset_info.json` holds the recipe and a
fingerprint, a short code calculated from every pixel. Git ignores the images
because the seed can always bring them back.

## Ideas to learn here

**Seed.** A computer's random numbers come from a starting number, the seed. The
same seed gives the same "random" picture. When a later model scores better, you
then know the model changed and the data did not. Newer versions of NumPy or Pillow
could draw slightly differently; `--verify` would tell you.

Another kind of computer can also differ a tiny bit. Between a Linux machine and a
Mac, 1,595 of the 1,600 images were identical and 5 training images differed in one
pixel each. That is too small to matter for training, but it changes the whole
fingerprint, so only compare fingerprints made on the same kind of computer.

**Train, validation and test.** Each class is split 280 / 60 / 60.

- *Train*: the model learns from these.
- *Validation*: you compare versions of the model with these.
- *Test*: use these once, at the end. If you keep adjusting the model until the
  test score looks good, that score no longer tells you how it does on new images.

**Shortcuts.** A model uses any clue that works, even a wrong one. If all circles
were red, it could learn "red" instead of "round". So color, position, rotation,
noise and area are picked the same way for every class.

**Batch.** The model learns from a few images at a time, called a batch. A batch
of 32 has the shape `(32, 3, 160, 160)`: 32 images, 3 color channels, 160 x 160 pixels.

**Augmentation.** Each time a training image is used, it is randomly mirrored,
turned and brightened or darkened, so the model sees more variety. This happens
in `src/shape_ai/model/dataset.py`, after the split and only for training images.
So changed copies of one image can never end up in two splits.

## When is it a rectangle?

Side ratio means long side divided by short side.

| Side ratio | Label |
|---|---|
| exactly 1.0 | square |
| between 1.0 and 1.4 | never generated |
| 1.4 to 2.5 | rectangle |

In geometry a square is also a rectangle, so we need our own rule. A shape with
ratio 1.05 looks like a square to anyone, and calling it a rectangle would teach
the model from labels nobody can see. The gap keeps every label clear. The cost:
these pictures have no shapes inside the gap. The busy-room pictures
start rectangles at 1.2, because people also draw and name shorter ones.

## Why preprocessing adds strips

The images are 160 x 120, wider than tall like a camera frame. The model gets
160 x 160. Squashing one into the other shrinks width more than height, and a square
comes out as a rectangle. `letterbox` shrinks both sides equally and fills the
empty strips with the usual border color. Use the same function for webcam and
robot frames later.

## Differences from the step files

- **Folder.** Step 01 says `data/raw/`. The originals are in `data/shapes/`,
  already split. Preprocessing happens in memory, so it never changes them.
- **Size.** Step 02 suggests a size "such as 128x128". We began with 96 x 96, which
  trains faster. Thin pen lines in photos disappeared at that size, so it is now 160 x 160.
- **Online images.** None were downloaded. One set was made with somebody else's program;
  its license is in [flatshapenet.md](flatshapenet.md).

## Choices that were guesses

All of these are in `config.py` and easy to change:

- the 1.4 minimum rectangle ratio
- the 160 x 120 image size (the model size, 160, is in `preprocess.py`)
- triangles have no corner under 45 degrees
- shapes are filled, fully visible, and clearly lighter or darker than the background

These are clean drawings. A high score on them does not show that the model will
work on camera photos, which have shadows, tilted views and clutter.
