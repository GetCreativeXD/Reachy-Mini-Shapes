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

## Files

| File | What it does |
|---|---|
| `src/shape_ai/data/config.py` | Every setting: seed, counts, sizes, square and rectangle rule |
| `src/shape_ai/data/generator.py` | Draws one image from a seed, class and number |
| `src/shape_ai/data/preprocess.py` | Resizes any image for the model without stretching it |
| `src/shape_ai/data/build.py` | Saves the dataset, checks it, draws the preview |
| `scripts/generate_dataset.py` | The command you run |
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

**Train, validation and test.** Each class is split 280 / 60 / 60.

- *Train*: the model learns from these.
- *Validation*: you compare versions of the model with these.
- *Test*: use these once, at the end. If you keep adjusting the model until the
  test score looks good, that score no longer tells you how it does on new images.

**Shortcuts.** A model uses any clue that works, even a wrong one. If all circles
were red, it could learn "red" instead of "round". So color, position, rotation,
noise and area are picked the same way for every class.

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
the model never sees shapes inside the gap, so its answers there are guesses.

## Why preprocessing adds strips

The images are 160 x 120, wider than tall like a camera frame. The model gets
96 x 96. Squashing one into the other shrinks width more than height, and a square
comes out as a rectangle. `letterbox` shrinks both sides equally and fills the
empty strips with the usual border color. Use the same function for webcam and
robot frames later.

## Choices that were guesses

All of these are in `config.py` and easy to change:

- the 1.4 minimum rectangle ratio
- the 160 x 120 image size (the model size, 96, is in `preprocess.py`)
- triangles have no corner under 45 degrees
- shapes are filled, fully visible, and clearly lighter or darker than the background

These are clean drawings. A high score on them does not show that the model will
work on camera photos, which have shadows, tilted views and clutter.
