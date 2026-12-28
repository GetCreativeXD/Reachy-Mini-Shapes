# The first PyTorch model

A small neural network, trained from zero on our own images, that answers circle,
triangle, square or rectangle. This covers steps 04 and 05 of the plan.

## Run it

From the project folder, with the environment active (see the README):

```bash
python scripts/generate_dataset.py          # only if data/shapes is missing
python scripts/generate_extra_images.py     # only if data/extra is missing
python scripts/generate_scenes.py           # only if data/scenes is missing; about a minute
python scripts/download_open_images.py      # only if data/objects is missing
python scripts/train_cnn.py                 # took 64 minutes on a 4-core computer
python scripts/evaluate_cnn.py --split validation                  # while you experiment
python scripts/evaluate_cnn.py --split validation --stress shadow  # or noise
python scripts/evaluate_cnn.py --split validation --extra          # outlined and unknown shapes
python scripts/evaluate_cnn.py --split validation --scenes         # shapes in a busy room
python scripts/evaluate_cnn.py              # the final test score
python scripts/evaluate_cnn.py --photos     # on photos; also --flatshapenet, --objects
python scripts/predict_cnn.py data/shapes/test/circle/circle_0340.png
python -m pytest tests/test_cnn.py tests/test_extra.py tests/test_scenes.py   # checks
```

Training also uses photos of real objects, see [object_photos.md](object_photos.md), and your
own webcam photos, if you took any, see [webcam_photos.md](webcam_photos.md). It replaces `models/shape_cnn.pt`, so build the vector
store again afterwards. Your numbers may differ slightly from the ones
below, because another processor or graphics card rounds differently.

The graphics card is used automatically if there is one. This was only tested on a normal
processor. If a Mac's graphics chip gives an error, add `--device cpu`.

## Results

Unseen test images. The CNN's settings were final before these were scored.

| Test images | Right reply | Named a wrong shape |
| --- | --- | --- |
| Clean (240) | **100%** | 0 |
| Outlined shapes and unknown shapes (510) | 96% | 19 |
| Drawn busy room and notebook pages (475) | 89% | 38 |
| FlatShapeNet, wobbly and dashed lines (280) | 95% | 8 |
| **Ben's photos (11)** | **10 of 11** | **1** |
| **Photos of real objects (175)** | **74%** | **26** |

This is what the program says, with the 80% rule, the closer looks explained below, and the
[outline finder](outline_finder.md) for objects you hold up. "I'm
not sure" is the right reply for an unknown shape. With shadow or with very strong noise the model
alone gets 95.0% right, when it must always answer. OpenCV rules get 68.3%
and 65.8%.

**Read the photo score with care.** Eleven photos are very few: one more or less is 9 points.
They show six drawings and objects, and no square. No photo of these was used for training,
but some of them showed us what to improve, and they were taken in the same rooms. New
photos will probably score lower.

### Versions of the model

These scores are from before the outline finder was added.

| Right replies | Drawn pictures only | With Ben's photos | With object photos (now) |
| --- | --- | --- | --- |
| Photos of real objects (175) | not measured | 66 | **116** |
| Ben's 11 test photos | 2 | 8 | 10 |
| Ben's 25 webcam pictures | not measured | 20 | 21 |
| Drawn busy room (475) | not measured | 420 | 431 |
| Lines in the background (not trained, validation) | 81.7% | 65.8% | 76.2% |
| Edge partly covered by a disc (not trained, validation) | 90.4% | 77.1% | 77.9% |
| Second shape on top (not trained, validation) | 27.1% | 27.5% | 22.9% |

The new model also has a price. On Ben's test photos, moved or made smaller, it now names 8
of 55 wrongly, and it was 3 before. It calls the Kindle a square.

The last three rows are forced answers. In use, the model mostly says "I'm not sure" there.

### What the photos changed

The first photos were nearly all "I'm not sure". Four changes helped:

1. **Larger pictures:** 160x160 instead of 96x96. A thin pen line was less than a pixel wide.
2. **A second view of the picture** that shows thin lines (`show_lines` in `network.py`).
3. **More lifelike practice pictures:** notebook pages, faint pen lines, objects with prints.
4. **Closer looks.** The program first looks for a pen drawing, see the next part. When the model is unsure, the program looks at the middle of the
   picture, then closer still. A small triangle that got 38% in the whole picture got nearly
   100% close up. A closer look must be 90% sure, and it stops once the model is sure that
   the shape is unknown. Without that last rule, it named 40 unknown shapes wrongly, not 9.

### Photos of real objects

We added 515 photos of clocks, coins, books, cushions, road signs and more to the training,
and kept 175 others for testing. The network is the same size and started from zero again.

| Test photos of objects | Before | Now |
| --- | --- | --- |
| Right reply | 66 of 175 | **116 of 175** |
| Named a wrong shape | 33 | 24 |
| "I'm not sure" about one of our shapes | 76 | 35 |
| Road signs only, right | 20 of 51 | 44 of 51 |
| Flying discs, never in training | 6 of 9 | 8 of 9 |
| Calculators, never in training | 1 of 5 | 4 of 5 |
| Light switches, never in training | 2 of 14 | 2 of 14 |

So the model did not only memorize the objects. Light switches still fail: mostly it names
the rectangular button instead of the square plate around it.

### Finding the drawing (`drawing_finder.py`)

Two things went wrong with the first live webcam pictures:

- **The drawing was not in the middle, or it was small.** The closer looks only covered the
  middle of the picture.
- **Drawings on the page behind showed through.** The model then saw a rectangle inside a
  faint circle, plus creases in the paper, and said "I'm not sure".

Now the program first makes a clean copy of the drawing, before the model looks:

1. Search the whole picture for thin dark lines with even, empty paper around them.
2. Keep only lines at least 45% as dark as the pen line. This drops the page behind.
3. Copy the largest drawing onto plain light gray paper, in the middle, at a fixed size.

The scores in this part are from before the object photos were added.

The CNN judges that copy. The search itself never decides the shape. If the CNN is not sure
about the copy, the program looks at the real picture, as before. This needed no training.

| Right answers | Without the copy | With the copy |
| --- | --- | --- |
| Ben's 10 webcam drawings (used to find this fix) | 2 | 8 |
| Ben's 11 test photos | 8 | 8 |
| The same photos, moved or made smaller in five ways (55) | 11 | 34 |
| FlatShapeNet (280) | 271 | 269 |
| Drawn busy room (475) | 422 | 420 |

The webcam score is too good to be true for new drawings, because we built the fix with
those pictures. The price is a few more wrong names: 7 instead of 5 on FlatShapeNet, 20
instead of 17 in the busy room, and 3 instead of 2 on the moved photos.

The search finds pen lines, not objects. A Kindle, a coaster or a tissue box still has to be
recognized from the picture itself, and a coaster and a tissue box were both "not sure".

### "I'm not sure"

The model has a fifth answer, *unknown*. The reply is "I'm not sure" when unknown is the
most likely answer, or when no answer reaches 80%. The 80% is still a starting guess.

It trained on nine kinds of unknown pictures: pentagon, hexagon, star, cross, half circle,
L-shape, ellipse, blob and empty. **Four more kinds were kept out of training**, to see
whether it learned "none of my four shapes" or only memorized the nine:

| Never seen in training | "I'm not sure" |
| --- | --- |
| Heart, arrow, crescent | 100% |
| Trapezoid | **80%** |
| In a busy room: heart, crescent | 100% |
| In a busy room: arrow | 93% |
| In a busy room: trapezoid | 80% |

A trapezoid looks a lot like a rectangle or a cut-off triangle, and 6 of 30 got a wrong,
confident answer. An arrow is a rectangle with a triangle on it, and in a busy room the
model sometimes sees only the rectangle. So the idea carries over to new shapes, but not to every close look-alike.
We could add trapezoids to training, but then they could no longer serve as this check.

![Mistakes on the extra test images](../reports/cnn/test_extra_mistakes.jpg)

### Weak spots

![Mistakes in a drawn busy room](../reports/cnn/test_scenes_mistakes.jpg)

- **Empty pages.** Only 6 of 15 drawn empty pages are called a rectangle.
- **Squares** in a busy room: 83% right. Since people draw short rectangles, the two are now
  closer together.
- **Small or tilted objects among other things**, such as a Kindle on a full table.
- **Colors of equal brightness**, because the model does not look at color.

## How it works

### The model (`network.py`)

An image is a grid of numbers. The network has 440,517 adjustable numbers, called weights,
that turn this grid into five scores.

1. **Remove color.** Make the image gray and give every image the same contrast. Add a
   second version in which each pixel is compared with its neighbors, which shows thin lines.
2. **Five convolution blocks.** Each slides small 3x3 filters over the image. A filter
   gives a high number where it finds its pattern. Then pooling halves the image, so the
   next block sees a larger part of the shape.
3. **Summary.** For each of 128 filters, keep the average ("how much of this is there?")
   and the maximum ("is it anywhere?"). These 256 numbers are the *embedding*, which
   [vector search](vector_search.md) reuses to find similar images.
4. **Dropout and a final layer.** One score per answer: four shapes and unknown.

*Softmax* then turns the scores into probabilities that add up to 100%. The CNN alone picks
the class. Vector search may explain an answer, but never choose it.

### The loss

Training needs one number for "how wrong was that?". Cross-entropy looks only at the
probability given to the correct class:

| Probability for the correct class | Loss |
| --- | --- |
| 99% | 0.01 |
| 50% | 0.69 |
| 20% (guessing) | 1.61 |
| 1% | 4.61 |

Being confident and wrong costs the most. If the loss stays near 1.61, the network has
learned nothing.

### The training loop (`training.py`)

For every batch of 32 images:

1. **Forward:** the network guesses.
2. **Loss:** measure how wrong the guesses are.
3. **Backward:** work out, for every weight, which direction would lower the loss. These
   directions are the *gradients*.
4. **Step:** move every weight a little that way. AdamW chooses how far.

Going through all training images once is an *epoch*: 6,850 drawn pictures, and 19 photos
shown five times each. We do 36. After each one we
measure 1,288 validation images and save the network if its validation loss is the lowest
so far. That saved file is the *checkpoint*. The best one came from epoch 35.

### The training curves

![Training curves](../reports/cnn/training_curves.png)

If the training line kept improving while validation got worse, the network would be
memorizing. That is *overfitting*. Here validation is even better than training. That is
normal in this case: by the end, every training image may get shadow and noise, while many
validation images are clean.

### Training on shadow and noise (`dataset.py`)

Each time an image is shown, it may get a random shadow (half of the time) and random noise
(half of the time). The network never sees the same spoiled picture twice, so it cannot
memorize the spoiling. This is called *augmentation*. The shadow and noise tests use
separate code, so they are not copies of the training effects.

Showing the hardest images from the start did not work: after 5 epochs it was still
guessing. So training begins with clean images and adds shadow and noise little by little
during the first 40% of the epochs. This is called *curriculum learning*.

## What went wrong first

The first network received the color images and stayed at about 25% for 40 epochs: pure
guessing. It could memorize 64 images, so the code and labels were fine. Short trials on
validation images showed the reason:

| Change (8 to 12 epochs) | Last validation accuracy |
| --- | --- |
| None | 24% |
| Same contrast for every image | 43% |
| Gray, and the same contrast | 76% |
| The same, plus randomly swapping light and dark | 82% |

Every image has random colors that say nothing about its shape, and they hid the useful
signal. The trials stopped after a fixed time, so they did not all run equally long. Read
the table as a direction, not as exact scores.

One cost: a shape as bright as its background, such as some reds on some greens, nearly
disappears in gray. Our dataset always has a brightness difference. A real room may not.

## What went wrong second

With shadows, noise and unknown shapes, the small first network was not enough. All of
these were trained on the same images and scored on validation images:

| Network | Epochs | Clean | Shadow | Noise |
| --- | --- | --- | --- | --- |
| The first design | 45 | 90% | 69% | 67% |
| Twice as many filters at the end | 45 | 94% | 68% | 68% |
| Two convolutions per block, average only | 15 | 87% | 80% | 67% |
| The same, average **and maximum** | 15 | 100% | 82% | 95% |

Even its *training* accuracy stopped near 75%. That is *underfitting*: the network is too
simple for the job, and more epochs do not help. Adding the maximum made the biggest
difference. The last two trials were stopped early, so read these as a direction.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/data/extra.py` | Draws the outlined and unknown shapes |
| `src/shape_ai/data/scenes.py` | Draws shapes held up in a busy room |
| `src/shape_ai/model/network.py` | The network |
| `src/shape_ai/model/dataset.py` | Loads images and makes random variations for training |
| `src/shape_ai/model/training.py` | Settings and the training loop |
| `src/shape_ai/model/checkpoint.py` | Saves and loads a trained network |
| `src/shape_ai/model/evaluation.py` | Accuracy, precision, recall, F1, confusion matrix |
| `src/shape_ai/model/plots.py` | Draws the pictures in `reports/cnn/` |
| `src/shape_ai/model/predictor.py` | Classifies one image, or says "I'm not sure" |
| `src/shape_ai/model/drawing_finder.py` | Finds a pen drawing anywhere in the picture and makes a clean copy |
| `scripts/*_cnn.py`, `scripts/generate_extra_images.py` | The commands above |

## Experiment record

- Dataset: seed 42, 280 training, 60 validation and 60 test images per class, fingerprint
  starting `2a26d3c1d8d0`. The clean test images are unchanged since the first model.
- Extra images: seed 1042, 930 training, 228 validation and 510 test images, fingerprint
  starting `85b540881c9b`. See `docs/extra_preview.png`.
- Busy rooms: seed 2042, 3,680 training, 375 validation and 475 test images, fingerprint
  starting `67788eff0a13`. See `docs/scenes_preview.png`.
- FlatShapeNet: 1,120 training, 205 validation and 280 test images.
- Photos: 19 for training, 11 for testing. Not in git.
- Settings: seed 42, 36 epochs, batch size 32, peak learning rate 0.003, weight decay 0.01.
- PyTorch 2.16.0, on a processor. Choices were made on validation images. The test images
  were scored after the settings were final.
- All numbers are in `reports/cnn/*.json`.

## Try it yourself

- In `extra.py`, move `"trapezoid"` to `TRAINED_KINDS`, generate the images into a new folder
  and train with `--extra-data`. Do the look-alikes improve?
- Change `epochs` to 10 in `training.py`, train, and look at the curves.
- In `predictor.py`, set `CLOSER_LOOKS` to `()` and run `evaluate_cnn.py --photos`. Which
  photos does the program no longer recognize?
