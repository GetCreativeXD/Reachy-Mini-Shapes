# The first PyTorch model

A small neural network, trained from zero on our own images, that answers circle,
triangle, square or rectangle. This covers steps 04 and 05 of the plan.

## Run it

From the project folder, with the environment active (see the README):

```bash
python scripts/generate_dataset.py          # only if data/shapes is missing
python scripts/generate_extra_images.py     # only if data/extra is missing
python scripts/generate_scenes.py           # only if data/scenes is missing; about a minute
python scripts/train_cnn.py                 # took 12 minutes on a 4-core computer
python scripts/evaluate_cnn.py --split validation                  # while you experiment
python scripts/evaluate_cnn.py --split validation --stress shadow  # or noise
python scripts/evaluate_cnn.py --split validation --extra          # outlined and unknown shapes
python scripts/evaluate_cnn.py --split validation --scenes         # shapes in a busy room
python scripts/evaluate_cnn.py              # the final test score
python scripts/predict_cnn.py data/shapes/test/circle/circle_0340.png
python -m pytest tests/test_cnn.py tests/test_extra.py tests/test_scenes.py   # checks
```

Training also uses your webcam photos, if you took any: see
[webcam_photos.md](webcam_photos.md). It replaces `models/shape_cnn.pt`, so build the vector
store again afterwards. Your numbers may differ slightly from the ones
below, because another processor or graphics card rounds differently.

The graphics card is used automatically if there is one. This was only tested on a normal
processor. If a Mac's graphics chip gives an error, add `--device cpu`.

## Results

Unseen test images. The CNN's settings were final before these were scored.

| Test images | CNN | OpenCV rules |
| --- | --- | --- |
| Clean (240) | **100%** | 100% |
| Half in shadow (240) | **97.1%** | 68.3% |
| Very strong noise (240) | **98.3%** | 65.8% |
| Outlined circles, triangles, squares, rectangles (120) | 99% | 100% |
| Unknown shapes, should get "I'm not sure" (390) | 98% | 97% |
| Our shapes in a drawn busy room (240) | **96%** | 8% |
| Unknown shapes, or none, in a drawn busy room (220) | 94% | 93% |

In the last four rows, a reply counts as right only after the 80% confidence rule below.
**None of these are real photos.** The score on your webcam is still unknown.

### Three versions of the model

The first was trained on clean images only. The second added shadow, noise, outlined and
unknown shapes. The third, now in use, added drawn busy rooms. All were scored on the same
validation images, except that the first was never scored on busy rooms:

| Validation images | First | Second | Now |
| --- | --- | --- | --- |
| Clean | 97.5% | 100% | 100% |
| Half in shadow | 47.1% | 84.2% | 94.6% |
| Very strong noise | 25.0% | 96.2% | 97.1% |
| Drawn busy room, with unknown shapes | | 53.1% | 96.1% |
| Lines in the background (not trained) | 25.0% | 21.7% | 81.7% |
| Edge partly covered by a disc (not trained) | 85.4% | 72.9% | 90.4% |
| Second shape on top (not trained) | 60.0% | 27.1% | 27.1% |

The lines and the disc are drawn by other code than the busy rooms, so the model learned
something more general than our own drawing style.

A second shape on top is still a weak spot. The model says "I'm not sure" to 171 of those
240, but when it does name a shape, only 65% are right. It was 81% before.

### "I'm not sure"

The model has a fifth answer, *unknown*. The reply is "I'm not sure" when unknown is the
most likely answer, or when no answer reaches 80%. The 80% is still a starting guess.

It trained on nine kinds of unknown pictures: pentagon, hexagon, star, cross, half circle,
L-shape, ellipse, blob and empty. **Four more kinds were kept out of training**, to see
whether it learned "none of my four shapes" or only memorized the nine:

| Never seen in training | "I'm not sure" |
| --- | --- |
| Heart, arrow, crescent | 100% |
| Trapezoid | **70%** |
| In a busy room: heart, crescent | 100% |
| In a busy room: arrow | **73%** |
| In a busy room: trapezoid | **67%** |

A trapezoid looks a lot like a rectangle or a cut-off triangle, and 9 of 30 got a wrong,
confident answer. An arrow is a rectangle with a triangle on it, and in a busy room the
model sometimes sees only the rectangle. So the idea carries over to new shapes, but not to every close look-alike.
We could add trapezoids to training, but then they could no longer serve as this check.

![Mistakes on the extra test images](../reports/cnn/test_extra_mistakes.png)

### Mistakes in a busy room

![Mistakes in a drawn busy room](../reports/cnn/test_scenes_mistakes.png)

When it named a shape in a busy room, 94% were right. The wrong ones were nearly all unknown
shapes, mostly arrows and trapezoids. Shapes with almost the same brightness as the
background are hard too, because the model does not look at color.

## How it works

### The model (`network.py`)

An image is a grid of numbers. The network has 292,661 adjustable numbers, called weights,
that turn this grid into five scores.

1. **Remove color.** Make the image gray and give every image the same contrast.
2. **Four convolution blocks.** Each slides small 3x3 filters over the image. A filter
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

Going through all 4,950 training images once is an *epoch*. We do 40. After each one we
measure 1,068 validation images and save the network if its validation loss is the lowest
so far. That saved file is the *checkpoint*. The best one came from epoch 37.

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
| `scripts/*_cnn.py`, `scripts/generate_extra_images.py` | The commands above |

## Experiment record

- Dataset: seed 42, 280 training, 60 validation and 60 test images per class, fingerprint
  starting `2a26d3c1d8d0`. The clean test images are unchanged since the first model.
- Extra images: seed 1042, 930 training, 228 validation and 510 test images, fingerprint
  starting `85b540881c9b`. See `docs/extra_preview.png`.
- Busy rooms: seed 2042, 2,900 training, 360 validation and 460 test images, fingerprint
  starting `af16e12c710b`. See `docs/scenes_preview.png`.
- Webcam photos: none yet.
- Settings: seed 42, 40 epochs, batch size 32, peak learning rate 0.003, weight decay 0.01.
- PyTorch 2.16.0, on a processor. Choices were made on validation images. The test images
  were scored after the settings were final.
- All numbers are in `reports/cnn/*.json`.

## Try it yourself

- In `extra.py`, move `"trapezoid"` to `TRAINED_KINDS`, generate the images into a new folder
  and train with `--extra-data`. Do the look-alikes improve?
- Change `epochs` to 10 in `training.py`, train, and look at the curves.
- In `network.py`, replace `remove_color(images)` with `images`, and `conv_block(1, 16, layers=1)`
  with `conv_block(3, 16, layers=1)`. Does it still learn? The first model did not.
