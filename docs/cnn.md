# The first PyTorch model

A small neural network, trained from zero on our own images, that answers circle,
triangle, square or rectangle. This covers steps 04 and 05 of the plan.

## Run it

From the project folder, with the environment active (see the README):

```bash
python scripts/generate_dataset.py                 # only if data/shapes is missing
python scripts/train_cnn.py                        # took 2 minutes on a 4-core computer
python scripts/evaluate_cnn.py --split validation  # while you experiment
python scripts/evaluate_cnn.py                     # the final test score
python scripts/predict_cnn.py data/shapes/test/circle/circle_0340.png
python -m pytest tests/test_cnn.py                 # checks, about 10 seconds
```

Training replaces `models/shape_cnn.pt`. Your numbers may differ slightly from the ones
below, because another processor or graphics card rounds differently.

The graphics card is used automatically if there is one. This was only tested on a normal
processor. If a Mac's graphics chip gives an error, add `--device cpu`.

## Results

| Images | CNN | OpenCV rules |
| --- | --- | --- |
| **Test, 240 unseen images** | **98.3%** | **100%** |
| Validation, clean | 97.5% | 100% |
| Validation, edge partly covered | 85.4% | 49.6% |
| Validation, second shape on top | 60.0% | 13.8% |
| Validation, half in shadow | 47.1% | 70.0% |
| Validation, very strong noise | 25.0% | 60.4% |
| Validation, lines in the background | 25.0% | 0.0% |

With four classes, guessing gives 25%.

![Confusion matrix](../reports/cnn/test_confusion_matrix.png)

**All four test mistakes are rectangles called squares.** Their long side is only 1.40 to
1.57 times the short side, close to the smallest ratio in the dataset (1.4):

![Test mistakes](../reports/cnn/test_mistakes.png)

**The OpenCV rules win on clean images.** These images are what the rules were written
for: one plain shape on a plain background. The CNN is much better when part of the shape is
hidden, and worse with shadow and noise. It never saw any of those effects in training,
and the rules were not tuned for them either.

### "I'm not sure"

Below 80% confidence the answer is "I'm not sure". On the test images it answered 213
times, all correct, and was unsure 27 times. The 80% is a starting guess, not a proven
best value. Try `--threshold 0.6`, on validation images.

**The threshold does not protect against things the network never learned.** I drew 40
pictures of each of these:

| Picture | Answers |
| --- | --- |
| Blank | "I'm not sure" 40 times |
| Hexagon | "I'm not sure" 32 times, square 8 times |
| Pentagon | square 40 times |
| Star | triangle 40 times |
| Only noise | triangle 40 times |
| Square drawn as an outline, not filled | triangle 40 times |

The four probabilities always add up to 100%, so "none of these" is not an answer it can
give. High confidence means "most like this one of the four", not "certainly right". This
must be solved before the robot looks at a real room.

## How it works

### The model (`network.py`)

An image is a grid of numbers. The network has 60,660 adjustable numbers, called weights,
that turn this grid into four scores.

1. **Remove color.** Make the image gray and give every image the same contrast.
2. **Four convolution blocks.** Each slides small 3x3 filters over the image. A filter
   gives a high number where it finds its pattern. Then pooling halves the image, so the
   next block sees a larger part of the shape.
3. **Average.** 64 numbers remain. This summary is the *embedding*, which the vector
   search step can reuse to find similar images.
4. **Dropout and a final layer.** One score per class.

*Softmax* then turns the scores into probabilities that add up to 100%. The CNN alone picks
the class. Vector search may later explain an answer, but never choose it.

### The loss

Training needs one number for "how wrong was that?". Cross-entropy looks only at the
probability given to the correct class:

| Probability for the correct class | Loss |
| --- | --- |
| 99% | 0.01 |
| 50% | 0.69 |
| 25% (guessing) | 1.39 |
| 1% | 4.61 |

Being confident and wrong costs the most. If the loss stays near 1.39, the network has
learned nothing.

### The training loop (`training.py`)

For every batch of 32 images:

1. **Forward:** the network guesses.
2. **Loss:** measure how wrong the guesses are.
3. **Backward:** work out, for every weight, which direction would lower the loss. These
   directions are the *gradients*.
4. **Step:** move every weight a little that way. AdamW chooses how far.

Going through all 1,120 training images once is an *epoch*. We do 40. After each one we
measure the 240 validation images and save the network if its validation loss is the lowest
so far. That saved file is the *checkpoint*. The best one came from epoch 38.

### The training curves

![Training curves](../reports/cnn/training_curves.png)

If the training line kept improving while validation got worse, the network would be
memorizing. That is *overfitting*. Here the two lines end together, so there is no sign of
it. The jumps in the middle are normal while the steps are still large.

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

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/model/network.py` | The network |
| `src/shape_ai/model/dataset.py` | Loads images and makes random variations for training |
| `src/shape_ai/model/training.py` | Settings and the training loop |
| `src/shape_ai/model/checkpoint.py` | Saves and loads a trained network |
| `src/shape_ai/model/evaluation.py` | Accuracy, precision, recall, F1, confusion matrix |
| `src/shape_ai/model/plots.py` | Draws the pictures in `reports/cnn/` |
| `src/shape_ai/model/predictor.py` | Classifies one image, or says "I'm not sure" |
| `scripts/*_cnn.py` | The commands above |

## Experiment record

- Dataset: seed 42, 280 training, 60 validation and 60 test images per class, fingerprint
  starting `2a26d3c1d8d0`.
- Settings: seed 42, 40 epochs, batch size 32, peak learning rate 0.002, weight decay 0.01.
- PyTorch 2.16.0, on a processor. Choices were made on validation images. The test images
  were scored after the settings were final.
- All numbers are in `reports/cnn/*.json`.

## Try it yourself

- Change `epochs` to 10 in `training.py`, train, and look at the curves.
- In `network.py`, replace `remove_color(images)` with `images`, and `conv_block(1, 16)`
  with `conv_block(3, 16)`. It should get stuck near 25%.
