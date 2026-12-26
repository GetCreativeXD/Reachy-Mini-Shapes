# Step 03: the OpenCV baseline

A baseline is a simple method you measure first. It tells you whether a trained
model is worth the effort: if the model cannot beat it, the model is not helping yet.

This one learns nothing. A person wrote every rule, so you can always see why it
gave an answer.

## Run it

Set up the project first (see the main README), then run from the project folder:

```bash
source .venv/bin/activate
python scripts/generate_dataset.py                       # only if data/shapes is missing
python -m pytest tests/test_opencv_baseline.py           # check the rules
python scripts/run_opencv_baseline.py                    # score on validation images
python scripts/run_opencv_baseline.py --split test       # the final score
python scripts/run_opencv_baseline.py --stress shadow    # also: noise, covered, overlap, clutter
python scripts/run_opencv_baseline.py --image my_picture.png
```

Scores and pictures of mistakes are saved in `reports/opencv_baseline/`. With `--image`,
it also prints where the shape is and saves a copy with the label, outline and bounding
box drawn on it in `data/annotated/`.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/baseline/opencv_shapes.py` | The rules: takes an image, returns a label and the reason |
| `src/shape_ai/baseline/draw.py` | Draws the outline, bounding box and label on a picture |
| `src/shape_ai/baseline/evaluate.py` | Accuracy, confusion matrix, precision and recall |
| `scripts/run_opencv_baseline.py` | Runs the rules on the dataset or on one picture |
| `tests/test_opencv_baseline.py` | Checks the rules on shapes drawn on the spot |

## How it decides

1. **Estimate the background.** It looks at the outer edge of the picture and fits a
   smooth slope of color through it.
2. **Make a mask.** Pixels far from the background color become white, the rest black.
   Otsu's method picks the cut-off. If the two groups barely differ, the answer is
   `unknown`.
3. **Find the contour**, the line of points around the largest white region. If it is
   tiny, fills the picture or has dents, the answer is `unknown`.
4. **Count corners** after simplifying the outline to a few straight lines.
5. **Apply the rules**, and report the bounding box: the upright box around the shape.

The Step 03 plan converts to grayscale first. This code measures color distance from the
background instead, because a red shape on a green background can turn into the same
gray and disappear.

| Corners | Extra check | Answer |
| --- | --- | --- |
| 3 | none | triangle |
| 4 | square corners, long side / short side below 1.2 | square |
| 4 | square corners, long side / short side 1.2 or more | rectangle |
| 7 or more | round outline | circle |
| anything else | | unknown |

Rotation does not matter, because the sides are measured with the tightest box at any
angle, not an upright one.

The 1.2 limit is a choice. In our dataset squares are exactly 1.0 and rectangles start
at 1.4, so nothing falls between them. Real objects will. The other limits are at the
top of `opencv_shapes.py`. They were first guesses and worked without tuning.

## Results

| Images | Correct | Accuracy | Wrong shape | Unknown |
| --- | --- | --- | --- | --- |
| Test | 240 of 240 | **100%** | 0 | 0 |
| Validation | 240 of 240 | 100% | 0 | 0 |
| Validation, shadow over the right half | 168 of 240 | 70.0% | 7 | 65 |
| Validation, very strong noise | 145 of 240 | 60.4% | 0 | 95 |
| Validation, edge partly covered | 119 of 240 | 49.6% | 2 | 119 |
| Validation, overlapped by a second shape | 33 of 240 | 13.8% | 3 | 204 |
| Validation, cluttered background | 0 of 240 | 0% | 0 | 240 |

Confusion matrix for the test images. Rows are the true shape, columns are the answer,
and the diagonal is correct:

| true \ answer | circle | triangle | square | rectangle | unknown |
| --- | --- | --- | --- | --- | --- |
| circle | 60 | 0 | 0 | 0 | 0 |
| triangle | 0 | 60 | 0 | 0 | 0 |
| square | 0 | 0 | 60 | 0 | 0 |
| rectangle | 0 | 0 | 0 | 60 | 0 |

### What 100% means here

It does not mean shape recognition is solved. The dataset has one clean, filled shape
on a smooth background, which is exactly what these rules assume. The stress tests
break those assumptions on purpose, and the score drops quickly.

So the trained model cannot beat the baseline on the clean test images; it can only
match it. The harder images are where learning can show an advantage.

### Example mistakes

There were no mistakes on the clean images, so these come from the stress tests.

![Mistakes caused by a shadow](../reports/opencv_baseline/validation_shadow_mistakes.png)

The magenta line is the outline the code found. With a shadow, it often outlines the
shadow's edge, which has four corners, and answers "rectangle". It has no idea what a
shadow is. With a covered edge, the disc adds dents or corners:

![Mistakes caused by a covered edge](../reports/opencv_baseline/validation_covered_mistakes.png)

Two touching objects become one region with one outline, so the overlap test fails most
of the time. (The correct answer there is the original shape, not the square on top.)

![Mistakes caused by overlapping shapes](../reports/opencv_baseline/validation_overlap_mistakes.png)

A cluttered background breaks it completely. Everything that is not background color
counts as "the shape", so the lines and the shape join into one spiky region. Every
answer was `unknown`, which is at least better than a wrong shape:

![Mistakes caused by clutter](../reports/opencv_baseline/validation_clutter_mistakes.png)

## Words worth knowing

- **Accuracy:** the share of all answers that were right.
- **Recall:** of all real squares, how many were called square?
- **Precision:** of everything called square, how many really were?
- **Train, validation, test:** adjust on train, compare choices on validation, and
  measure once on test. Tuning on test makes the score look better than it is.

## Try it yourself

In `opencv_shapes.py`, change `corner_tolerance` from 0.03 to 0.01, then to 0.08, and
run the validation score each time. Too small counts wobbles as corners, and too large
removes real ones. Finding good numbers by hand like this is the job that training does
for the PyTorch model.
