# Teaching the model your webcam

The model learned from clean drawings and then met a real room. This page is about closing
that gap, in two steps: drawn pictures of shapes in a busy room, and photos you take.

## Take the photos

You need about 175 photos, which takes around 20 minutes. From the project folder, with the
environment active:

```bash
python scripts/take_photos.py --split train --place desk
```

Click the window once, then use the keys:

| Key | What it does |
| --- | --- |
| `1` `2` `3` `4` | Choose circle, triangle, square, rectangle |
| `5` | Choose unknown: another object or shape, or nothing at all |
| space | Take a photo |
| `u` | Delete the photo you just took |
| `q` | Stop. You can start again later; nothing is overwritten |

Do this at four different spots, for example:

| Command ending | Photos of each of the 5 labels | Total |
| --- | --- | --- |
| `--split train --place desk` | 10 | 50 |
| `--split train --place kitchen` | 10 | 50 |
| `--split validation --place sofa` | 5 | 25 |
| `--split test --place hallway` | 10 | 50 |

Use your own place names, but a different background each time. To see what you have:

```bash
python scripts/take_photos.py --count
```

### What to hold up

- **Make each shape twice:** once drawn with a thick marker on paper, once cut out of
  colored paper. Take half of the photos with each.
- **Make new ones for the test spot**, in other sizes or colors. Then the test shows whether
  the model knows circles, not whether it remembers *your* circle.
- **Square:** measure it, all sides equal. **Rectangle:** the long side at least one and a
  half times the short side. **Triangle:** no very sharp corners.
- **Unknown:** mix a few photos with nothing, an empty hand, a mug or phone, and drawn
  shapes such as a star or a heart. Avoid things that really are a circle or rectangle.

### How to hold it

- Keep the whole shape inside the thin box, about half as wide as the picture.
- Change something before every photo: distance, angle, position, hand, light. Ten nearly
  equal photos teach about as much as one.
- Fingers may touch the edge, but should not hide a corner.

### Privacy

The photos can show you and your home. They stay in `data/photos/`, which git ignores, so
they do not go to GitHub. Test reports with pictures of mistakes go to `reports/photos/`,
which git ignores too.

## Train with them

```bash
python scripts/generate_scenes.py                         # only if data/scenes is missing
python scripts/train_cnn.py                               # finds data/photos by itself
python scripts/evaluate_cnn.py --photos --split validation
python scripts/evaluate_cnn.py --photos                   # the final score on photos
python scripts/build_vector_store.py                      # always after training
```

Training needs photos of all five labels for both `train` and `validation`.

## Ideas to learn here

**Domain gap.** A model is good at pictures like the ones it learned from. Drawings and
webcam photos are two different "domains", and the drop in score between them is the gap.

**Synthetic data.** `scenes.py` draws a room, a shape, a hand, uneven light and camera blur.
It gives thousands of pictures with labels that are always right. But it only contains what
we thought of. Real photos contain the rest, so we need both.

**Data leakage.** Ten photos from one spot are almost copies. If some were used for training
and others for testing, the model could score well by remembering the spot. So a place
belongs to one split, and `take_photos.py` refuses to mix them.

**Oversampling.** A hundred photos among thousands of drawings would hardly count. Each photo
is shown five times per epoch, each time turned, zoomed and shifted a little
(`move_image` in `model/dataset.py`).

**The same input everywhere.** The webcam gives a wide picture. `WebcamSource` cuts out the
middle square, so a shape gets almost twice as many pixels. Because it happens in the
source, your training photos and the app's pictures are cut in exactly the same way.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/data/scenes.py` | Draws shapes held up in a busy room |
| `src/shape_ai/data/photos.py` | Names, saves and counts your photos |
| `scripts/generate_scenes.py` | Creates the 3,720 pictures in `data/scenes` |
| `scripts/take_photos.py` | The camera window |
| `tests/test_scenes.py`, `tests/test_photos.py` | Automatic checks |

![Drawn practice pictures](scenes_preview.png)

One row each: circle, triangle, square, rectangle, star, ellipse, and rooms without a shape.
The last three rows are all "unknown".
