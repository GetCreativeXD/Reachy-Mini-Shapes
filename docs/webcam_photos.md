# Teaching the model your webcam

The model learned from clean drawings and then met a real room. This page is about closing
that gap, in two steps: drawn pictures of shapes in a busy room, and photos you take. The
results so far are in [cnn.md](cnn.md).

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

### What counts as what

| In the picture | Label |
| --- | --- |
| A drawing on a page | The drawing, not the page |
| An empty page | rectangle |
| A real object with one clear flat shape: Kindle, plate, coaster | Its shape |
| Another shape, a mug, a shoe, a cat, or just the room | unknown |

A box seen from a corner shows several sides at once. Leave such photos out, or turn the box
until you see only its front.

### What to hold up

- **Mix drawings and real objects**, about half each. Draw some with a pen and some with a
  thick marker.
- **Use different things.** Five drawings photographed once teach more than one drawing
  photographed five times.
- **Use new ones for the test spot.** Then the test shows whether the model knows circles,
  not whether it remembers *your* circle.
- **Square:** all sides about equal. **Rectangle:** clearly longer, at least 1.2 times.

### How to hold it

- Keep the whole shape inside the thin box, about half as wide as the picture.
- Change something before every photo: distance, angle, position, hand, light. Ten nearly
  equal photos teach about as much as one.
- Fingers may touch the edge, but should not hide a corner.

### Photos from a phone

Put them in one folder and name them after their label: `circle.jpeg`, `circle2.jpeg`. Then:

```bash
python scripts/import_photos.py ~/Downloads/shapes --split train --place phone
```

If the folder has photos of several drawings that should go to different splits, make a table
with the columns `file`, `label`, `drawing` and `split`, and use `--list photo_list.csv`. All
photos of one drawing must be in the same split, and the command checks that.

### Privacy

The photos can show you and your home. They stay in `data/photos/`, which git ignores, so
they do not go to GitHub. Test reports with pictures of mistakes go to `reports/photos/`,
which git ignores too.

## Train with them

```bash
python scripts/generate_scenes.py                         # only if data/scenes is missing
python scripts/train_cnn.py                               # finds data/photos by itself
python scripts/evaluate_cnn.py --photos --split validation   # if you have those
python scripts/evaluate_cnn.py --photos                   # the final score on photos
python scripts/build_vector_store.py                      # always after training
```

You may also train without photos, or without some labels. The more photos of each, the better.

## Ideas to learn here

**Domain gap.** A model is good at pictures like the ones it learned from. Drawings and
webcam photos are two different "domains", and the drop in score between them is the gap.

**Synthetic data.** `scenes.py` draws a room, a shape, a hand, uneven light and camera blur.
It gives thousands of pictures, and we know the label of each. But it only contains what
we thought of. Real photos contain the rest, so we need both.

**Data leakage.** Ten photos from one spot are almost copies. If some were used for training
and others for testing, the model could score well by remembering the spot. So a place
or a drawing belongs to one split, and both photo commands refuse to mix them.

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
| `scripts/import_photos.py` | Adds photos from a phone |
| `scripts/generate_scenes.py` | Creates the 4,530 pictures in `data/scenes` |
| `scripts/take_photos.py` | The camera window |
| `tests/test_scenes.py`, `tests/test_photos.py` | Automatic checks |

![Drawn practice pictures](scenes_preview.png)

One row each: circle, triangle, square, rectangle, empty page (a rectangle), star, and rooms
without a shape. The last two rows are "unknown".
