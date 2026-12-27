# The outline finder

You hold up a game case and the app says "I'm not sure". The outline finder is
a pair of small networks of our own that fixes many of those cases.

## The problem

The shape network learned from simple pictures. A game case held up to a webcam has a print
full of lines, fingers over its edge, and a person and a room behind it. The network found
no shape it was sure of in all that.

## First attempt: more training

We made practice pictures of printed objects in front of real rooms, and trained the shape
network further on them. That did not help: 2 of 7 webcam objects were right before, and
2 of 7 after. Some other scores got slightly worse, so that model was thrown away.

A label like "rectangle" is only one word for a whole picture. It does not tell the network
*which* part of the picture is the rectangle.

## What works: split the question in two

```text
picture -> outline finder -> outline -> judge -> "rectangle"
           "which pixels                "what shape
            are the object?"             is this outline?"
```

The **finder** answers for each of the 16,384 pixels of a small copy: object, or not object.
So it learns much more from every picture than from one word. The result is called a **mask**.

The **judge** is a small CNN that names the outline, or says "unknown". We first gave the
outline to the shape network. That was unsure about many good outlines, because it learned
from clean shapes, and these have dents and rough edges. The judge learned from the outlines
that the finder really draws. Teaching a network with the mistakes of the step before it is
a useful trick.

Both are our own networks, trained from zero. They are the last look, used only when the
shape network named nothing. An answer that was already there never changes.

**A drawing on a page wins over the page.** If there is a pen drawing and the object is
light, pale and smooth like paper, the outline is not used. Without this rule the app
answered "rectangle" for pages with an unclear drawing.

## Where the practice pictures come from

`src/shape_ai/data/held.py` works like scissors and glue. It cuts a shape out of one photo
(a poster, a book, or anything else), sticks it on a photo of a room, and draws fingers over
the edge. Because we cut the shape ourselves, we know the exact mask.

The 617 photos are listed in `src/shape_ai/data/background_photos.csv` with photographer,
license and page. They come from Open Images, like the photos in [object_photos.md](object_photos.md).
The photos themselves stay out of git. No photo is used for both training and testing.

## The finder

It is a **U-Net**. On the way down the picture shrinks, so the network sees "a person holds
something here". On the way up it grows again, and gets help from the way down to put the
edge in exactly the right place. Read `src/shape_ai/model/outline_finder.py`.

## Commands

```bash
python scripts/download_open_images.py      # photos of rooms and covers, once
python scripts/train_outline_finder.py      # about an hour; not needed if you have the file
python scripts/generate_held.py             # 318 test pictures in data/held
python scripts/evaluate_cnn.py --held       # score them
```

Both trained networks are in `models/outline_finder.pt`. `ShapePredictor` uses it when it lies next
to `shape_cnn.pt`. Without it, everything works as before.

## Results

All pictures here were kept out of training. "Wrong" is a wrong name, including a name for
an unknown shape. The rest got "I'm not sure".

| Test pictures | Right before | Right now | Wrong before | Wrong now |
| --- | --- | --- | --- | --- |
| 7 objects held up to the webcam | 2 | 6 | 0 | 0 |
| 25 webcam pictures, mostly drawings | 21 | 22 | 1 | 1 |
| 318 made pictures of held objects | 112 | 229 | 12 | 13 |
| 175 photos of real objects | 116 | 125 | 24 | 26 |
| 11 phone photos | 10 | 10 | 1 | 1 |
| 475 drawn shapes in busy rooms | 431 | 424 | 12 | 31 |
| 510 outlined and unknown shapes | 501 | 496 | 9 | 14 |
| 280 FlatShapeNet drawings | 269 | 267 | 6 | 8 |
| 240 clean shapes | 240 | 240 | 0 | 0 |

**The price:** unknown shapes, such as a trapezoid or a cross, get a wrong name more often.
The certainty limit of 85% was chosen on validation pictures, not on these. The seven webcam
objects showed us the problem, and we looked at them again while building, so they are a
weaker proof than new objects would be. The 25 pictures also helped to choose the paper rule.

The networks were trained step by step while we tried ideas. `train_outline_finder.py` holds
the same recipe in one script, but the full run has not been repeated, so a new training can
give slightly different numbers.

Still weak: square and rectangular objects that are strongly tilted or almost square, and
shiny bags.
