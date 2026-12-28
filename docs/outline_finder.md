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

The judge sees every outline twice: as it was found, and with loose bits cut off, such as a
lamp or a piece of a hand that hangs on the edge.

Both are our own networks, trained from zero. They are the last look. They are used when the
shape network named nothing, and they can correct a square to a rectangle or the other way
round if they are at least 90% sure, and surer than the shape network.

**Two looks.** The finder first looks at the whole view, then zooms in on what it found and
looks again. A Rubik's cube far from the camera is only 30 pixels wide in the first look, so
its outline was rough.

**A drawing on a page wins over the page.** If there is a pen drawing and the object is
light, pale and smooth like paper, the outline is not used. Without this rule the app
answered "rectangle" for pages with an unclear drawing. One exception: a surely square outline
(97%) counts, because pages are hardly ever square, and white boxes with a logo often are.

## Where the practice pictures come from

`src/shape_ai/data/held.py` works like scissors and glue. It takes a photo of a room or a
person, puts an arm and a hand on it, and then a shape cut out of another photo (a poster, a
book, or anything else), with fingertips over its edge. Because we cut the shape ourselves,
we know the exact mask.

**Real hands matter.** In the first version we drew simple fingers. Then Ben held up 12 square
objects, and only 2 were right: the finder took the palm behind the object for a part of it.
Now 207 hands are cut out of real photos (`src/shape_ai/data/hands.py`). Many pictures also
have a lamp or a bright window behind the edge, because those stuck to the outline too.

**A gap between square and rectangle helps.** The practice rectangles are at least 1.3 times as
long as wide. They started at 1.18 before, and then a tilted square looked like a short
rectangle, so the judge was unsure about both.

The 1,018 photos are listed in `src/shape_ai/data/background_photos.csv` with photographer,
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
an unknown shape. The rest got "I'm not sure". "First version" had the
drawn hands.

| Test pictures | Right: without | First version | Real hands | Now | Wrong: without | First version | Real hands | Now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ben's 23 objects, 2:16 PM | 9 | 12 | 18 | **21** | 3 | 3 | 2 | 2 |
| Ben's 13 objects, 5:10 PM | not measured | not measured | 9 | **10** | not measured | not measured | 1 | 0 |
| Squares in those two tests (20) | not measured | not measured | 12 | **16** | not measured | not measured | 3 | 2 |
| Ben's 32 earlier webcam pictures | 23 | 28 | 27 | 28 | 1 | 1 | 2 | 2 |
| 318 made pictures of held objects | not measured | 231 | 256 | **266** | not measured | 11 | 6 | 7 |
| 175 photos of real objects | 116 | 125 | 135 | 130 | 24 | 26 | 24 | 26 |
| 475 drawn shapes in busy rooms | 431 | 424 | 423 | 423 | 12 | 31 | 35 | 38 |
| 510 outlined and unknown shapes | 501 | 496 | 492 | 491 | 9 | 14 | 18 | 19 |
| 280 FlatShapeNet drawings | 269 | 267 | 267 | 267 | 6 | 8 | 8 | 8 |
| 240 clean shapes | 240 | 240 | 240 | 240 | 0 | 0 | 0 | 0 |

**The price:** unknown shapes, such as a trapezoid or a cross, get a wrong name more often.
Photos of objects that nobody holds got a little worse in the last step.

**Read Ben's rows with care.** Those pictures showed us what to fix, and we looked at them again
while fixing it. New objects are the real test. The limits of 80%, 90% and 97% were compared on
validation pictures.

**A fresh test.** Afterwards Ben held up 13 objects, 2026-12-27 at 5:10 PM. Nobody had used
these pictures to change anything at that time, so it was a fair score for that version:

| | Right | Wrong | Not sure |
| --- | --- | --- | --- |
| Circles | 2 of 2 | 0 | 0 |
| Rectangles | 2 of 3 | 0 | 1 |
| Squares | 5 of 8 | 1 (called rectangle) | 2 |
| **All** | **9 of 13** | **1** | **3** |

The finder was trained for 18 rounds, and then 10 more after we added the lamps and windows
(`--start-from`), and then 16 more with new pictures in every round, so that it could not learn
them by heart. The judge was trained last. One run of `train_outline_finder.py` from zero
follows the same recipe, but we have not repeated it, so it can give slightly different numbers.

## Long things, such as a remote

On 2026-12-28 Ben held up a remote control. The name was right, but the shape was "not sure". The
finder saw the outline well. The judge had only seen rectangles up to 2.1 times as long as wide,
with small round corners. The remote is about 2.8 times as long, and its ends are round.

So `held.py` now also makes `LONG_THING`: 1.7 to 4 times as long as wide, with round ends, and
tilted in any direction. The judge learned from about 1,200 of them. The finder did not change.

| Test pictures | Right: before | Right: now | Wrong: before | Wrong: now |
| --- | --- | --- | --- | --- |
| Two pictures of the remote | 0 | **2** | 0 | 0 |
| Ben's 43 held objects of December 27 | 37 | 35 | 3 | 2 |
| 318 made pictures of held objects | 266 | 266 | 7 | 8 |
| 173 photos of real objects | 129 | 130 | 26 | 26 |
| 475 drawn shapes in busy rooms | 423 | 424 | 38 | 35 |
| 510 outlined and unknown shapes | 491 | 493 | 19 | 17 |

The first try had upright long things only. The remote then reached 70%, below the 80% it needs,
because Ben held it at an angle. The same two pictures showed us this, so another remote or phone
is the real test. Two of Ben's older objects now get "not sure": one square and one rectangle.

Still weak: glossy objects that mirror the room, objects that are nearly but not quite square,
small objects, and shiny bags.
