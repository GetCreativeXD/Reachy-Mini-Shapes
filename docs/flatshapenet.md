# Wobbly drawings from FlatShapeNet

[FlatShapeNet](https://github.com/reevald/FlatShapeNet) gives us 1,605 more pictures of
shapes drawn with a colored, wobbly line. About half of the lines are dashed.

**They are not drawn by hand.** They come from a program that imitates a shaky pen with
*Perlin noise*: random numbers that change smoothly, so the line drifts instead of jumping.

**License.** The program is under the MIT License, Copyright (c) 2022 Moch. Galang Rivaldo.
It may be used and shared if that notice stays with it. The repository has no pictures, so
we ran its program to make them. A ready-made set is on Kaggle, which we did not use.

## Import

The pictures should already be in `data/flatshapenet/`, which git ignores. To make your own,
follow "Generate your own" in the FlatShapeNet README (it needs Java), then:

```bash
python scripts/import_flatshapenet.py path/to/dataset
python scripts/evaluate_cnn.py --flatshapenet
python -m pytest tests/test_flatshapenet.py
```

The program uses no seed, so a new run gives other pictures and slightly other scores.

## Their labels are not our labels

| Their label | What we do | Why |
| --- | --- | --- |
| square | Keep | They are exactly square before the wobble |
| triangle | Keep | |
| circle | Keep if almost round (ratio up to 1.15) | Most are really ovals, and an oval is unknown for us |
| rectangle | Keep from side ratio 1.5 | Theirs start near 1.2, which our 1.4 rule leaves out |
| kite, parallelogram | Use as unknown | |
| rhombus | Use as unknown if clearly long | A nearly regular one is a turned square |
| trapezoid | Unknown, in the test only | Trapezoids stay out of training as a check |

**Idea to learn: check labels before you mix datasets.** Two sets can use the same word for
different things. Adding their ovals as "circle" would have taught the model the opposite of
what our own ellipses teach.

| Split | Each of our 4 shapes | Each unknown kind |
| --- | --- | --- |
| Train | 220 | 80 |
| Validation | 40 | 15 |
| Test | 40 | 30 |

## Did it help?

To find out, we trained the same network twice, with and without these pictures, and changed
nothing else. (This was an earlier version than the one now in use.)

| Test images, sure answers only | Without | With |
| --- | --- | --- |
| FlatShapeNet's four shapes (160) | 33% | 97% |
| Ben's photos of our shapes (10) | 3 of 10 | 3 of 10 |

So the model learned to read this style, dashed lines included. On its own it did not help
with real photos. What helped there is in [cnn.md](cnn.md#what-the-photos-changed).

**Idea to learn: ablation.** Leave one thing out, keep the rest the same, and compare. It is
the only way to know which change caused an improvement.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/data/flatshapenet.py` | Our rules, and the copying |
| `scripts/import_flatshapenet.py` | The command |
| `tests/test_flatshapenet.py` | Automatic checks |
