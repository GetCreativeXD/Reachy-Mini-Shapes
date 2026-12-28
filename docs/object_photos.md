# Photos of real objects

The robot should name real objects by their shape: a clock is a circle, a traffic sign can be
a triangle. Drawn pictures did not teach that well, so we added photos.

## Get the photos

```
python scripts/download_open_images.py
```

This saves about 780 pictures in `data/objects/`, which git ignores. It takes a few minutes.

## Where they come from

- **Open Images** (773 photos): Google's public collection of photos from Flickr. People
  marked where each object is in the photo, so we can cut it out. We use photos from people
  who shared them under a Creative Commons license that allows this.
- **Openverse** (11 photos): from Ben's list of 60 objects, downloaded with
  `scripts/download_object_photos.py`. Openverse only allows about 100 requests a day. The
  11 photos are used if you ran that script, and training works without them.

The list `src/shape_ai/data/object_photos.csv` names every photo with its photographer,
license and web page. BY licenses ask you to name the photographer, so keep that list with
the photos.

## How they were chosen

Claude looked at more than 2,000 candidates and kept 784 of them. A search word is not a label:
a photo found with "coin" may show a stack of coins, and "frisbee" mostly found people playing. Left
out were photos seen from the side, cut off, or with a shape that is hard to call.

| | Circle | Triangle | Square | Rectangle | Unknown |
| --- | --- | --- | --- | --- | --- |
| Training | 121 | 82 | 160 | 76 | 76 |
| Validation | 23 | 15 | 31 | 13 | 12 |
| Test | 38 | 27 | 50 | 29 | 31 |

Some labels are choices. A yellow warning sign stands on its corner and counts as a square.
A stop sign has eight sides and counts as unknown. A slice of pizza counts as a triangle.

**Weak spot of this set:** most triangles are traffic signs, because few other things are
triangular. So the model sees few other triangular objects.

## A fair test

Some kinds of objects are only in the test: flying discs, light switches, calculators,
envelopes, teapots, and triangular sandwiches and pizza slices. If the model names those
correctly, it learned the shape and not only the objects.

## Rooms and covers

The same script also saves 1,018 photos of rooms, people, hands, posters and books in
`data/backgrounds`. They have no label. They are the material for the practice pictures of
the [outline finder](outline_finder.md).
