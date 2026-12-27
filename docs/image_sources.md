# Image sources and the fixed seed

## The idea

The model should not care where a picture came from. So every source makes the
same promise: `read()` returns an RGB image as a NumPy array of shape
`(height, width, 3)`, with whole numbers from 0 to 255. Code that uses a source
relies only on that promise. This is called an interface.

```text
file   --\
webcam ----> read() -> RGB image -> preprocessing -> model
robot  --/   (later)
```

When the robot arrives, only `robot.py` has to change.

## The files

| File | What it does |
| --- | --- |
| `src/shape_ai/sources/base.py` | The promise: `read()`, `close()`, `name` and the errors |
| `src/shape_ai/sources/file.py` | Reads one image, or every image in a folder |
| `src/shape_ai/sources/webcam.py` | Reads live frames with OpenCV |
| `src/shape_ai/sources/preview.py` | Shows a camera live and waits for the space key |
| `src/shape_ai/sources/robot.py` | Placeholder that says the robot is not available yet |
| `src/shape_ai/seed.py` | `set_seed(42)` makes random steps repeatable |
| `scripts/load_image.py` | Loads one image and describes it |
| `tests/test_sources.py`, `tests/test_seed.py` | Checks for all of the above |

## Try it

From the project folder, with the environment active:

```bash
python scripts/load_image.py data/shapes/test/triangle
python scripts/load_image.py --webcam --save reports/seen.png
open reports/seen.png
python -m pytest tests/test_sources.py tests/test_seed.py
```

If the first command finds no images, run `python scripts/generate_dataset.py`.
The first time you use the webcam, macOS asks whether your terminal may use the
camera. Allow it, then run the command again.

## In your own code

```python
from shape_ai.sources import FileSource

with FileSource("photo.png") as source:
    image = source.read()
```

The webcam delivers only the middle square of its picture, so a held-up shape fills more
of it. `WebcamSource` does this, so training photos and the app always match.

Swap `FileSource("photo.png")` for `WebcamSource()` and the rest stays the same.

## Three surprises the sources handle

- **Color order.** OpenCV stores blue, green, red. Most other tools use red,
  green, blue. Mixing them up turns red shapes blue without any error message.
- **Transparent images.** A black shape on a transparent background can load as
  solid black. We place it on white first.
- **Sideways phone photos.** Phones save a note saying "turn me". We apply it.

## Not checked yet

The webcam code is tested with a fake camera, not a real one. The robot's color
order comes from its documentation and must be checked on the robot.
