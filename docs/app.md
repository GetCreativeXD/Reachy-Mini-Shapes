# The shape recognition app

One program that joins everything built so far. You give it a picture, and it answers with
the shape, the confidence, similar examples and a sentence. This covers step 07 of the plan.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pytest tests/test_app.py                                       # checks
python scripts/run_app.py data/shapes/test/triangle/triangle_0340.png    # one picture
python scripts/run_app.py data/shapes/test/triangle --examples 0         # a whole folder
python scripts/run_app.py --webcam                                       # live camera window
python scripts/run_app.py data/shapes/test/triangle/triangle_0340.png --json
```

With `--webcam` a window shows what the camera sees. Hold a shape inside the box and press
space. The answer appears under the picture and in the terminal. Try as many shapes as you
like, and press `q` to stop. Every picture it judged is saved in `data/webcam/`, which git
ignores, so you can look up why an answer was wrong.

You need the trained model in `models/shape_cnn.pt`. If `models/outline_finder.pt` is there
too, the app also finds [objects you hold up](outline_finder.md). The similar examples also need the
vector store. If it is missing, run `python scripts/build_vector_store.py`.

The first picture gives:

```text
data/shapes/test/triangle/triangle_0340.png
  I see a triangle.
  Confidence: 100.0%
  Similar examples:
    0.986  triangle             data/shapes/train/triangle/triangle_0209.png
    ...
```

| Option | What it does |
| --- | --- |
| `--no-preview` | With `--webcam`: take one picture at once, without a window |
| `--json` | Prints one line of JSON per picture, for other programs |
| `--examples 3` | Number of similar examples. 0 switches them off |
| `--threshold 0.9` | Below this confidence the reply is "I'm not sure." The default is 0.8 |

## The result

Every picture gives one `ShapeResult`. As JSON, spread over several lines here:

```json
{
  "picture": "data/shapes/test/triangle/triangle_0340.png",
  "shape": "triangle",
  "best_guess": "triangle",
  "confidence": 1.0,
  "similar_examples": [
    {
      "path": "data/shapes/train/triangle/triangle_0209.png",
      "label": "triangle",
      "kind": "triangle",
      "similarity": 0.986
    }
  ],
  "message": "I see a triangle."
}
```

When the CNN is not sure, `shape` is `null` and the message is "I'm not sure." The
confidence then belongs to `best_guess`. So a heart can give `"best_guess": "unknown"` with
a confidence of 0.99: the CNN is quite certain that it is none of the four shapes.

## How it fits together

```text
ImageSource ---> ShapeClassifier ---> ResponseBuilder ---> ShapeResult ---> RobotOutput
file, webcam      the CNN decides      fixed sentence           ^            console, JSON
      |                                                         |
      +---------> ExampleFinder: similar pictures --------------+
```

The finder's line goes around the classifier and the sentence. The similar examples are
added at the end and cannot change the answer.

| Part | What it does now | Later |
| --- | --- | --- |
| `ImageSource` | File, folder, webcam | Robot camera (step 09) |
| `ShapeClassifier` | `ShapePredictor`, our CNN | |
| `ExampleFinder` | Embeds the picture and asks the `EmbeddingStore` | |
| `ResponseBuilder` | Fixed sentences | |
| `RobotOutput` | Prints text or JSON | Movement (step 09) |

To ask questions and hear the answers, see [speech.md](speech.md). It uses this same app.

## Ideas to learn here

**Interface.** A promise about what a part can do, without saying how. The app only calls
`classifier.predict(image)`. It cannot tell our CNN from anything else with that method.

**Protocol.** Python's way to write such a promise down. A class fits if it has the right
methods. `ShapePredictor` was written three steps ago and fits without a change.

**Dependency injection.** A long name for a simple habit: `ShapeApp` does not create its
parts, it receives them. Only `build.py` chooses the real ones.

**Testing parts alone.** Because the parts are handed in, a test can hand in a fake
classifier that always says "triangle, 94%". Then we know exactly what the app should answer,
and a wrong answer must be a bug in the app and not in the model.

**Configuration.** The settings are together in `AppConfig`. It refuses impossible values,
such as a threshold of 80 where 0.80 was meant.

**Different errors need different reactions.**

| Problem | Reaction | Why |
| --- | --- | --- |
| One damaged picture in a folder | Report it, continue | The next one may be fine |
| No vector store, or an old one | Warn, answer without examples | They are only an extra |
| No model, no such file, no webcam | Stop and say what to do | There is nothing to answer |

## Checked

- All 240 clean test images and the 510 outlined and unknown ones were sent through the
  app. It named all 240 clean shapes correctly. Of the other 510, it was right 501 times,
  counting "I'm not sure" as right for an unknown shape.
- A blank picture and pure noise both give "I'm not sure."
- On a real webcam only one picture was tried: a triangle, answered with "I'm not sure."
  The live window was tested with a fake camera. The CNN has learned from only 19 photos. How to add more is in
  [webcam_photos.md](webcam_photos.md).

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/app/interfaces.py` | The promises that the parts must keep |
| `src/shape_ai/app/result.py` | `ShapeResult`, the answer in one fixed form |
| `src/shape_ai/app/responses.py` | The fixed sentences |
| `src/shape_ai/app/finder.py` | Connects the vector store to the app |
| `src/shape_ai/app/outputs.py` | Prints a result as text or as JSON |
| `src/shape_ai/app/pipeline.py` | `ShapeApp`: passes a picture from part to part |
| `src/shape_ai/sources/preview.py` | The live camera window |
| `src/shape_ai/app/build.py` | The settings, and the choice of the real parts |
| `scripts/run_app.py` | The command |
| `tests/test_app.py` | Automatic checks |

A good reading order is `pipeline.py`, `interfaces.py`, `build.py`.

## Try it yourself

- Change a sentence in `responses.py` and run the app. Which test fails, and why is that
  useful?
- Write an output class that appends each message to a text file, and add it to the list in
  `run_app.py`. Notice that `pipeline.py` does not change.
- Hold a drawn shape in front of the webcam. What does the app say with `--threshold 0.5`?
