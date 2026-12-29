# Reachy Mini Shape AI

Recognize circles, triangles, squares and rectangles with a PyTorch model we train
ourselves. Everything runs on a normal computer first; the Reachy Mini camera is
added at the end.

## Set up

You need Python 3.12 or newer. Run these from this folder. If its path
has spaces, put quotes around it: `cd "/path/to/Reachy Mini shapes"`.

**Mac or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

The last line should say `Everything works.` "CUDA available: False" is fine: it
means PyTorch will use the processor instead of an NVIDIA graphics card.

Activate the environment again each time you open a new terminal.

## Run the tests

```bash
python -m pytest
```

## What works so far

| Part | Command | Explained in |
| --- | --- | --- |
| **Run the app** | `python scripts/run_app.py photo.png` | [docs/app.md](docs/app.md) |
| **Ask questions, hear the answers** | `python scripts/talk.py photo.png`, or `--webcam --listen` to use your voice | [docs/speech.md](docs/speech.md) |
| Teach it new ways to ask | `python scripts/train_understander.py` | [docs/understanding.md](docs/understanding.md) |
| Hear a deep description of an object | Ask `talk.py` to "Describe the object" | [docs/descriptions.md](docs/descriptions.md) |
| Hear facts about an object from Wikipedia | Ask `talk.py` "Tell me more about it" | [docs/lookup.md](docs/lookup.md) |
| Hear exactly which book, game or product it is | Hold up something with writing and ask `talk.py` "Tell me more about it" | [docs/reading.md](docs/reading.md) |
| Hear which brand a logo belongs to | Hold up something with a logo and ask `talk.py` "Tell me more about it" | [docs/logos.md](docs/logos.md) |
| Train the network that writes sentences | `python scripts/train_writer.py` | [docs/descriptions.md](docs/descriptions.md) |
| Create the 1,600 shape images | `python scripts/generate_dataset.py` | [docs/dataset.md](docs/dataset.md) |
| Create the outlined and unknown shapes | `python scripts/generate_extra_images.py` | [docs/cnn.md](docs/cnn.md) |
| Create shapes in a busy room | `python scripts/generate_scenes.py` | [docs/webcam_photos.md](docs/webcam_photos.md) |
| Take webcam photos for training | `python scripts/take_photos.py --split train --place desk` | [docs/webcam_photos.md](docs/webcam_photos.md) |
| Add photos from a phone | `python scripts/import_photos.py --help` | [docs/webcam_photos.md](docs/webcam_photos.md) |
| Get photos of real objects | `python scripts/download_open_images.py` | [docs/object_photos.md](docs/object_photos.md) |
| Import FlatShapeNet pictures | `python scripts/import_flatshapenet.py --help` | [docs/flatshapenet.md](docs/flatshapenet.md) |
| Load an image from a file or webcam | `python scripts/load_image.py --help` | [docs/image_sources.md](docs/image_sources.md) |
| Score the OpenCV baseline | `python scripts/run_opencv_baseline.py` | [docs/opencv_baseline.md](docs/opencv_baseline.md) |
| Train the PyTorch model | `python scripts/train_cnn.py` | [docs/cnn.md](docs/cnn.md) |
| Train the network that finds a held object | `python scripts/train_outline_finder.py` | [docs/outline_finder.md](docs/outline_finder.md) |
| Create test pictures of held objects | `python scripts/generate_held.py` | [docs/outline_finder.md](docs/outline_finder.md) |
| Score the PyTorch model | `python scripts/evaluate_cnn.py` | [docs/cnn.md](docs/cnn.md) |
| Name the shape in one image | `python scripts/predict_cnn.py photo.png` | [docs/cnn.md](docs/cnn.md) |
| Store the examples for similarity search | `python scripts/build_vector_store.py` | [docs/vector_search.md](docs/vector_search.md) |
| Name a shape and show similar examples | `python scripts/find_similar.py photo.png` | [docs/vector_search.md](docs/vector_search.md) |
| Score the similarity search | `python scripts/evaluate_search.py` | [docs/vector_search.md](docs/vector_search.md) |

Create the first three sets of images, and have `data/flatshapenet`, before you train.
Scoring and predicting also need a trained model in
`models/shape_cnn.pt`. Build the vector store again after training a new model.

## Where to find things

| Folder | What is inside |
| --- | --- |
| `src/shape_ai/app/` | The app that joins all the parts |
| `src/shape_ai/speech/` | Understands a question and says the answer |
| `src/shape_ai/describe/` | Describes the object, with our own sentence writer |
| `src/shape_ai/reading/` | Reads the words on the object |
| `src/shape_ai/lookup/` | Finds facts about the object online, from its name or its words |
| `src/shape_ai/sources/` | Where images come from: file, webcam, later the robot |
| `src/shape_ai/data/` | Code that creates and loads the shape images |
| `src/shape_ai/baseline/` | OpenCV rules, for comparison with the model |
| `src/shape_ai/model/` | The PyTorch model, training and evaluation |
| `src/shape_ai/search/` | Finding similar stored images (vector search) |
| `scripts/` | Commands you run |
| `tests/` | Automatic checks |
| `docs/` | Explanations of what we built |
| `Context files/` | The project plan and the instructions for each step |
| `reports/` | Measured results |
| `data/` | Generated images and your photos (not in git) |
| `models/` | Trained model checkpoints and the vector store (not in git) |

A folder for the robot is added when we reach that step.
