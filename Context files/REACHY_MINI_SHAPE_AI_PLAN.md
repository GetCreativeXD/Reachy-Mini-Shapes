# Reachy Mini Shape AI Project

## Project purpose

Build a shape-recognition assistant in Python using a custom PyTorch model, image embeddings, vector search, speech, and eventually Reachy Mini's camera and robot controls.

The project will be developed on a computer first. The robot is not required until the final integration stage. We will begin with online or generated images and later replace the image-input module with Reachy Mini camera frames.

## Final behavior

The system should eventually:

1. Receive an image from a file, webcam, or Reachy Mini camera.
2. Detect one or more shapes.
3. Classify shapes such as circles, triangles, squares, rectangles, pentagons, and hexagons.
4. Report confidence and optionally color and location.
5. Create an embedding for the image or detected object.
6. Search a local vector database for similar examples.
7. Answer questions such as “What shape do you see?”
8. Speak the answer aloud.
9. Eventually move Reachy Mini's head or antennas in response.

## Important architecture decision

The PyTorch model is the primary classifier. The vector database is supporting memory and similarity search; it should not blindly replace the classifier.

```text
Image source -> preprocessing -> PyTorch classifier -> prediction/confidence
                                      |
                                      v
                              image embedding
                                      |
                                      v
                              vector database
                                      |
                                      v
                           evidence and explanation
                                      |
                                      v
                              speech response
```

## Development order

1. Project setup and reproducibility
2. Obtain and inspect shape images
3. Build the dataset pipeline
4. Build a traditional OpenCV baseline
5. Train a custom PyTorch model
6. Evaluate and improve the model
7. Create embeddings and add vector search
8. Build a unified prediction application
9. Add speech input and output
10. Integrate Reachy Mini

## Recommended initial classes

Start with four classes so the first model remains understandable:

- circle
- triangle
- square
- rectangle

Add pentagon, hexagon, star, and other classes only after the first version works.

## Recommended tools

- Python
- PyTorch and torchvision
- OpenCV
- NumPy and Pillow
- scikit-learn for metrics and dataset utilities
- FAISS or Chroma for vector search
- Hugging Face later for pretrained comparison models and speech models
- Whisper or faster-whisper for speech-to-text
- Piper or another local TTS engine for speech output
- LangChain only after the core Python pipeline works

## Definition of success

The computer-only version is complete when it can classify unseen test images reliably, show a confidence score, retrieve similar examples from a local vector database, and answer a typed question. Robot integration is a separate final stage, not a prerequisite for learning or testing the AI system.

## Files in this plan

- `STEP_00_PROJECT_SETUP.md`
- `STEP_01_IMAGE_COLLECTION.md`
- `STEP_02_DATASET_PIPELINE.md`
- `STEP_03_OPENCV_BASELINE.md`
- `STEP_04_PYTORCH_MODEL.md`
- `STEP_05_MODEL_EVALUATION.md`
- `STEP_06_EMBEDDINGS_VECTOR_DATABASE.md`
- `STEP_07_APPLICATION_PIPELINE.md`
- `STEP_08_SPEECH.md`
- `STEP_09_REACHY_MINI_INTEGRATION.md`
- `CLAUDE_PROJECT_BRIEF.md`
