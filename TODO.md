# To do

What is left, with the most useful first. What is already done is in [PROGRESS.md](PROGRESS.md).

## Start here next time

- [ ] **Try the spoken answers on the Mac**, with the sound on. Ask "What shape do you see?",
      "Describe the object", "Find a triangle" and "Search for similar examples". Guide:
      [docs/speech.md](docs/speech.md).

```bash
cd "/Users/bencoughlin/Desktop/Reachy Mini shapes"
source .venv/bin/activate
python scripts/talk.py data/shapes/test/triangle/triangle_0340.png
python scripts/talk.py --webcam
```

- [ ] **Test the newest version with new objects.** Ben paused the accuracy work on 2026-12-27 to
      start speech, so the second squares round (commit `46e3b1e`) has no fair webcam test yet.
      Hold up about 10 new objects, mostly squares, close and with the flat side toward the
      camera. Write down what you held up and what the program said. The score to compare with
      is 9 of 13, from the version before.
- [ ] **Run the automatic tests on the Mac.** All 285 should pass.

```bash
cd "/Users/bencoughlin/Desktop/Reachy Mini shapes"
source .venv/bin/activate
python -m pytest
python scripts/run_app.py --webcam
```

In the webcam window, press space for an answer and `q` to stop.

- [ ] **Back up the model and your photos.** `models/shape_cnn.pt`, `models/outline_finder.pt`, `data/photos/` and
      `data/webcam/` are not on GitHub, on purpose. Copy them to a private place, such as an
      external drive.

## Make the model better

Known weak spots, from our tests:

| Weak spot | What we saw | What could help |
| --- | --- | --- |
| Light switches | 2 of 14 right. It often names the button and not the plate | Photos of objects with a smaller shape inside |
| Kindle | Called a square, should be a rectangle | Photos of tablets, books and phones at different distances |
| Triangular objects | Most training photos are road signs | Photos of other triangular things |
| Uneven squares | Between 1.15 and 1.3 times as long as wide, it can say square, rectangle or "not sure" | Photos of 5 to 10 different hand-drawn squares |
| Small or off-center objects | 8 of 55 moved or shrunken test photos got a wrong name | A search that finds objects, not only pen lines |
| Empty pages | 6 of 15 drawn empty pages were called a rectangle | More pictures of empty pages |
| Square objects | 16 of 20 right in the last two webcam tests, but those pictures helped to fix it. Glossy or nearly square objects still fail | A new test with other objects, then more webcam photos |
| Photos of objects that nobody holds | Went from 135 to 130 of 175 right in the second squares round | Adding such photos when the outline finder is trained again |
| Unknown shapes in a busy room | Wrong names went from 12 to 38 of 475 when we added the outline finder | Training the outline judge on more unknown shapes |
| Shiny or strongly tilted boxes | A red cloth in a shiny bag still gets "not sure" | More webcam photos of such objects |
| Trapezoids | 10 of 30 got a wrong, confident name | Training on them, after choosing a new shape for the "never seen" test |

- [ ] Take new photos of squares, triangular objects and rectangles. The steps are in
      [docs/webcam_photos.md](docs/webcam_photos.md).
- [ ] Keep some new photos only for testing. We have just 11 of these, and none shows a square.
- [ ] Retrain, compare with the scores in [docs/cnn.md](docs/cnn.md), then run
      `python scripts/build_vector_store.py`. The last training took 64 minutes on Claude's
      computer.
- [ ] Try a short training run on the Mac's graphics chip. Training there is untested:
      `python scripts/train_cnn.py --epochs 2 --checkpoint /tmp/try.pt --reports /tmp/try`

## Choices for Ben to confirm

Claude picked these so the work could continue. Changing the second or third means training
again.

- [ ] The program says "I'm not sure" below 80% confidence.
- [ ] In the clean drawings, a rectangle is at least 1.4 times as long as it is wide. In the
      busy-room pictures it is 1.2 times.
- [ ] An empty page counts as a rectangle, a diamond road sign as a square, a slice of pizza as
      a triangle, and a stop sign as unknown.

## Step 08: speech (first part built)

Goal: ask "What shape do you see?" and hear the answer. Plan:
[STEP_08_SPEECH.md](Context%20files/STEP_08_SPEECH.md).

- [x] Typed questions first: "What shape do you see?", "Describe the object", "Find a triangle",
      "Search for similar examples"
- [x] Speak the fixed answers aloud (Ben still has to hear it on the Mac)
- [ ] Understand spoken questions with Whisper or faster-whisper
- [ ] Only later, a language model for freer conversation. It may only call a few safe functions
      and never control the motors directly.

## Step 09: Reachy Mini (not started)

Goal: the same program, with the robot's camera. Plan:
[STEP_09_REACHY_MINI_INTEGRATION.md](Context%20files/STEP_09_REACHY_MINI_INTEGRATION.md).

- [ ] Get the robot running, install its Python SDK and check the connection
- [ ] Show one picture from its camera
- [ ] Fill in the placeholder in `src/shape_ai/sources/robot.py`
- [ ] Run the program on robot pictures, slowly at first, and measure how often it is right
- [ ] Play the spoken answers through the robot
- [ ] Add small head or antenna movements once the vision is reliable

## Later ideas

- [ ] Compare our similar picture search with a ready-made model such as CLIP or ViT. Ours uses
      the model's own view, so it cannot notice the model's mistakes.
- [ ] Recognize more than one shape in a picture.
- [ ] Update [docs/app.md](docs/app.md). It still says only one webcam picture was tried.
