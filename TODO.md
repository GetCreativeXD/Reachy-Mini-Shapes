# To do

What is left, with the most useful first. What is already done is in [PROGRESS.md](PROGRESS.md).

## Start here next time

Start with test 0, the newest part. Ben did test 1 on 2026-12-28, and the microphone worked.

**On a new computer, first install the packages.** This is needed once:

```bash
cd "/Users/bencoughlin/Desktop/Reachy Mini shapes"
source .venv/bin/activate
python -m pip install -r requirements.txt
```

- [ ] **00. Ask in your own words, with sound around you.** Install the packages first, see above. Ask
      things like "Who makes this?" and "What am I holding?". Try it with a running tap, with music,
      and let somebody else ask. Write down the "You said" lines that were wrong. Guide:
      [docs/understanding.md](docs/understanding.md).

- [ ] **0. Hold up the cup again.** The first test on 2026-12-28 missed the flamingo cup, because
      the picture was taken after the question, when the cup was already gone. Now the picture is
      taken when you start to speak, and "What is this?" describes the object too. On the old
      picture, it now says "a cup with what looks like flamingos on it". Also try the remote: it
      should be a rectangle. Then try things that you have not shown it before. Guide:
      [docs/descriptions.md](docs/descriptions.md).

```bash
python scripts/talk.py --webcam --listen
```

- [x] **1. Ask with your voice.** Guide: [docs/speech.md](docs/speech.md).

```bash
python scripts/talk.py --webcam --listen
```

The first start downloads the speech model (145 MB). Allow the microphone if the Mac asks. Hold up
a shape, press space in the camera window, wait for "Listening...", and ask. Try each of these:

  - "What shape do you see?"
  - "Describe the object"
  - "Find a triangle"
  - "Search for similar examples"

Compare "You said: ..." in the terminal with what you really said. That shows whether it misheard
you or misjudged the shape.

- [ ] **1a. Ask which one it is.** Hold up your book, a game or a box, and ask "What is this?" and then
      "Tell me more about it". It should name exactly that book. The first start downloads the
      reading networks (27 MB). Guide: [docs/reading.md](docs/reading.md).

- [ ] **1e. Show new books and coasters** that you have not shown before, and ask "Tell me more about it".
      All pictures so far were used while building, so only new things are a fair test.

- [ ] **1f. Show the four books again** that did not work on December 28, and a few new ones. If the robot
      says that it can't read the words well enough, hold the book closer and avoid light on the cover.

- [ ] **1c. Ask about a product with a brand on it.** It should say the type and the brand, and then
      name a product from the catalog. The first real answers of UPCitemdb still need a check.

- [ ] **1d. Show a logo.** Hold up something with a well-known logo and no name, and ask "Tell me more
      about it". Guide: [docs/logos.md](docs/logos.md).

- [ ] **1b. Ask for facts.** Hold up an object and ask "Tell me more about it". This needs the internet.
      Guide: [docs/lookup.md](docs/lookup.md).

- [ ] **2. Test the newest squares version with new objects.** Hold up about 10 objects you have
      not used before, mostly squares, close and with the flat side toward the camera. Write down
      what you held up and what the program said.

```bash
python scripts/run_app.py --webcam
```

Press space for an answer and `q` to stop. The score to beat is 9 of 13, with 5 of 8 squares, from
the version before.

- [ ] **3. Run the automatic tests on the Mac.** All 497 should pass: `python -m pytest`
- [ ] **4. Push to GitHub.** The speech work and the newest PROGRESS.md and TODO.md were only on
      the Mac on the evening of December 27: `git push`
- [ ] **5. Back up the models and your photos.** `models/shape_cnn.pt`, `models/outline_finder.pt`,
      `models/writer.pt`, `data/photos/` and `data/webcam/` are not on GitHub, on purpose. Copy them to a private
      place, such as an external drive.

## Make the model better

Ben paused this on December 27 to work on speech. Known weak spots, from our tests:

| Weak spot | What we saw | What could help |
| --- | --- | --- |
| Light switches | 2 of 14 right. It often names the button and not the plate | Photos of objects with a smaller shape inside |
| Kindle | Called a square, should be a rectangle | Photos of tablets, books and phones at different distances |
| Triangular objects | Most training photos are road signs | Photos of other triangular things |
| Uneven squares | Between 1.15 and 1.3 times as long as wide, it can say square, rectangle or "not sure" | Photos of 5 to 10 different hand-drawn squares |
| Small or off-center objects | 8 of 55 moved or shrunken test photos got a wrong name | Measuring again with the outline finder, which was added later and looks for held objects |
| Empty pages | 6 of 15 drawn empty pages were called a rectangle | More pictures of empty pages |
| Square objects | 16 of 20 right in the last two webcam tests, but those pictures helped to fix it. Glossy or nearly square objects still fail | A new test with other objects, then more webcam photos |
| Photos of objects that nobody holds | Went from 135 to 130 of 175 right in the second squares round | Adding such photos when the outline finder is trained again |
| Unknown shapes in a busy room | Wrong names went from 12 to 38 of 475 (now 35) when we added the outline finder | Training the outline judge on more unknown shapes |
| Shiny or strongly tilted boxes | A red cloth in a shiny bag still gets "not sure" | More webcam photos of such objects |
| A flat sign with lines on it | A no-parking sign got "Somebody drew a circle here" | Telling a pen line from a printed line in `describe/locate.py` |
| Trapezoids | 10 of 30 got a wrong, confident name | Training on them, after choosing a new shape for the "never seen" test |

- [ ] Take new photos of squares, triangular objects and rectangles. The steps are in
      [docs/webcam_photos.md](docs/webcam_photos.md).
- [ ] Keep some new photos only for testing. We have just 11 of these, and none shows a square.
- [ ] Retrain the shape model, compare with the scores in [docs/cnn.md](docs/cnn.md), then run
      `python scripts/build_vector_store.py`. The last training took 64 minutes on Claude's
      computer.
- [ ] Retrain the outline finder with more unknown shapes and with objects that nobody holds. See
      [docs/outline_finder.md](docs/outline_finder.md).
- [ ] Try a short training run on the Mac's graphics chip. Training there is untested:
      `python scripts/train_cnn.py --epochs 2 --checkpoint /tmp/try.pt --reports /tmp/try`

## Make the descriptions better

- [ ] Write a true sentence for each of about 100 webcam pictures of held things, and train the writer
      a little further on them. It learned from everyday photos, and about 4 in 10 of its sentences
      about Ben's webcam pictures were wrong.
- [ ] Add your own things to `src/shape_ai/describe/object_names.txt`. No training is needed.
- [x] Read the words on a cover (text recognition). See [docs/reading.md](docs/reading.md).

## Choices for Ben to confirm

Claude picked these so the work could continue. Changing the second or third means training
again.

- [ ] The program says "I'm not sure" below 80% confidence.
- [ ] In the clean drawings, a rectangle is at least 1.4 times as long as it is wide. In the
      busy-room pictures it is 1.2 times.
- [ ] An empty page counts as a rectangle, a diamond road sign as a square, a slice of pizza as
      a triangle, and a stop sign as unknown.
- [ ] The long description uses CLIP, a ready-made model from OpenAI, as its eyes. The shape still
      comes only from our own model.
- [ ] You press space before you speak. The program does not listen all the time.
- [ ] One second of quiet ends your question.
- [ ] "Find a triangle" answers yes or no about the current picture. It does not search the room.

## Step 08: speech (done, except a language model)

Goal: ask "What shape do you see?" and hear the answer. Plan:
[STEP_08_SPEECH.md](Context%20files/STEP_08_SPEECH.md).

- [x] Typed questions first: "What shape do you see?", "Describe the object", "Find a triangle",
      "Search for similar examples"
- [x] Speak the fixed answers aloud (works on the Mac)
- [x] Understand spoken questions with Whisper (works on the Mac)
- [x] Deep descriptions with our own sentence writer (built; Ben still has to try them on the Mac)
- [ ] Fix what the first test with a real voice shows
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

- [ ] Compare our similar picture search with CLIP, which the descriptions already use. Ours uses
      the model's own view, so it cannot notice the model's mistakes.
- [ ] Recognize more than one shape in a picture.
- [ ] Update [docs/app.md](docs/app.md). Its "Checked" part still says that only one
      webcam picture was tried and that the live window was tested only with a fake camera.
