# To do

What is left, with the most useful first. What is already done is in [PROGRESS.md](PROGRESS.md).

## Start here next time

Start with test 1, the newest book version. Ben has not run it yet.

**First, install the packages.** This is needed once after December 28, because the filter for
background sounds needs a new one:

```bash
cd "/Users/bencoughlin/Desktop/Reachy Mini shapes"
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Then start the program.** Tests 1 to 4 all use it:

```bash
python scripts/talk.py --webcam --listen
```

Hold up the object, press space in the camera window, and ask. Quit an old version first, or you
will test that one. If an answer is wrong, copy the text from the terminal and say what you held up.

- [ ] **1. Test the newest book version.** Ask "Tell me more about it".
  - Show the two books again that it missed at 6:19 PM on December 28. Both should be found now.
  - Then show a few books that you have not shown before. Only those are a fair test.
  - Hold the cover close and avoid light on it. A cover that is hard to read can take 10 to 20
    seconds.
  - Guide: [docs/reading.md](docs/reading.md).
- [ ] **2. Ask in your own words, with sound around you.** Try "Who makes this?" and "What am I
      holding?". Try it with a running tap and with music, and let somebody else ask. Write down the
      "You said" lines that were wrong. A loud television will probably still confuse it. Guide:
      [docs/understanding.md](docs/understanding.md).
- [ ] **3. Test the descriptions after the second training.** Ask "Describe the object" about the
      printed cup, the remote (it should be a rectangle), and things you have not shown before. Is
      the sentence after "In my own words" true? Guide: [docs/descriptions.md](docs/descriptions.md).
- [ ] **4. Test brands and companies with new things.** Ask "Tell me more about it" about:
  - a coaster you have not shown before
  - something from the kitchen with a brand on it: it should say the type and the brand
  - something with a well-known logo and no name. Guide: [docs/logos.md](docs/logos.md).
- [ ] **5. Test squares with new objects.** Hold up about 10 objects you have not used before, mostly
      squares, close and with the flat side toward the camera. The score to beat is 9 of 13, with 5
      of 8 squares: `python scripts/run_app.py --webcam`. Press space for an answer and `q` to stop.
- [ ] **6. Run the automatic tests on the Mac.** All 519 should pass: `python -m pytest`
- [ ] **7. Push to GitHub.** The last commits of December 28 were only on the Mac that evening:
      `git push`
- [ ] **8. Back up what is not on GitHub.** Copy these to a private place, such as an external drive:
      `models/shape_cnn.pt`, `models/outline_finder.pt`, `models/writer.pt`,
      `models/understander.pt`, `models/photo_store/`, `data/photos/` and `data/webcam/`.

## Make the model better

This is about naming the shape. Ben paused it on December 27 to work on speech. Known weak spots, from our tests:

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
      a little further on them. After the second training, 31 of its 40 sentences about Ben's
      pictures were true.
- [ ] Make the sentences more different. Many sound alike, such as "a card with a picture on it".
- [ ] A movie case is often called a book. Add such photos to the photo store.
- [ ] Add your own things to `src/shape_ai/describe/object_names.txt`. No training is needed.

## Make reading and looking up better

- [ ] Measure books again with new photos. All 168 test photos are used up now.
- [ ] Check the product catalog UPCitemdb with a real answer. So far it was only tested with made-up
      ones.
- [ ] Ask Open Food Facts a second time when it is too busy to answer.
- [ ] Say that Wikipedia is busy when an extra search is refused. Now it can say "I could not find
      out which one it is".
- [ ] If two products fit equally well, choose the one with the plainest name.
- [ ] Words around a circle are sometimes read twice, once cut short.

Known limits: very fancy letters, a circle of words that is partly covered, and letters other than
Latin ones.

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
- [ ] Facts come from free sources without an account: Wikipedia, Open Library, Apple Books, the
      Internet Archive, Open Brewery DB, OpenStreetMap, Open Food Facts, and UPCitemdb last.
- [ ] "What is this?" works without the internet. Only "Tell me more about it" goes online.
- [ ] It names a logo only when it is 80% sure, or 90% if there are words on the object.
- [ ] When it is not sure what you asked, it asks back, and you can answer "yes".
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
- [x] Deep descriptions with our own sentence writer
- [x] Read the words on an object, and look up facts about it
- [x] Ignore background sounds and understand your own words (built; test 2 above is still open)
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
- [ ] Listen all the time, without pressing space, if Ben wants that.
- [ ] Update [docs/app.md](docs/app.md). Its "Checked" part still says that only one
      webcam picture was tried and that the live window was tested only with a fake camera.
