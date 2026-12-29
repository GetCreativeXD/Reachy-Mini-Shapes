# Progress

Exactly what we did, step by step. What is left is in [TODO.md](TODO.md).

| Day | What we reached |
| --- | --- |
| [December 26](#december-26-2026) | Steps 00 to 07: from a plan to naming shapes from a live webcam |
| [December 27](#december-27-2026) | Held objects, better squares, and step 08: questions with spoken answers |
| [December 28](#december-28-2026) | Deep descriptions, reading words on objects, and facts about exact books, brands and companies |

The current scores are at the end, in [Where we stopped](#where-we-stopped).

# December 26, 2026

In one day the project went from a plan to a program that names shapes from a live webcam.
Steps 00 to 07 of the plan were built.

Times are Pacific. A time in a heading is when that part was saved in git. The code like
`430c496` is the commit, so `git show 430c496` shows every line that changed.

| Part | Time | Result |
| --- | --- | --- |
| [1. Setup](#1-project-setup-step-00-1118-am) | 11:18 AM | Folders, packages, README |
| [2. Dataset](#2-dataset-steps-01-and-02-1119-am) | 11:19 AM | 1,600 drawn pictures |
| [3. Picture sources](#3-one-way-to-load-pictures-1122-am) | 11:22 AM | Files and webcam work the same way |
| [4. OpenCV baseline](#4-opencv-baseline-step-03-1123-am) | 11:23 AM | 100% on clean pictures, weak on hard ones |
| [5. First model](#5-first-pytorch-model-steps-04-and-05-1137-am) | 11:37 AM | 236 of 240 right |
| [6. Second model](#6-second-model-shadow-noise-and-unknown-shapes-1215-pm) | 12:15 PM | 240 of 240, and it can say "I'm not sure" |
| [7. Similar pictures](#7-similar-picture-search-step-06-1231-pm) | 12:31 PM | Finds the five closest stored pictures |
| [8. The app](#8-one-program-for-everything-step-07-105-pm) | 1:05 PM | One command for everything |
| [9. Third model](#9-third-model-busy-rooms-139-pm) | 1:39 PM | Trained on busy rooms, still poor on real photos |
| [10. Fourth model](#10-fourth-model-flatshapenet-and-bens-photos-659-pm) | 6:59 PM | 8 of Ben's 11 test photos right |
| [11. Webcam fixes](#11-live-webcam-tests-and-fixes-708-pm-to-737-pm) | 7:08 PM | 12 of 13 new drawings right |
| [12. Fifth model](#12-fifth-model-photos-of-real-objects-822-pm-to-958-pm) | 9:55 PM | 116 of 175 object photos right |

## 1. Project setup, step 00 (11:18 AM)

**Built**

- The folders `src/shape_ai/`, `scripts/`, `tests/`, `docs/`, `models/` and `reports/`
- `requirements.txt`, with the exact version of every package, such as PyTorch 2.16.0 and
  OpenCV 5.1.0
- `.gitignore`, which keeps data, models and private pictures out of git
- `scripts/check_environment.py`, which checks that the installation works
- `README.md`, with the setup steps

**Decided:** Ben asked for readable, commented code, and files that are easy to find.

Commits: `2a3538c`, `48d98b5`, `ec6fce6`, `ecda9e5`

## 2. Dataset, steps 01 and 02 (11:19 AM)

**Built**

- `src/shape_ai/data/generator.py` draws one shape per picture, with a random size, position,
  rotation, color, background and noise.
- `src/shape_ai/data/preprocess.py` shrinks a picture without stretching it, so a square stays
  a square.
- `src/shape_ai/data/build.py` and `scripts/generate_dataset.py` create, check and preview the
  set.

**Result:** 1,600 pictures, 400 per shape. Each shape has 280 for training, 60 for validation
and 60 for testing. The seed is 42.

**Problem on the Mac:** the script stopped with `No module named 'shape_ai'`, because the
packages were not installed yet. After `pip install -r requirements.txt` it worked.

**Checked on the Mac:** `--verify` said that every image matches its seed. Compared with
Claude's Linux computer, 5 of the 1,600 pictures differ by one pixel, which is harmless.

**Decided by Claude, not confirmed by Ben:** a rectangle is at least 1.4 times as long as it is
wide.

Commits: `ed9c6f6`, `54a40f4`, `09b62dc`, `fe1799b`, `281b6dc`. Guide:
[docs/dataset.md](docs/dataset.md)

## 3. One way to load pictures (11:22 AM)

**Built**

- `src/shape_ai/sources/base.py` is the promise that every picture source keeps.
- `file.py` and `webcam.py`, in the same folder, are the two working sources.
- `robot.py` is a placeholder that says the robot camera is not available yet.
- `src/shape_ai/seed.py` makes random steps repeatable.
- `scripts/load_image.py` loads one picture and describes it.

**Checked on the Mac:** all 11 tests for this part passed.

**Problem on the Mac:** the webcam did not open, because macOS had not given Terminal permission
to use the camera. After Ben allowed it, the webcam picture looked good.

Commits: `97c3f9c`, `6b276bf`, `430c496`. Guide: [docs/image_sources.md](docs/image_sources.md)

## 4. OpenCV baseline, step 03 (11:23 AM)

**Built**

- `src/shape_ai/baseline/opencv_shapes.py` finds the outline, counts the corners and compares
  the sides. It learns nothing.
- `draw.py` draws the outline and the answer on the picture.
- `evaluate.py` and `scripts/run_opencv_baseline.py` measure the score.

**Result**

| Pictures | Right |
| --- | --- |
| Clean test pictures | 100% |
| Half in shadow | 70.0% |
| Very strong noise | 60.4% |
| Edge partly covered | 49.6% |
| Second shape on top | 13.8% |
| Cluttered background | 0% |

All rows except the first are validation pictures.

**What it showed:** simple rules are enough for clean drawings. A trained model has to prove
itself on the hard pictures.

Commits: `f1ebef5`, `ccda7b9`, `37c4f08`, `1d98795`, `1201a42`, `c32a7e6`. Guide:
[docs/opencv_baseline.md](docs/opencv_baseline.md)

## 5. First PyTorch model, steps 04 and 05 (11:37 AM)

**Built**, in `src/shape_ai/model/`

- `network.py`: the neural network, trained from zero with no pretrained parts
- `dataset.py`: loads the pictures and varies them during training
- `training.py`: the training loop
- `checkpoint.py`: saves and loads the trained model
- `evaluation.py` and `plots.py`: scores, confusion matrix and charts
- `predictor.py`: names the shape in one picture
- `scripts/train_cnn.py`, `evaluate_cnn.py`, `predict_cnn.py` and `inspect_batch.py`: the commands

**Problem:** the first training run learned nothing. It stayed near 24%, which is guessing.
Every picture had random colors, and they hid the outlines.

**Fix:** the network now turns each picture gray and gives all pictures the same contrast.

**Result:** 236 of 240 clean test pictures right (98.3%). All four mistakes were rectangles
with nearly equal sides that it called squares.

**Weak spots found:** it got only 47% with a shadow, where OpenCV got 70%. It also called
pentagons squares and stars triangles, and was sure about it.

**Checked on the Mac:** Ben ran `evaluate_cnn.py` and got the same score.

Commits: `733e386`, `aedb8f6`, `b266e59`, `2f12b77`, `339ad25`, `0d8b156`, `0799604`. Guide:
[docs/cnn.md](docs/cnn.md)

## 6. Second model: shadow, noise and unknown shapes (12:15 PM)

Ben chose to train on shadows, noise and unknown shapes before moving on.

**Built**

- `src/shape_ai/data/extra.py` and `scripts/generate_extra_images.py` draw 1,668 more pictures:
  shapes drawn only as outlines, and unknown shapes such as stars, hearts and pentagons.
- The model got a fifth answer, "unknown".
- Random shadow and noise are added to the pictures during training.

**Problem:** the first network was too small. Even on its own training pictures it stopped near
75%.

**Fix:** a larger network that keeps both the average and the strongest signal of each filter.
Shadow and noise are added little by little, because starting with the hardest pictures did not
work.

**Result**

| Test pictures | New model | OpenCV |
| --- | --- | --- |
| Clean | 100% | 100% |
| Half in shadow | 87.5% | 68.3% |
| Very strong noise | 97.1% | 65.8% |
| Unknown shapes, answered "I'm not sure" | 98% | 97% |

Trapezoids still fooled it: 9 of 30 got a wrong name.

**Decided by Claude, not confirmed by Ben:** the program says "I'm not sure" when "unknown" wins
or when no answer reaches 80%.

Commits: `774090c`, `dcbc430`, `af2986f`, `a7d8a74`. Ben saved this point as `75151e9`.

## 7. Similar picture search, step 06 (12:31 PM)

**Built**, in `src/shape_ai/search/`

- `embeddings.py` takes the 256 numbers that the model makes just before its answer. Similar
  shapes get similar numbers.
- `store.py` saves those numbers for all training pictures and finds the closest ones.
- `evidence.py` puts the similar pictures next to the model's answer, without changing it.
- `plots.py` draws the picture and its matches.
- `scripts/build_vector_store.py`, `find_similar.py` and `evaluate_search.py` are the commands.

**Result:** on clean test pictures, every match had the right shape. In heavy shadow, 88% did.
Comparing plain pixels gets only 27% on clean pictures.

**Limit found:** the search uses the model's own numbers. When the model was sure but wrong, the
similar pictures agreed with it all 11 times.

**Problem on the Mac:** `find_similar.py` crashed with `OMP: Error #15`. PyTorch and the FAISS
search library each bring their own copy of the same helper library, and the Mac does not allow
two.

**Fix (12:46 PM):** on a Mac the search uses NumPy, which gives the same matches. Ben ran it
again and confirmed that it works.

Commits: `4456f10`, `c3d1109`, `b25f558`, `ea3b798`. Guide:
[docs/vector_search.md](docs/vector_search.md)

## 8. One program for everything, step 07 (1:05 PM)

**Built**, in `src/shape_ai/app/`

- `pipeline.py` passes a picture from part to part.
- `interfaces.py` lists what each part must be able to do. Speech and the robot connect here
  later.
- `build.py` holds the settings and chooses the real parts.
- `responses.py` has the fixed sentences, such as "I see a triangle."
- `finder.py` gets the similar pictures.
- `result.py` and `outputs.py` hold the answer and print it as text or JSON.
- `scripts/run_app.py` is the command.

**Result:** all 240 clean test pictures were named correctly. Of 510 outlined and unknown
shapes, 500 were right. 155 automatic tests passed on Linux.

**Decided:** Ben chose to improve the webcam accuracy before starting on speech.

Commits: `4f54adb`, `ab0cb4c`, `3d1d4e0`. Guide: [docs/app.md](docs/app.md)

## 9. Third model: busy rooms (1:39 PM)

**Built**

- `src/shape_ai/data/scenes.py` and `scripts/generate_scenes.py` draw shapes held up in a messy
  room, with a hand, uneven light and blur.
- `src/shape_ai/data/photos.py` and `scripts/take_photos.py` take and label webcam photos.
- The webcam picture is now cut to the middle square, so a shape looks larger.

**Tested on Ben's first 8 photos of pen drawings:** 1 right, 1 wrong and 6 "I'm not sure". The
pen lines were thin, the drawings were small, and the notebook page is a rectangle itself.

Commits: `c07960e`, `064c76c`. Guide: [docs/webcam_photos.md](docs/webcam_photos.md)

## 10. Fourth model: FlatShapeNet and Ben's photos (6:59 PM)

**Pictures added**

- **FlatShapeNet**, which Ben asked for. It turned out to be a program that imitates hand
  drawing, with no pictures included. Claude ran it to make 10,400 pictures and kept 1,605 that
  fit our rules.
- **Ben's photos.** There were 31 different ones, after leaving out 8 exact copies. 19 went into
  training and 11 were kept for testing only. One was left out, because it showed a box from a
  corner.
- **More busy rooms**, now 4,530 pictures, with notebook pages, faint pen lines and objects.

**Built**

- `src/shape_ai/data/flatshapenet.py` and `scripts/import_flatshapenet.py`
- `scripts/import_photos.py`, which adds photos from a phone

**Changed in the model**

- Larger input pictures, 160 x 160 instead of 96 x 96, because thin lines disappeared
- A second version of each picture that shows thin lines
- Closer looks at the middle of the picture when the model is unsure

**Decided by Ben:** real objects are named by their shape too. The Kindle, TV remote and cat
scratcher changed from "unknown" to "rectangle".

**Decided by Claude, not confirmed by Ben:** a drawing counts more than the page it is on, and an
empty page is a rectangle.

**Test of FlatShapeNet alone:** we trained the same network with and without it. It went from 33%
to 97% on FlatShapeNet's own shapes, but stayed at 3 of 10 on Ben's photos.

**Result:** 8 of Ben's 11 test photos right, none wrong and 3 "I'm not sure". The model trained
only on drawings got 2. Training took 52 minutes.

**Delay:** the model was ready at about 4:00 PM, but the Mac was offline, so it was copied at
6:59 PM.

Commits: `74497f3`, `e709633`. Guides: [docs/flatshapenet.md](docs/flatshapenet.md) and
[docs/webcam_photos.md](docs/webcam_photos.md)

## 11. Live webcam tests and fixes (7:08 PM to 7:37 PM)

These fixes changed the program around the model. No training was needed.

**Test 1, about 7:05 PM.** Ben held up a drawn triangle. Answer: "I'm not sure", with a best
guess of unknown at 50.2%.

- **Added (7:08 PM):** `src/shape_ai/sources/preview.py`, a live camera window. Space gives an
  answer and `q` stops. Each judged picture is saved in `data/webcam/`, outside git.
- **Likely cause:** the drawing was off to one side or too small. The program only looked closer
  at the middle.
- **Fixed (7:18 PM):** `src/shape_ai/model/drawing_finder.py` searches the whole picture for a
  pen drawing. On moved or shrunken copies of Ben's test photos, right answers went from 11 to
  41 of 55.

**Test 2, 7:16 PM to 7:21 PM.** In the first four pictures, the program named a triangle, a
circle and a rectangle, and was unsure once. In the last six (two squares, three rectangles and a
circle) it said "I'm not sure" every time.

- **Cause:** drawings on the pages behind showed through the paper.
- **Fixed (7:37 PM):** the program makes a clean copy of the drawing without the faint lines, and
  the model judges that copy. Five of those six pictures were then right.
- **Cost:** Ben's test photos went from 9 to 8 right of 11, and the moved copies from 41 to 34 of
  55. Nearly all of the lost ones became "I'm not sure".

**Test 3, 7:44 PM to 7:46 PM.** Ben held up 13 new drawings, and **12 were right**. The miss was
a square drawn as a flattened diamond, about a quarter wider than it was tall. The program said
"I'm not sure".

**Also learned:** squares and rectangles get mixed up when the long side is 1.15 to 1.3 times the
short side.

Commits: `2e1f19a`, `5d8ee52`, `3189588`, `0de9b41`. Ben saved this point as `637fcf2`.

## 12. Fifth model: photos of real objects (8:22 PM to 9:58 PM)

**Collecting the photos**

1. Ben sent a script that downloads photos of 60 objects from Openverse. Claude wrote a new
   version, `scripts/download_object_photos.py`, that gets up to 8 photos per object and
   continues where it stopped.
2. Ben ran it on the Mac. It saved 74 photos, all of round objects, before Openverse's daily
   limit stopped it.
3. Claude switched to Open Images, a public photo collection from Google, and wrote
   `scripts/download_open_images.py`.
4. Claude looked at more than 2,000 photos and kept 784: 773 from Open Images and 11 from
   Openverse. Many others showed something else, such as people playing frisbee.
5. `src/shape_ai/data/object_photos.csv` lists every photo with its photographer and license.

| | Circle | Triangle | Square | Rectangle | Unknown | Total |
| --- | --- | --- | --- | --- | --- | --- |
| Training | 121 | 82 | 160 | 76 | 76 | 515 |
| Validation | 23 | 15 | 31 | 13 | 12 | 94 |
| Test | 38 | 27 | 50 | 29 | 31 | 175 |

**Training:** 36 rounds over all pictures, 64 minutes on Claude's computer.

**Result**

| Right answers | Fourth model | Fifth model |
| --- | --- | --- |
| Photos of real objects (175) | 66 | **116** |
| Road signs only (51) | 20 | 44 |
| Ben's test photos (11) | 8 | 10 |
| Ben's webcam pictures (25) | 20 | 21 |
| Drawn busy rooms (475) | 420 | 431 |

- **Better:** it got 8 of 9 flying discs and 4 of 5 calculators right, and it never saw either
  kind in training.
- **Still bad:** only 2 of 14 light switches were right.
- **Worse:** on moved or shrunken copies of Ben's test photos, wrong names went from 3 to 8 of
  55. It also calls the Kindle a square now, where the fourth model was unsure.

**On the Mac**

- Ben ran `download_open_images.py`. A few photos failed at first with "Connection reset by
  peer", but all 784 are there now.
- Ben rebuilt the similar picture search at 10:00 PM. It holds 7,384 pictures.
- Ben tried a few nearby objects with the webcam. It seems to work, but it needs more testing.
  Three pictures were saved, which is too few for a score.

Commits: `a066510`, `ca67aed`, `41ec654`, `8fd54be`. Guide:
[docs/object_photos.md](docs/object_photos.md)

**At the end of the day,** Ben pushed the work to GitHub at 10:10 PM (`495fb49`). The model got
116 of 175 photos of real objects right, and 216 automatic tests passed on Claude's Linux
computer.

# December 27, 2026

The program learned to find an object that is held up to the webcam, got better at squares, and
can now answer questions aloud. Step 08 (speech) is built. Step 09 (robot) is not started.

| Part | Time | Result |
| --- | --- | --- |
| [13. Held objects](#13-objects-held-up-to-the-webcam-205-pm) | 2:05 PM | 6 of Ben's 7 objects right, up from 2 |
| [14. Squares](#14-squares-first-round-504-pm) | 5:04 PM | 9 of 13 right in a fresh test |
| [15. Squares again](#15-squares-second-round-630-pm) | 6:30 PM | 16 of 20 earlier squares right, up from 12 |
| [16. Typed questions](#16-typed-questions-and-spoken-answers-step-08-part-1-645-pm) | 6:45 PM | Works on the Mac |
| [17. Microphone](#17-asking-by-microphone-step-08-part-2-744-pm) | 7:44 PM | Works on the Mac with a real voice |

**Ben's three object tests on the Mac**

| Time | Version tested | Circles | Rectangles | Squares | All |
| --- | --- | --- | --- | --- | --- |
| 11:55 AM | Fifth model, from December 26 | 1 of 1 | 1 of 6 | none | 2 of 7 |
| 2:16 PM | Part 13 | 6 of 6 | 4 of 5 | 2 of 12 | 12 of 23 |
| 5:10 PM | Part 14 | 2 of 2 | 2 of 3 | 5 of 8 | 9 of 13 |

These are the fairest scores we have, because each version met new pictures. The version from
part 15 has not had such a test yet.

## 13. Objects held up to the webcam (2:05 PM)

**Problem:** at 11:55 AM Ben held up one circle and six rectangles. The circle and one rectangle
were right. The other five got "I'm not sure".

**Cause:** covers full of pictures and text, fingers over the edge, and a person and a room
behind the object. The model had mostly learned from objects on plain backgrounds.

**First try, not used:** we made 3,388 practice pictures of printed objects in front of real
rooms, and trained the shape model further on them. It still got 2 of 7, so we threw that version
away.

**Second try, used:** two small extra networks of our own, trained from zero.

- The *outline finder* marks which pixels belong to the held object.
- The *judge* names that outline, or says "unknown".
- They are used only when the shape model names nothing.
- A drawing still counts more than the page it is on.

**Built**

- `src/shape_ai/data/held.py`: makes the practice pictures out of real photos, like scissors and
  glue
- `src/shape_ai/data/background_photos.csv`: lists those photos with photographer and license
- `src/shape_ai/model/outline_finder.py`: the two networks
- `src/shape_ai/model/outline_training.py` and `scripts/train_outline_finder.py`: their training
- `scripts/generate_held.py`: makes 318 test pictures of held objects
- `src/shape_ai/model/predictor.py`, changed: asks the new networks when the shape model is unsure

The trained networks are in `models/outline_finder.pt`, which is not in git.

**Result**

| Test pictures | Right before | Right after | Wrong before | Wrong after |
| --- | --- | --- | --- | --- |
| Ben's 7 objects | 2 | 6 | 0 | 0 |
| All 32 webcam pictures so far | 23 | 28 | 1 | 1 |
| Made pictures of held objects (318) | 112 | 229 | 12 | 13 |
| Photos of real objects (175) | 116 | 125 | 24 | 26 |
| Drawn busy rooms (475) | 431 | 424 | 12 | 31 |

**Still missed:** a red cloth in a shiny bag.

**Worse:** unknown shapes, such as a cross, get a wrong name more often.

240 automatic tests passed on Linux.

Commits: `553f8d1`, `9eaec84`. Guide: [docs/outline_finder.md](docs/outline_finder.md)

## 14. Squares, first round (5:04 PM)

**Problem:** at 2:16 PM Ben held up 23 objects. Circles and rectangles were good, but only 2 of
12 squares were right. Three were called rectangles and seven got "I'm not sure".

**Cause:** the outline included Ben's hand. The practice pictures only had simple drawn fingers,
so the finder took the palm behind an object for a part of it.

**What we did**

1. Cut 207 real hands out of public photos, with the new `src/shape_ai/data/hands.py`, and added
   194 photos with a person close by.
2. Made new practice pictures with a real hand behind the object.
3. Trained the outline finder again. The hand was mostly gone, but ceiling lamps and bright
   windows still stuck to some outlines.
4. Added lamps and windows to the practice pictures, and trained 10 more rounds.
5. Changed the judge. It now sees each outline twice: as found, and with loose bits cut off.
6. Trained the judge with rectangles that are at least 1.3 times as long as wide, so squares and
   rectangles are easier to tell apart.

**Tried and left out:** cutting the lamp and window off afterwards did not help.

**Result**

| Test pictures | Right before | Right after | Wrong before | Wrong after |
| --- | --- | --- | --- | --- |
| Ben's 23 objects | 12 | 18 | 3 | 2 |
| Of those, the 12 squares | 2 | 7 | 3 | 2 |
| Ben's 32 earlier webcam pictures | 28 | 27 | 1 | 2 |
| Made pictures of held objects (318) | 231 | 256 | 11 | 6 |
| Photos of real objects (175) | 125 | 135 | 26 | 24 |
| Drawn busy rooms (475) | 424 | 423 | 31 | 35 |

The 318 made pictures were drawn again with real hands, so the "before" score differs a little
from part 13.

**Fresh test, 5:10 PM.** Ben held up 13 objects that nobody had used to change anything:

| | Right | Wrong | Not sure |
| --- | --- | --- | --- |
| Circles | 2 of 2 | 0 | 0 |
| Rectangles | 2 of 3 | 0 | 1 |
| Squares | 5 of 8 | 1 (called rectangle) | 2 |
| **All** | **9 of 13** | **1** | **3** |

249 automatic tests passed on Linux.

Commits: `fa36b23`, `fa15dee`, `654e47a`. Ben saved this point as `e5a1eba`. Guide:
[docs/outline_finder.md](docs/outline_finder.md)

## 15. Squares, second round (6:30 PM)

**Decided by Ben:** keep improving squares before starting speech.

**What we found and changed**

1. Two white boxes were taken for a page with a drawing on it. An outline that is at least 97%
   sure to be a square now counts as an object.
2. A Rubik's cube was so small in the picture that its outline was rough. The finder now zooms in
   on the object and looks a second time.
3. The finder was trained for 16 more rounds, with 10,080 new practice pictures in every round, so
   it could not learn them by heart. Then the judge was trained again.
4. If the outline and the shape model disagree about square or rectangle, the surer one wins.

**Tried and left out:** using the old and new versions together gave no real gain.

**Result**

| Test pictures | Right before | Right after | Wrong before | Wrong after |
| --- | --- | --- | --- | --- |
| Ben's 23 objects (2:16 PM) | 18 | 21 | 2 | 2 |
| Ben's 13 objects (5:10 PM) | 9 | 10 | 1 | 0 |
| Squares in those two tests (20) | 12 | 16 | 3 | 2 |
| Made pictures of held objects (318) | 256 | 266 | 6 | 7 |
| Photos of real objects (175) | 135 | 130 | 24 | 26 |
| Drawn busy rooms (475) | 423 | 423 | 35 | 38 |

**Not a fair score:** Ben's pictures showed us what to fix. Ben has not tested this version on new
objects yet.

**Still weak:** glossy objects that mirror the room, and objects that are nearly square.

250 automatic tests passed on Linux.

Commits: `46e3b1e`, `da3b1f0`, `c9fb08c`. Guide: [docs/outline_finder.md](docs/outline_finder.md)

## 16. Typed questions and spoken answers, step 08 part 1 (6:45 PM)

**Decided by Ben:** start the next part of the project, and come back to improving objects later.

**Built**

- `src/shape_ai/speech/commands.py`: turns a question into one of seven intents, with fixed rules
- `src/shape_ai/speech/replies.py`: the fixed answers
- `src/shape_ai/speech/speaker.py`: says them with the computer's own voice (`say` on a Mac)
- `src/shape_ai/speech/conversation.py`: one question in, one answer out
- `scripts/talk.py`: the command, for a picture file or `--webcam`
- `src/shape_ai/sources/preview.py`, changed: the camera window also reacts to a typed question

**Questions it understands**

| Question | Example of an answer |
| --- | --- |
| What shape do you see? | "I see a triangle." |
| Describe the object | "I see a triangle. A triangle has three straight sides and three corners. I am 97 percent sure." |
| Find a triangle | "No, I see a circle, not a triangle." |
| Search for similar examples | "I see a triangle. The most similar pictures I know show 4 triangles and 1 square." |

"Help" and "Quit" work too. The shape model still decides the shape. Speech only chooses how to
say it.

**Checked on the Mac:** Ben ran it with a picture and with the webcam, and both worked.

35 new tests, 285 in total, passed on Linux.

Commits: `9820f4c`, `eab0e32`. Guide: [docs/speech.md](docs/speech.md)

## 17. Asking by microphone, step 08 part 2 (7:44 PM)

**Built**

- `src/shape_ai/speech/microphone.py`: records a question, and stops after one second of quiet
- `src/shape_ai/speech/transcriber.py`: turns the recording into text with Whisper, a ready-made
  speech model from OpenAI that runs on your own computer
- `src/shape_ai/speech/questions.py`: collects typed and spoken questions in one place
- `--listen` in `scripts/talk.py`: space in the camera window, or an empty line in the terminal,
  starts listening
- `requirements.txt`, changed: added sounddevice, openai-whisper and certifi

**Decided by Claude:** OpenAI's own Whisper and not faster-whisper. It runs on the PyTorch we
already have. faster-whisper needs a package that has no version for Python 3.15 on a Mac yet.

**Problems found while testing**

- Given only noise, a small Whisper model invented sentences. A recording without speech is now
  never sent to it.
- Whisper once heard "Find a triangle" as "I'm the Tri-Angle". It now gets a hint with the words
  to expect.

**Result:** Whisper understood 18 of 20 questions from a computer voice. It heard "Help" as "Hell"
twice. The whole chain worked on Linux with a virtual microphone. On 2026-12-28 Ben tried it on the
Mac with a real voice, and it worked.

13 new tests, 298 in total, passed on Linux.

Commits: `31b6cf9`, `a02dd52`. Guide: [docs/speech.md](docs/speech.md)

# December 28, 2026

The program can now describe an object in its own sentences, read the words on it, say exactly which
book or company it is, and look up facts about it. It also ignores more background sound and
understands questions in your own words. Step 09 (robot) is not started.

| Part | Time | Result |
| --- | --- | --- |
| [18. Deep descriptions](#18-deep-descriptions-1204-pm) | 12:04 PM | A network of our own writes a sentence about the picture |
| [19. Object facts from Wikipedia](#19-object-facts-from-wikipedia-1240-pm) | 12:40 PM | "Tell me more about it" gives facts |
| [20. First test by Ben, and what it changed](#20-first-test-by-ben-and-what-it-changed-1240-pm) | 12:40 PM | The picture is taken when you start to speak |
| [21. Reading the words on an object](#21-reading-the-words-on-an-object-142-pm) | 1:42 PM | Reads a title and finds that exact book |
| [22. Similar photos in the description](#22-similar-photos-in-the-description-142-pm) | 1:42 PM | The first name is right for 85% of photos, up from 79% |
| [23. From a brand to the product](#23-from-a-brand-to-the-product-201-pm) | 2:01 PM | Works out the type of thing, then looks for the product |
| [24. Companies and products without a daily limit](#24-companies-and-products-without-a-daily-limit-217-pm) | 2:17 PM | Finds small breweries and shops too |
| [25. Recognizing logos](#25-recognizing-logos-240-pm) | 2:40 PM | Knows 183 brands, right on 155 of 310 photos |
| [26. Second training: held things, prints and long shapes](#26-second-training-held-things-prints-and-long-shapes-304-pm) | 3:04 PM | The sentence names the held thing in 85% of photos, up from 51% |
| [27. Faded print and short brewery names](#27-faded-print-and-short-brewery-names-313-pm) | 3:13 PM | All four coaster pictures lead to the right brewery |
| [28. What a book is about](#28-what-a-book-is-about-330-pm) | 3:30 PM | A short description of the book |
| [29. Spell checking, useless print and more companies](#29-spell-checking-useless-print-and-more-companies-405-pm) | 4:05 PM | All five new book pictures and three company things found |
| [30. Background sounds, and questions in your own words](#30-background-sounds-and-questions-in-your-own-words-420-pm) | 4:20 PM | 91 of 102 new wordings right, up from 52 |
| [31. Brands in smaller print, and drinks](#31-brands-in-smaller-print-and-drinks-423-pm) | 4:23 PM | Brand, type and style of a drink found |
| [32. Books that are hard to read](#32-books-that-are-hard-to-read-606-pm) | 6:06 PM | 52 of 84 book photos right, up from 35 |
| [33. Titles without a readable author](#33-titles-without-a-readable-author-640-pm) | 6:40 PM | All seven of the last pictures right, in Claude's test |

**Ben's tests on the Mac**

| Time | What Ben tried | What happened | Fixed in |
| --- | --- | --- | --- |
| 9:20 AM | Asking by microphone | It worked | |
| 12:11 PM | A remote and a printed cup | The remote was named, the cup was missed | Parts 20 and 26 |
| 12:55 PM | A book | It said "a book", and explained what books are | Part 21 |
| 1:45 PM | A round coaster | The brewery's name around the edge was not read | Part 23 |
| 2:08 PM | A coaster of a small brewery | Only a part of the name was read | Part 24 |
| 2:55 PM | Three coasters, four pictures | One was right | Part 27 |
| 3:17 PM | Three books | Two were found, but only with their year | Part 28 |
| 3:22 PM | Three things from companies, four more books | No facts about the companies, large words missed on three books | Part 29 |
| 4:08 PM | A bottle | The words were read, but the brand was not looked up | Part 31 |
| 4:31 PM | Three new books, four pictures | One was right, but with the story of its film | Part 32 |
| 6:19 PM | Four books, seven pictures | Two books were right, two were read well but not found | Part 33 |

After each test, Claude fixed what went wrong with Ben's own pictures. So a fair test needs things
that the program has not seen yet. Ben has not tried the version from part 33.

**Decided by Ben**

- The search for similar pictures is a part of "Describe the object", and uses no internet.
- No larger search for logos.
- Anybody may ask the robot a question, so it does not check whose voice it hears.

**Proposed by Claude, and Ben agreed:** "Tell me more about it" may send more of the words printed on
an object. It may open the website of a small company, which can then see Ben's internet address. It
may look up the name of a company on a business card or badge. It never sends a picture.

## 18. Deep descriptions (12:04 PM)

**Built**

- `src/shape_ai/describe/writer.py`: our own network that writes a sentence about a picture, one word
  at a time. It has 11 million weights and knows 10,000 words.
- `locate.py` and `measure.py` find the object and measure its colors, size, place and tilt.
- `names.py` guesses what the object is, from the list in `object_names.txt`.
- `wording.py` turns all of that into sentences. The picture itself chooses the words.
- `scripts/talk.py` uses it for "Describe the object". `--short` gives the old answer.

**Trained** on COCO: 118,000 photos with five sentences each, written by people. CLIP, a ready-made
model from OpenAI, looked at every photo first (30 minutes). Then our writer trained for four rounds
(95 minutes).

**Decided by Claude:** CLIP as the eyes, because learning to see from zero needs millions of
pictures. The shape still comes only from our own model. Words such as "man" and "woman" became
"person" in the training sentences.

**Problems found while testing**

- The newest PyTorch can no longer open OpenAI's CLIP file. We now read the weights out of it
  ourselves, without running anything in it.
- The writer called a coaster "a cup" and a game disc "a frisbee". A sentence is now dropped if it
  contradicts the measured facts or CLIP's guess.
- Warm lamps made a white card look orange. The colors are now corrected for the light.

**Result:** on 300 new photos, 66% of the important words in its sentences were also used by a person
who described the photo. By luck it would be 9%. All 68 webcam pictures got a different description.
About 6 in 10 of the writer's sentences about them were true, by Claude's own count.

32 new tests, 330 in total, passed on Linux.

Commits: `500bd57`, `83edf7b`, `cdc2777`, `294aeea`. Guide: [docs/descriptions.md](docs/descriptions.md)

## 19. Object facts from Wikipedia (12:40 PM)

Ben asked for a way to look up an object's name online, without sending a picture.

**Built**

- `src/shape_ai/lookup/`: takes the name of the object, finds the article on Wikipedia, and keeps the
  first two sentences. It needs no account, key or new package.
- `scripts/talk.py` has the new question "Tell me more about it". `--offline` switches it off.

**Decided by Claude:** Wikipedia as the source. An unsure name is not looked up. Only this question
goes online, and only the name of the object is sent.

**Problems found while testing**

- Some names mean many things: "speaker", "keyboard", "coaster". `article_titles.txt` now says which
  article we mean.
- Wikipedia limits how often one internet address may ask. The robot then says that Wikipedia is
  busy, and not that the internet is off.

**Result:** every name in `object_names.txt` leads to a fitting article on the real Wikipedia, by
Claude's own reading.

Commits: `60b740d`, `59f0b5d`. Guide: [docs/lookup.md](docs/lookup.md)

## 20. First test by Ben, and what it changed (12:40 PM)

Ben held up a remote and a printed cup. The remote was named correctly. The answer about the cup
was wrong: it talked about video games.

**The cause:** the camera picture was taken after the question had ended. By then the cup was
already out of view. In an earlier picture, with the cup in it, the writer said that a
person was holding a glass with a print on it. That question was "What is this?", which only gave the shape.

**What changed:**

- The picture of the moment you start to speak is judged (`sources/preview.py`,
  `speech/questions.py`).
- "What is this?" and "What am I holding?" now describe the object (`speech/commands.py`).

361 automatic tests passed on Linux. The sentence writer was trained further in part 26.

Commit: `cbfe51b`.

## 21. Reading the words on an object (1:42 PM)

Ben held up a book. The robot said "a book" and then explained what a book is. Ben wants
to hear which book it is, and the same for any object with writing on it.

**Built**

- `src/shape_ai/reading/`: finds the lines of text on the object and reads them, on this computer.
  Two ready-made networks (PP-OCRv6, 27 MB, downloaded on the first start) run in OpenCV. No new
  package is needed.
- `src/shape_ai/lookup/exact.py` and `open_library.py`: search Open Library (books) and Wikipedia for
  the largest words, and accept a result only if its title is printed on the object.
- "What is this?" and "Describe the object" now start with the words on the object. "Tell me more about
  it" says exactly which one it is, with facts about it.

**Decided by Claude:** "What is this?" stays offline. At most six lines of large print are sent, never a
picture, and nothing for things that are often private, such as envelopes, cards and phones.

**Problems found while testing**

- Two words of a title, printed on different heights, were read as one wrong word. Now the finder
  looks at the picture in two sizes and keeps the better reading.
- A search always finds something: a coaster became a comic, and a box of cards a
  film with a similar name. The checks in `exact.py` now refuse these.

**Result:** both pictures of Ben's book give the right title and author. The other results are in
the guide.

Commits: `2c0217a`, `f945d9b`. Guide: [docs/reading.md](docs/reading.md)

## 22. Similar photos in the description (1:42 PM)

Ben asked for a search for similar examples that also tells what the object is, without the
internet. It became a part of "Describe the object".

- `models/photo_store/` holds 15,473 photos of 113 kinds of things from Open Images, with the name
  that people gave them. It is not in git. `scripts/build_photo_store.py` makes it.
- `describe/object_search.py` finds the most similar photos, and lets them vote on the name.
- `reports/similar_objects.png` shows the five best photos after each description.
- "Search for similar examples" now gives the same full description.
- `object_names.txt` grew from 114 to 176 names.

**Result,** on 1,343 photos that are not in the store (`reports/photo_store.json`):

| | Without the photos | With the photos |
| --- | --- | --- |
| The first name is right | 79% | **85%** |
| It says "It looks like ..." | 72% of the time | 72% of the time |
| ... and is right then | 89% | **94%** |

These are clear photos with a known place of the object, so the webcam is harder. The photos only
vote about things they show. Without that rule, things without stored photos got worse.

Commit: `9ef4ac1`. Guide: [docs/descriptions.md](docs/descriptions.md)

## 23. From a brand to the product (2:01 PM)

Ben asked for more than the brand: the robot should know what type of item it is, search for that
product, and tell about it.

**Built**

- `src/shape_ai/lookup/product.py`: works out the type, first from the words on the package and then
  from what CLIP sees. It searches the catalog UPCitemdb for the brand and the type.
- `src/shape_ai/lookup/product_types.txt`: words on packages, such as "tissues" or "ketchup". New words
  can be added without training.
- `src/shape_ai/reading/round_text.py`: reads words that run around a circle. In Ben's first test on
  the Mac, the name of a brewery on a round coaster was missed. Now it is read in all three pictures
  of that coaster, and the brewery is found on Wikipedia.
- Very small print, such as a sticker on fruit, no longer counts as the name of a thing.

**Decided by Claude:** UPCitemdb, because it needs no account. It allows 20 searches a day. If it can't
see which model it is, the robot says so.

**Checked:** the type and the brand on webcam pictures, and the catalog search with made-up answers. The real
catalog has not been tried yet: its free searches for Claude's shared internet address were used up.

Commits: `6943394`, `aebceeb`, `6cfbf64`. Guide: [docs/reading.md](docs/reading.md)

## 24. Companies and products without a daily limit (2:17 PM)

In Ben's next test, the robot read only a part of the name of a small brewery, and did not find it.
Wikipedia has no article about that brewery. Ben also asked for a way that works without UPCitemdb.

**Built**

- `src/shape_ai/lookup/company.py`: finds companies that are too small for Wikipedia in Open Brewery DB
  and OpenStreetMap. A missing piece of "Brewing" is no longer a problem.
- `src/shape_ai/lookup/product.py`: asks Open Food Facts and Open Products Facts first. UPCitemdb is
  asked only if those know nothing. Without any answer, you still hear the type and the brand.

**Checked:** on the live websites. The brewery is found in all three pictures of that coaster, and
nothing got worse on the earlier pictures. The open catalogs knew two of three well-known brands.
They know mostly food and household things, and little about electronics.

Commits: `1a20997`, `b052b25`.

## 25. Recognizing logos (2:40 PM)

Ben asked if the robot can recognize a logo and tell about the brand or the company.

**Built**

- `src/shape_ai/logo/finder.py`: CLIP looks at the object and at 13 pieces of it, and compares them
  with 183 brands and with ordinary things. No training, no new download, and no picture goes online.
- `src/shape_ai/logo/brand_names.txt`: the brands, with their Wikipedia articles. All were looked up once.
- `src/shape_ai/lookup/answers.py`: if the printed words did not help, "Tell me more about it" uses the
  logo. "What is this?" mentions the logo too.

**Checked** on 310 photos with a known brand: 155 right, 14 with another brand (at least four of
those were a second brand in the picture), 141 without an answer. On 159 photos of ordinary things,
no brand was named.

**Decided by Claude:** it only names a brand when it is 80% sure, or 90% if there are words on the object.

Commits: `33f6692`, `03ff966`. Guide: [docs/logos.md](docs/logos.md)

## 26. Second training: held things, prints and long shapes (3:04 PM)

Ben's first test asked for more training. Two of our own networks were trained further.

**The sentence writer** (`models/writer.pt`, 44 minutes). It had learned from everyday photos, and
few of them look like a webcam picture. The new lessons:

- 16,000 practice pictures (`scripts/prepare_lessons.py`): things from COCO photos, glued into a
  hand in front of a face, some with a print. We make the picture, so we know the true sentence.
- 15,473 photos of named things from Open Images, many of them held by a person.
- 7,900 COCO photos where people wrote that somebody holds something, and 24,000 others in each
  round, so that it does not forget them.

| | Before | Now |
| --- | --- | --- |
| 300 new photos of held things: the sentence names the thing | 51% | **85%** |
| 300 everyday COCO photos: important words that people used too | 66% | 64% |
| Ben's 43 held objects of December 27: true sentences, by Claude's own count | about 6 in 10 | 31 of 40 |

For 3 of the 43 no sentence passed the checks, so none was said. We looked at Ben's pictures while
building this, so new objects will probably score lower.

**What is printed on it** (`describe/prints.py`). The writer sees that there is a print, and CLIP
chooses what it shows from a list. On the old picture of Ben's cup, the caption now names the print
correctly.

**Wrong colors** are now left out of a sentence. Before, the whole sentence was thrown away.

**The outline judge** (`models/outline_finder.pt`) learned long things with round ends. Both
pictures of Ben's remote were "not sure", and are now "rectangle" with 91% and 84%. The other
scores stayed about the same: [docs/outline_finder.md](docs/outline_finder.md).

Commits: `ed73985`, `fd4556b`, `19a9033`.

## 27. Faded print and short brewery names (3:13 PM)

Ben tested four pictures of three coasters. One worked. The program missed or cut off faded letters on
wood with the light behind it, and did not look for a brewery when only its own name could be read.

- `src/shape_ai/reading/text_reader.py`: also looks at a version with more contrast. If a word is read
  once completely and once in part, the complete word wins.
- `src/shape_ai/lookup/company.py`: on a coaster, the own name of a brewery is enough.
- `src/shape_ai/lookup/exact.py`: if Wikipedia is too busy, it still asks the lists of companies.

**Checked:** all four pictures now lead to the right brewery. On earlier webcam pictures, several
more names are read completely, and one badge is read worse. Reading takes about a second longer.

**Logos:** Ben decided not to build a larger search for logos.

Commits: `e590967`, `21f559c`.

## 28. What a book is about (3:30 PM)

Ben's test with three books: two were found, but only with their year. The third was not found,
because a part of its title could not be read.

- `src/shape_ai/lookup/book_story.py`: gets a short description from Apple Books, Open Library or the
  Internet Archive. If there is none, the robot says so and names the subjects of the book.
- `src/shape_ai/lookup/exact.py`: with the author on the cover, a part of the title is enough. Praise on
  the cover is ignored. If Open Library finds nothing, Apple Books is asked.

**Checked** on the live websites with the words that the robot had read: all three books are found and
get a description, and so do two earlier ones.

Commits: `9e13dec`, `844b12b`.

## 29. Spell checking, useless print and more companies (4:05 PM)

Ben tested three things from companies and four more books. The robot told nothing about the
companies, and missed large words on three books. Ben asked for spell checking, and to ignore
useless print.

- `src/shape_ai/lookup/spelling.py`: if nothing is found, it searches again and allows one wrong letter
  per word. A correction counts only if it gives a name that exists and passes all checks.
- `src/shape_ai/reading/clutter.py`: ignores formulas, codes and phrases such as "Scan me".
- `src/shape_ai/reading/text_reader.py`: huge letters were thrown away if small print was close to them.
- `src/shape_ai/reading/object_text.py`: words were lost if the outline missed a corner of a book.
- `src/shape_ai/lookup/exact.py`: an author's name is no longer confused with an ordinary word. If several
  books have the title and no author can be read, it says so. Names of companies and
  short names of organizations are found between other print.
  Of a business card, only the name of the company is looked up.
- `src/shape_ai/lookup/company.py`, `website.py`: the address of a small company, and what its website says.

**Checked** on the live websites: all five new book pictures give the right book, and all three
company things are found. These pictures were used while building it. The same check on
83 older pictures from the webcam changed the main words on 5: four are better. On one game disc, the
name of the console is no longer read.

Commits: `2562a39`, `6ab973b`.

## 30. Background sounds, and questions in your own words (4:20 PM)

Ben asked for two things: ignore background sounds, and understand questions when the words are not
exact. In a test, "Tell me something about this" had given the description four times, and not the
facts. Ben also wants other people to be able to ask.

- `src/shape_ai/speech/voice.py`: a small ready-made network, Silero VAD, tells a voice from noise. The
  voice in front counts first, whoever it is.
- `src/shape_ai/speech/understander.py`: our own network, which works out what a question means. It asks
  back when it is not sure, and knows when talk is not meant for the robot.
- `src/shape_ai/speech/wordings/`: the sentences for training, and 102 others for the test.
- `scripts/train_understander.py`: trains and tests it in about half a minute.
- `src/shape_ai/speech/questions.py`: picks the sentence for the robot. If there is none, it listens on.
- `requirements.txt`, changed: added pysilero-vad.

**Result for the wording:** 91 of 102 new wordings right, 9 asked back, 2 wrong. The rules from before: 52
right and 50 wrong. Claude wrote both the training and the test sentences.

**Result for the sound,** with computer voices: next to a running tap 12 of 20 questions understood, before
1. A very soft voice 16, before 0. **Not better:** a television about half as loud as the voice, 7 of 20.

**Not tested yet:** real people in a real room.

Commits: `9b23bdf`, `9a4148e`. Guides: [docs/understanding.md](docs/understanding.md), [docs/speech.md](docs/speech.md)

## 31. Brands in smaller print, and drinks (4:23 PM)

Ben showed a bottle. The robot read the brand, but looked up only the six largest lines, and the brand
was printed smaller than the type of drink.

- `src/shape_ai/lookup/exact.py`: if nothing is found, up to 12 large lines are tried as names.
- `src/shape_ai/lookup/style.py` (new): tells about the style on the label, also without a brand.
- `src/shape_ai/lookup/product_types.txt`: wines, spirits, olive oil and more.
- `src/shape_ai/lookup/product.py`: refuses a product with another age than the label says.

**Checked** on the live websites with both pictures: the brand, the type of drink and the style are found.

Commits: `a1114d0`, `39998c7`.

## 32. Books that are hard to read (6:06 PM)

Ben showed three new books, in four pictures. One was right, but with the story of its film. One
picture became a film with a similar name, and two were not recognized. Ben asked for more training.

**First we measured.** 168 photos of books from Open Images, with titles that Claude wrote down by eye.
Half of them (84) were for finding the problems, and half were kept apart for the final score.

**What was wrong, and it was not a lack of training:**

- The outline often held only a part of the cover, so the rest was thrown away. This was the main cause.
- One wrong letter in a few words was enough to find nothing.
- Films, companies and logos could win, although the thing was clearly a book.

**What changed:**

- `src/shape_ai/reading/object_text.py`: lines just outside of the outline count too.
- `src/shape_ai/reading/text_reader.py`: two more looks for letters that are as dark as the cover. Every line
  also remembers what the other looks read.
- `src/shape_ai/lookup/unsure_book.py` (new): finds a book if most of the words are nearly right.
- `src/shape_ai/lookup/exact.py`, `answers.py`: no film, company or logo for a book.
- `src/shape_ai/reading/clutter.py`: "From the author of ..." is the title of another book.
- `src/shape_ai/lookup/book_story.py`: skips the sentences about the film.

**Result on the 84 photos that were kept apart,** asking only Open Library:

| | Right book | Wrong book | Only the title, or nothing |
| --- | --- | --- | --- |
| Before | 35 | 6 | 43 |
| Now | 52 | 5 | 27 |

The words of the titles were read in 89% of the cases, before in 83% (on the other half). After this score, a few more
rules were improved with the help of these photos. They give 56 right and 4 wrong now, but that is no longer a fair test.

**Ben's four pictures** on the live websites: three are right. In the fourth, only two words can be read, so
the robot asks to hold the book closer.

**Why no training?** The network that reads is ready-made and learned from millions of examples. Training
the outline finder again could win at most the 4% of words that it still hides.

Commits: `eaab7a9`, `d2baa88`.

## 33. Titles without a readable author (6:40 PM)

Ben tested seven new pictures of four books. Two books were right, and two were read well but not found.

- A title was read as one word, such as "Theroadto". `unsure_book.py` now also splits off small words.
- Neither cover shows the author in large print. Now a complete title is enough if it has a rare word,
  such as the name of a place, or if only one book in the catalog has all the words that were asked for.
- A book about the author, such as "Jo Reed" for a cover with "by Jo Reed", is refused.
- `src/shape_ai/lookup/wikipedia.py`: asks a second time before it says that the internet may be off.

**Checked:** all seven pictures give the right book on the live websites, in Claude's cloud computer. The
84 photos of part 32 give 58 right. They were used while building, so this is not a fair test.

Commits: `105f21c`, `b52fd01`, `5595afa`.

# Where we stopped

**Scores of the current version** on pictures it did not train on:

| Test pictures | Right | Wrong name | Not sure, but should have known |
| --- | --- | --- | --- |
| Clean drawn shapes (240) | 240 | 0 | 0 |
| Outlined and unknown shapes (510) | 493 | 17 | 0 |
| FlatShapeNet drawings (280) | 267 | 8 | 5 |
| Drawn busy rooms (475) | 424 | 35 | 16 |
| Made pictures of held objects (318) | 266 | 8 | 44 |
| Photos of real objects (173) | 130 | 26 | 17 |
| Ben's phone photos (11) | 10 | 1 | 0 |

Ben's phone photos helped us choose what to fix, so new photos will probably score lower.

**Scores of the newer parts:**

| Part | Test | Result |
| --- | --- | --- |
| Sentence writer | 300 new photos of held things | The sentence names the thing in 85% |
| Name of the object | 1,343 photos | The first name is right for 85% |
| Books | 84 photos of books, kept apart | 52 right, 5 wrong, 27 without a clear answer |
| Logos | 310 photos with a known brand | 155 right, 14 with another brand, 141 without an answer |
| Questions in your own words | 102 new wordings | 91 right, 2 wrong, 9 asked back |
| Questions next to a running tap | 20 questions from a computer voice | 12 understood |
| Questions next to a television | 20 questions from a computer voice | 7 understood |

The book score is from part 32. Part 33 has no fair score yet.

**Worked for Ben on the Mac:** typed questions, spoken answers, the microphone, and looking up some
books and coasters. **Not reported yet:** questions with background sounds, the captions after the
second training, logos, and the book search from part 33.

**Automatic tests:** all 519 pass on Claude's Linux computer. The full set has not been confirmed
on the Mac.

**On GitHub:** Ben pushes the commits. On December 28 that was at 12:09 PM, 4:42 PM and 6:13 PM, the
last time up to `d2baa88`. `git status` shows if something is not on GitHub yet. The trained
models, personal photos, webcam pictures and other people's photos stay out of git on purpose.
