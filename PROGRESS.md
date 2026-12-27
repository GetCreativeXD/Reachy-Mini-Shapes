# Progress

What we have built so far, newest day first. What is left is in [TODO.md](TODO.md).

## December 26, 2026

**In one day the project went from a plan to a program that names shapes from a live webcam.**
Steps 00 to 07 of the plan are built. Speech (step 08) and the robot (step 09) are not
started.

At the end of the day, Ben tried the newest model on a few nearby objects with the webcam. It
seemed to work, but three pictures are too few to count as a score.

### Where the model stands

These are the scores of the current model on pictures it did not train on.

| Test pictures | Right | Wrong shape named |
| --- | --- | --- |
| Clean drawn shapes | 240 of 240 | 0 |
| Photos of real objects | 116 of 175 | 24 |
| Ben's phone photos | 10 of 11 | 1 |
| Ben's webcam pictures | 21 of 25 | not recorded |

In the remaining cases the program said "I'm not sure" when it should have named a shape. The
last two rows look better than they should, because we used some of those pictures to find and
fix problems. More scores are in [docs/cnn.md](docs/cnn.md).

### What we did, in order

Times are Pacific and show when each part was saved in git.

**1. Project setup, step 00 (11:18 AM).** Folders, a list of packages, a README, and a script
that checks the installation.

**2. Dataset, steps 01 and 02 (11:19 AM).** A generator that draws 1,600 labeled pictures, 400
per shape, split into training, validation and test. The same seed gives the same pictures.
Guide: [docs/dataset.md](docs/dataset.md).

**3. One way to load pictures (11:22 AM).** Files and the webcam work through the same
interface. The robot camera has a placeholder there, so it can be added later without changing
the model. Guide: [docs/image_sources.md](docs/image_sources.md).

**4. OpenCV baseline, step 03 (11:23 AM).** Hand-written rules that count corners, as a score
for the model to beat. They got 100% on clean pictures, but 70% with a shadow and 0% on
cluttered backgrounds. Guide: [docs/opencv_baseline.md](docs/opencv_baseline.md).

**5. First PyTorch model, steps 04 and 05 (11:37 AM).** A small network trained from zero. The
first try learned nothing, because random colors hid the outlines. Turning the pictures gray
inside the network fixed that, and it reached 98.3% on clean test pictures.

**6. Shadows, noise and unknown shapes (12:15 PM).** The first model could call a pentagon a
square with full confidence. We trained it on harder pictures and gave it a fifth answer,
"unknown". It now says "I'm not sure" when unknown wins or no answer reaches 80%.

**7. Similar picture search, step 06 (12:31 PM).** The program shows the five stored pictures
that look most like yours. The model still decides the shape. The FAISS library crashed on the
Mac together with PyTorch, so the search uses NumPy there, with the same results. Guide:
[docs/vector_search.md](docs/vector_search.md).

**8. One program for everything, step 07 (1:05 PM).** `scripts/run_app.py` takes a picture and
gives the shape, the confidence, similar pictures and a sentence such as "I see a triangle."
Guide: [docs/app.md](docs/app.md).

**9. Training for real photos (1:39 PM and 6:59 PM).** The model got only 1 of Ben's first 8
photos right, so we added:

- 4,530 drawn pictures of shapes in busy rooms
- 1,605 wobbly drawings made with the FlatShapeNet program
- 19 of Ben's photos for training, with 11 others kept for testing
- larger input pictures, and closer looks when the model is unsure

On the 11 test photos it went from 2 right to 8. Guide:
[docs/webcam_photos.md](docs/webcam_photos.md).

**10. Live webcam window and drawing search (7:08 PM to 7:37 PM).** Webcam tests showed two
problems, and both are fixed:

- Drawings that were small or off to one side were missed. The program now searches the whole
  picture for a pen drawing.
- Drawings on the page behind showed through the paper. The program now makes a clean copy
  without the faint lines, and the model judges that copy.

Ben then tested 13 new drawings, and **12 were right**. The missed square was drawn as a
flattened diamond, and the program said "I'm not sure".

**11. Photos of real objects (8:22 PM to 9:58 PM).** Ben wanted the robot to name objects by
their shape too. Openverse stopped us at its daily limit, so most photos came from Open Images.
Claude checked over 2,000 photos and kept 784: 515 for training, 94 for validation and 175 for
testing. The retrained model went from 66 to 116 right out of 175. Guide:
[docs/object_photos.md](docs/object_photos.md).

The new model also has a cost. On moved or shrunken copies of Ben's test photos, it names 8 of
55 wrongly, up from 3.

### What is on the Mac now

- The newest code and model
- All 784 object photos
- The similar picture search, rebuilt for the new model at 10:00 PM

All 216 automatic tests pass on Claude's Linux computer. The full set has not been confirmed on
the Mac yet.

### Decisions we made

- The PyTorch model always decides the shape. The similar pictures never change its answer.
- Real objects are named by their shape, as well as drawings and pictures of shapes.
- If something is drawn on a page, the drawing is the answer and not the page.
- Personal photos, webcam pictures and other people's photos stay out of git.
