# Finding similar shapes

Give the program a picture and it answers two separate questions:

- **Which shape is it?** The CNN decides, exactly as before.
- **Which stored pictures look most like it?** The vector search finds five examples.

The search never changes the CNN's answer. This covers step 06 of the plan.

![A square and the five most similar stored pictures](../reports/search/example_square.png)

The first picture is the question. The matches have other colors and places in the image,
and most are only outlines, but all are squares, tilted about the same way.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pip install -r requirements.txt       # once
python -m pytest tests/test_search.py           # checks
python scripts/generate_dataset.py              # only if data/shapes is missing
python scripts/generate_extra_images.py         # only if data/extra is missing
python scripts/generate_scenes.py               # only if data/scenes is missing
python scripts/build_vector_store.py            # a few seconds
python scripts/find_similar.py data/shapes/test/square/square_0341.png
python scripts/evaluate_search.py               # the scores below
```

`find_similar.py` saves its picture as `reports/similar.png`. Build the store again each
time you train a new model. If you forget, the program tells you.

### On a Mac, the search uses NumPy instead of FAISS

FAISS and PyTorch each bring their own copy of OpenMP, a library for using several
processor cores. On a Mac the two copies clash, and Python stops with `OMP: Error #15`. We
saw this happen. So on a Mac the program never loads FAISS and searches with NumPy.

You lose nothing: both compare with every stored picture and find the same matches, and with
4,950 pictures both are fast. The choice is made in one place, `ENGINES` in `store.py`.

The error text suggests setting `KMP_DUPLICATE_LIB_OK`. Do not: it can give wrong results.

## Ideas to learn here

**Embedding.** Just before its final layer, the CNN has turned the picture into 256
numbers. Training pushed pictures of the same shape toward similar numbers, because that
makes the final layer's job easy. We take those numbers as a description of the picture.

**Cosine similarity.** Think of the 256 numbers as an arrow. Two arrows that point the same
way have similarity 1; at a right angle it is 0. We first scale every arrow to length 1
(*normalizing*), so only the direction counts.

**A similarity is not a probability.** Two stored pictures with *different* labels already
score about 0.56 on average, and two with the same label about 0.86. So 0.70 does not mean
"70% alike". Use the numbers to rank matches.

**Nearest-neighbor search.** Compare the new arrow with every stored one and keep the
closest five. That is all. `store.py` has a three-line NumPy version you can read.

**Metadata.** FAISS only knows numbers and answers "row 812". We keep a list in the same
order that says which picture and label row 812 is.

**Index.** The structure that FAISS searches. Ours, `IndexFlatIP`, compares with everything,
so it is exact. Other kinds skip most comparisons, which only pays off with far more images.

**Only training images are stored.** If test images were in the store, the search would find
the very picture we ask about, and the score would mean nothing.

## Why FAISS and not Chroma

| | FAISS | Chroma |
| --- | --- | --- |
| What it is | A search library | A complete database |
| Metadata | We keep it ourselves (one list) | Built in |
| Other packages it asks for | 2 | about 30 |

FAISS keeps the idea visible, and 4,950 pictures do not need a complete database. In fact
NumPy alone is fast enough, and on a Mac we use only that. FAISS is here to learn the
tool, and for when the collection grows. All of it sits behind `EmbeddingStore`, so it can be replaced later.

## Results

Unseen test images, five examples each. "Right label" is the share of retrieved examples
that have the true label of the picture we asked about.

| Test images | Right label, embedding | Right label, raw pixels | Examples support the CNN |
| --- | --- | --- | --- |
| Clean (240) | **100%** | 27% | 100% |
| Half in shadow (240) | **98%** | 22% | 98% |
| Very strong noise (240) | **98%** | 28% | 100% |
| Outlined and unknown shapes (510) | **95%** | 22% | 99% |
| Drawn busy room (460) | **91%** | 22% | 98% |

*Raw pixels* means comparing the gray pictures directly, without the CNN. That is close to
guessing: a circle on the left and a circle on the right share few pixels. The embedding is
what makes the search work.

"Support" means that more than half of the examples have the CNN's most likely label.

### What the search cannot do: catch the CNN's mistakes

![A trapezoid that the CNN calls a triangle, with five triangles](../reports/search/example_trapezoid.png)

The CNN calls this trapezoid a triangle, and all five examples are triangles. On the test
images it confidently named a wrong shape 23 times. The examples raised a doubt **0 times**.

The reason: the search uses the CNN's own 256 numbers. If the CNN sees a triangle, its
numbers say triangle, and the search finds triangles. It shows *what the picture looks like
to the CNN*. It is not a second opinion, so "the examples support it" must never be
used as a reason to trust an answer more.

A real second opinion needs numbers from a different model. The plan suggests comparing
with CLIP or ViT later.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/search/embeddings.py` | Turns images into embeddings of length 1 |
| `src/shape_ai/search/store.py` | The vector database: search, save, load |
| `src/shape_ai/search/evidence.py` | Puts the CNN's answer beside the examples |
| `src/shape_ai/search/plots.py` | Draws the picture with the matches |
| `scripts/build_vector_store.py` | Embeds and stores the 4,950 training images, and your photos if there are any |
| `scripts/find_similar.py` | Answers both questions for one picture |
| `scripts/evaluate_search.py` | Measures the search |
| `tests/test_search.py` | Automatic checks |

The store is in `models/vector_store/`: `vectors.npy` has the numbers, `examples.json` the
metadata. It is about 6 MB, and not in git because you can build it again. Where FAISS is
used, it builds its index from these when the program starts.

## Try it yourself

- Ask about a shape the CNN never trained on, such as
  `data/extra/test/unknown/heart_0000.png`. Which stored shapes does it find similar?
- Add `--count 20`. When does the similarity drop, and does another shape appear?
- Draw a shape on paper, photograph it and try it. The CNN has only seen drawn pictures until you
  add your own photos, so this is a hard test.
