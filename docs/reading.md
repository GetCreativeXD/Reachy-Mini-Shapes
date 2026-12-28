# Which one is it? Reading the words on an object

Hold up anything with writing on it: a book, a game, a box, a bottle.

- **"What is this?"** or **"Describe the object"** starts with the words: *On it I read: "Jane Austen
  Pride and Prejudice".* This works without the internet.
- **"Tell me more about it"** uses those words to find exactly this book, game or product, and tells
  you about it: *This is the book "Pride and Prejudice" by Jane Austen. Wikipedia says: ...*

- **For a brand**, it works out which product you are holding: *This looks like tissues from (the
  brand). A product catalog calls it: ...*

## Run it

```bash
python -m pytest tests/test_reading.py       # checks, without the internet
python scripts/talk.py --webcam --listen     # then hold up a book and ask
```

The first start downloads two reading networks (27 MB) to `models/reader`.

**For the best result:** hold the front toward the camera, close enough that the title is large, and
keep it still. Tilted is fine. Shiny covers are easier to read when no lamp is reflected in them.

## How it fits together

```text
picture --> locate the object --> find lines and circles of text --> read    on your computer
                                                              |
                                          the largest lines: usually the name
                                                              |  internet, only "Tell me more"
                                          a book: Open Library     anything else: Wikipedia
                                                              |
                                          does the result really match the object?
                                             yes: "This is ..."    no: "I could not find out ..."
```

## What leaves your computer

"What is this?" sends nothing. "Tell me more about it" sends at most six lines of the largest print
to Open Library (books) and Wikipedia. It never sends a picture or the small print. It sends no
words at all when the object looks like an envelope, a card, a passport, a sheet of paper, a photo,
a badge, a wallet, a calendar, a phone or a computer. Lines with an email address, a web address or
more than six digits are left out as well. The naming can be wrong, so don't ask "Tell me more" about
something with private words in large print.

If only a brand is found, the brand and the type, such as "(brand) tissues", also go to UPCitemdb, a
free catalog of products in shops.

## From a brand to a product

A brand makes many things. Two clues tell which type of thing you hold:

1. **The words on the package.** "95 count tissues" says it better than the look of the box. The words
   the robot knows are in `product_types.txt`. You can teach it more by adding a line, for example
   `dog treats = dog treats`. That needs no training.
2. **What CLIP sees**, but only if it is at least 55% sure. You can teach it more things in
   `src/shape_ai/describe/object_names.txt`.

Then the program asks the catalog, and keeps only products of that brand and that type. It says "A
product catalog calls it" only if two more words match, such as "ultra" and "soft". Otherwise it says
that it can't see which model it is, and names one that fits.

The catalog allows 20 searches a day without an account. After that, or without an answer, you hear
the type and the brand, and what Wikipedia says about the brand.

## Ideas to learn here

**OCR** (optical character recognition) means turning a picture of text into text. It takes two
networks. The first gives every pixel a number for "this is text". We draw a tilted box around each
group of such pixels and turn it straight. The second network reads that strip from left to right.

**Words around a circle.** The networks read straight lines only, but the name on a coaster often runs
around a circle. We guess 3,000 circles, each through three random text pixels, and keep those that
many other text pixels lie on (this is called RANSAC). Then we unroll the best ones, like peeling
the label off a jar, and read them as straight lines. This takes about a second longer.

**CTC.** The second network looks at thin slices, and a wide letter fills several. So it writes
something like `HH-EE-L-L-OO`. We merge repeats and drop the dashes: `HELLO`. The dash between the
two L's is what keeps both of them.

**Ready-made networks.** We did not train these. They are PP-OCRv6 from the free project PaddleOCR
(license Apache 2.0), and OpenCV runs them. Reading needs millions of examples to learn. Your own
networks still decide the shape and write the caption.

**Search, then check.** A search engine always finds something. So the program checks: is the title
of the article printed on the object? Is the author on the cover too? A coaster that carries
the title of a song must not become that song. A wrong book would sound just as convincing as the right one, so
"I could not find out which one it is" is the better answer.

## Checked

On webcam pictures of 13 different things with writing, "Tell me more" found the exact book or game
for 5 and the brand for 7. For the last one, a film, it said that it could not find out: the reader had
missed a space in the title. No wrong name was left. For other things with writing, such as some
coasters and labels, it finds nothing. These pictures were used while building it, so new objects will
probably score lower. The product catalog has only been tested with made-up answers so far.

## Limits

- It reads Latin letters only. Fancy lettering often fails, and so do words on a circle if part of the
  circle is covered or if there is only one short word.
- A book that is in neither catalog, or whose author's name can't be read, stays "a book".
- If neither the words nor the look give the type, it only says "The name on it is" and the brand.
- Very small print, compared with the object, is ignored: a sticker on a banana does not name it.
- The product catalog is made for shops. It misses products, and its descriptions can be advertising.
- Facts are looked up, never made up, but they are only as good as Wikipedia and Open Library.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/reading/model_files.py` | Downloads the two networks and checks the file |
| `src/shape_ai/reading/text_reader.py` | Finds lines of text and reads them |
| `src/shape_ai/reading/round_text.py` | Finds and unrolls words around a circle |
| `src/shape_ai/reading/object_text.py` | Keeps the words on the object, and picks the largest |
| `src/shape_ai/lookup/exact.py` | Finds the exact thing, and checks that it matches |
| `src/shape_ai/lookup/product.py` | Finds the product of a brand |
| `src/shape_ai/lookup/product_types.txt` | Words on packages, and the type they mean |
| `src/shape_ai/lookup/open_library.py` | Asks the catalog of books |
| `tests/test_reading.py` | Automatic checks |
