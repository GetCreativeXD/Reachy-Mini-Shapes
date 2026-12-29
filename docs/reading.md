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
python -m pytest tests/test_reading.py tests/test_find_names.py    # checks, without the internet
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

"What is this?" sends nothing. "Tell me more about it" sends the six lines of the largest print to
Open Library (books) and Wikipedia. If they name nothing, up to 12 large lines go to Wikipedia. It never sends a picture or the small print. It sends no
words at all when the object looks like an envelope, a card, a passport, a sheet of paper, a photo,
a wallet, a calendar, a phone or a computer. Lines with a street, an email address, a web address or
more than six digits are left out as well. Of a business card or a badge, it sends only lines such as
"Acme Brewing", with a name and a word for a company, and never the line with a person's name. The naming can be wrong, so don't ask "Tell me more" about
something with private words in large print.

More things can go out, never a picture:

- If a book is found, its title and author go to Apple Books, and to the Internet Archive if needed.
- If Wikipedia does not know the name, and a word such as "Brewing" or "Cafe" is on the object, the
  same words go to Open Brewery DB and OpenStreetMap.
- If nothing is found, some words are sent once more with other spellings.
- If a small company has a website, the program opens its first page. As with every website you visit,
  the company can see the internet address of your home.
- If a brand is found, the brand and the type, such as "(brand) tissues", go to Open Food Facts and
  Open Products Facts, and to UPCitemdb if those know nothing.

## What a book is about

Open Library finds out which book it is. Often it has no description, so `book_story.py` asks for one:

| Source | What it has |
| --- | --- |
| Apple Books | The text of the publisher, for most books that are sold today |
| Open Library | A description of some books |
| Internet Archive | Descriptions by libraries, also of older books |
| Wikipedia | Articles about famous books |

It takes the first description of a book with the same title and the same author. If nobody has one,
the robot says: *I found no description of what it is about*, and names the subjects of the book. It
never makes up a story. The text of a publisher is advertising, so it praises the book.

**A part of the title is enough if the author is on the cover too.** Of several books by that author, the
one that explains the most words on the cover wins. "Harvest" also fits a cover with "Road" and
"Harvest", but "Long Road to Harvest" explains both words. Praise, such as "New York Times
bestselling author", does not count.

**If only the title fits,** the robot does not choose a book. Several books can be called "Basic
Cooking", so it names their authors and says that it doesn't know which one you hold. A title of five
words or more is on one book only, so that is enough. If only the author can be read, it tells about
the author and asks you to hold the book closer.

**A book never becomes its film.** If the thing is probably a book, an article about a film, a game
or a company with the same name does not count, and neither does a logo. Many publishers start their
text with the film. `book_story.py` skips those sentences, or takes another edition or source.

## A book with words that are hard to read

Fancy letters give readings such as "Silwer Riwer of Harwest". No website knows a book with that name.
But most of the words are nearly right, and `unsure_book.py` makes use of that:

1. Collect every reading of every large line. The program looks at a cover several times, and
   sometimes only one of the looks reads a word well.
2. Ask Open Library for the largest words that are real words, up to three. If no book fits, ask for
   books with any two neighbors of the words. Now a word that was hard to read may have one wrong letter.
3. Accept a book only if at least 80% of the letters of its title are on the cover. The author has
   to be there too, or at least three longer words of the title. A complete title with a rare word,
   such as "The Road to Acmeville", is also enough. So is a title in large print if the catalog has
   only one book with all these words.

Then the robot says: *The words are hard to read, but I think I know it.* At most six words are sent.
The second search is slow. It often takes five to ten seconds, and sometimes the website gives up.

## Spell checking

The reader sometimes mixes up letters that look alike, such as "Cioud" and "Cloud". A normal spell
checker would compare with a dictionary. But names of companies are often not in a dictionary, and
would be "corrected" to an ordinary word. So `spelling.py` works the other way around:

1. First, search with the words as they were read.
2. Only if nothing is found, search once more. Now one letter may be wrong in every word with five
   letters or more. For breweries, it also tries letters that look alike: l and i, rn and m, 0 and o.
3. Accept another spelling only if it is the name of something that exists, and if that name passes
   the same checks as always. Then the robot says: *I think I misread a letter.*

These are rules, not a trained network, so you can read and change them.

## Ignoring useless print

`clutter.py` leaves out what does not name a thing: formulas, rows of 0 and 1, phrases such as "Scan
me" or "Made in ...", and codes if there are three or more of them. A single code stays, because it can
be a name, such as "PS3". On a thing with 20 lines or more, short pieces must be read with more
certainty. Print next to the object, in the rest of the picture, never counted.

## Companies

For a company, the robot says what the source knows: for a well-known one, three sentences from
Wikipedia; for a small brewery, its address and what the company says about itself on its website.
Many websites carry a short description for search engines, and `website.py` reads only that.

If a search with all words finds nothing, each line is tried alone as the title of an article about a
company. So a name is also found between many other words. This also uses smaller print, because on a
bottle the brand is often smaller than the type of drink.

Clubs and organizations often print only their short name. "YMCA" is accepted if an article has a title
with those first letters: Young Men's Christian Association.

## From a brand to a product

A brand makes many things. Two clues tell which type of thing you hold:

1. **The words on the package.** "95 count tissues" says it better than the look of the box. The words
   the robot knows are in `product_types.txt`. You can teach it more by adding a line, for example
   `dog treats = dog treats`. That needs no training.
2. **What CLIP sees**, but only if it is at least 55% sure. You can teach it more things in
   `src/shape_ai/describe/object_names.txt`.

**The style.** A label often says more than "tea" or "wine", such as "Earl Grey". `style.py` looks for
a Wikipedia article about that style, and tells about it, even if the brand is unknown.

Then the program asks the catalog, and keeps only products of that brand and that type. It says "A
product catalog calls it" only if two more words match, such as "ultra" and "soft". Otherwise it says
that it can't see which model it is, and names one that fits. A product with another age, such as
"12 years", is refused.

| Source | What it knows | Limit |
| --- | --- | --- |
| Wikipedia | Well-known brands | None that you will notice |
| Open Brewery DB | Breweries, most of them in the United States | None published |
| OpenStreetMap | Shops, cafes and restaurants | One search a second |
| Open Food Facts, Open Products Facts | Food, and things such as tissues | 10 searches a minute |
| UPCitemdb | Things in shops | 20 searches a day |

**None of them is needed.** If one does not answer, the program goes on with the next. If no catalog
knows the product, you still hear the type and the brand, and what is known about the brand.

Many companies share a name. So the own name must be printed completely, and also a word that says
that it is a company. "Acme ing Company" is good enough for "Acme Brewing Company"; "Acme" is not.
Coasters mostly come from breweries. So there "Acme" is enough, if nothing else is printed in large
letters and exactly one brewery has that name.

## Ideas to learn here

**OCR** (optical character recognition) means turning a picture of text into text. It takes two
networks. The first gives every pixel a number for "this is text". We draw a tilted box around each
group of such pixels and turn it straight. The second network reads that strip from left to right.

**Words around a circle.** The networks read straight lines only, but the name on a coaster often runs
around a circle. We guess 3,000 circles, each through three random text pixels, and keep those that
many other text pixels lie on (this is called RANSAC). Then we unroll the best ones, like peeling
the label off a jar, and read them as straight lines. This takes about a second longer.

**Faded print.** Brown letters on brown wood have little contrast. So the program also looks at a
second version of the picture. It keeps only the red light, in which wood is bright and ink stays
dark. It blurs the grain a little, and stretches the brightness from black to white.

**Letters as dark as the cover.** Pink letters on dark green are easy for us to see, but in a gray
picture both are the same gray. So the program looks twice more: once only at green against red, and
once only at blue against yellow.

**All of the cover.** The outline sometimes holds only a part of a book, for example the upper half of
a cover with two colors. So lines just outside of it count too, if they are close enough. This, not
the reading itself, was the main reason for missing words.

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

**Books:** of 84 photos of books from the internet, kept apart until the end, 52 gave the right book. The version
before found 35. Five gave a wrong book, before six. These photos are often harder than a webcam picture: old
books, many languages, and covers at a slant.

**Older checks.** Of the five pictures of Ben's last test, all five now give the right book. Before, large words were
missing in three of them. Of three things from companies, all three are now found. An earlier check:
on webcam pictures of 14 different things with writing, "Tell me more" found the exact book or game
for 5 and the brand for 8. For the last one, a film, it said that it could not find out: the reader had
missed a space in the title. No wrong name was left. For other things with writing, such as some
coasters and labels, it finds nothing. These pictures were used while building it, so new objects will
probably score lower. The two open catalogs were tried with
three well-known brands and found two of them. UPCitemdb has only been tested with made-up answers.

## Limits

- It reads Latin letters only. Fancy lettering often fails, and so do words on a circle if part of the
  circle is covered or if there is only one short word.
- A book that is in neither catalog, or whose author's name can't be read, stays "a book".
- If neither the words nor the look give the type, it only says "The name on it is" and the brand.
- Very small print, compared with the object, is ignored: a sticker on a banana does not name it.
- The product catalogs miss many things, above all electronics. Volunteers fill the open ones, so a name
  can be in another language. Open Food Facts sometimes refuses searches without an account.
- OpenStreetMap needs every word to be read right. For a chain, it names just one of the places.
- Facts are looked up, never made up, but they are only as good as their sources.
- Apple allows about 20 questions a minute.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/reading/model_files.py` | Downloads the two networks and checks the file |
| `src/shape_ai/reading/text_reader.py` | Finds lines of text and reads them |
| `src/shape_ai/reading/round_text.py` | Finds and unrolls words around a circle |
| `src/shape_ai/reading/object_text.py` | Keeps the words on the object, and picks the largest |
| `src/shape_ai/reading/clutter.py` | Leaves out formulas, codes and phrases |
| `src/shape_ai/lookup/exact.py` | Finds the exact thing, and checks that it matches |
| `src/shape_ai/lookup/product.py` | Finds the product of a brand |
| `src/shape_ai/lookup/style.py` | Tells about the style of a tea, wine and so on |
| `src/shape_ai/lookup/company.py` | Finds companies that are too small for Wikipedia |
| `src/shape_ai/lookup/spelling.py` | Repairs reading mistakes |
| `src/shape_ai/lookup/website.py` | Reads what a company says about itself |
| `src/shape_ai/lookup/product_types.txt` | Words on packages, and the type they mean |
| `src/shape_ai/lookup/open_library.py` | Asks the catalog of books |
| `src/shape_ai/lookup/unsure_book.py` | Finds a book from words that are hard to read |
| `src/shape_ai/lookup/book_story.py` | Finds out what a book is about |
| `tests/test_reading.py`, `tests/test_find_names.py`, `tests/test_book_story.py`, `tests/test_unsure_book.py` | Automatic checks |
