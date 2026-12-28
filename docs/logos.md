# Which brand is it? Recognizing a logo

Many things have a logo but no readable name, such as a phone with an apple on the back. Hold it up
and ask:

- **"What is this?"** also says: *I think I see the logo of Starbucks.* This works without the internet.
- **"Tell me more about it"** also tells about the brand: *This looks like a mug with the logo of
  Starbucks. About the brand, Wikipedia says: ...*

```bash
python -m pytest tests/test_logo.py          # checks, without the internet
python scripts/talk.py --webcam --listen     # then hold up something with a logo
```

**For the best result:** hold the logo toward the camera, so that it is at least a third as wide as the
object, or bring it closer.

## Teach it a new brand

Open `src/shape_ai/logo/brand_names.txt` and add a line with the name. That needs no training. It works
only if the brand is so well known that CLIP has seen its logo. If the name also means something else,
add the title of the Wikipedia article: `Apple = Apple Inc.`

## How it fits together

```text
picture --> locate the object --> 14 pieces --> CLIP's eyes --> compare with 183 logos       on your
                                                                and with ordinary things     computer
                                                                      |
                                              surer than 80%?  no: say nothing about a logo
                                                                      | yes
                                              the name of the brand --> Wikipedia            internet
```

Printed words come first, because they say it best. The logo is used if the words did not lead to a
brand or a title.

**What leaves your computer:** only the name of the brand from our list, and its type, such as
"Starbucks mug", when you ask "Tell me more about it". The picture stays here. Websites that search
with a picture, such as Google Lens, would know more logos, but then your picture has to go out.

## Ideas to learn here

**Zero-shot recognition.** We never showed the program a logo. CLIP learned from 400 million pictures
with text, so it knows which picture fits the text "the Nike logo".

**An answer for "nothing".** If you may only choose between brands, a hand becomes the brand that looks
most like a hand. So ordinary things are in the list too, and win when there is no logo.

**The limit is a choice.** A lower limit names more logos, and more wrong ones:

| Surer than | Right brand | Another brand | No logo named |
| --- | --- | --- | --- |
| 50% | 189 | 29 | 92 |
| 70% | 174 | 17 | 119 |
| **80%** | **155** | **14** | **141** |
| 90% | 122 | 10 | 178 |

These are 310 photos of which people wrote that a certain brand is on them. They come from Open Images,
and are not in this project. In at least four of the 14 "wrong" ones, the program was right about
a second brand in the picture. In others, the logo is tiny. We chose the limit with these same photos,
so expect a little less on new ones.

On 159 photos of ordinary things, no brand was named at 80%. On webcam pictures, a few wrong brands
appeared on things with a lot of text: CLIP can read a little, and takes unknown words for a similar
name. So with words on the object, the limit is 90%. Then it named a brand in three pictures, and all three fit.

## Limits

- Only the brands in the list, and only well-known ones. A local shop needs its name printed.
- A tiny logo is missed. For example, it named none of six photos with Nike in them.
- A logo tells who made it or whose advertisement it is, not which model it is.
- It takes about a second longer to answer.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/logo/finder.py` | Cuts the pieces and compares them with the brands |
| `src/shape_ai/logo/brand_names.txt` | The brands. Add your own |
| `src/shape_ai/lookup/answers.py` | Puts the brand and the facts into sentences |
| `tests/test_logo.py` | Automatic checks |
