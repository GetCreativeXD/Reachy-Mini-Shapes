# Tell me more about it

Hold up an object and ask "Tell me more about it". If there is writing on it, the robot first tries
to find out exactly which one it is, such as which book. [reading.md](reading.md) explains that
part. A logo of a well-known brand helps too: [logos.md](logos.md). If it can't, it names the kind of object, looks that name up on Wikipedia, and says the first
two sentences. This page is about that.

## Run it

From the project folder, with the environment active (see the README):

```bash
python -m pytest tests/test_lookup.py             # checks, without the internet
python scripts/talk.py --webcam --listen          # then ask "Tell me more about it"
python scripts/talk.py --webcam --listen --offline   # never goes online
```

"Tell me more" and "Look it up online" work too. The terminal also shows a link to the article.

| What happens | What it says |
| --- | --- |
| It knows the object | "It looks like a mug. Wikipedia says: A mug is a type of cup, ..." |
| It is not sure what it is | "I'm not sure what this is, so I did not look it up. ..." |
| There is no article | "It looks like ... I found nothing about ... on Wikipedia." |
| No internet | "It looks like a mug. I could not reach Wikipedia. Is the internet on?" |
| Wikipedia is too busy | "... Wikipedia did not want to answer right now. Try again in a minute." |

## What leaves your computer

Only this question goes online, and only with the name of the object, such as "Mug", or with up to
six lines of the largest print on it ([reading.md](reading.md) has the exact rules). The picture,
your voice and your question stay on your computer. As with every website, Wikipedia sees the
internet address of your home connection. "Describe the object" and "Search for similar examples"
do not use the internet.

## How it fits together

```text
picture --> Describer.guess_names() --> "a mug" --> article_titles.txt --> "Mug"
            on your computer (CLIP)                                         |
                                                                            v  internet
Speaker <-- first two sentences <-- Wikipedia's article <------------- Wikipedia API
```

## Ideas to learn here

**API.** A website for people sends pages with pictures and buttons. An API gives programs the same
information as plain data. You can look at an answer yourself: open
[this address](https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&prop=extracts&exintro=1&explaintext=1&titles=Mug)
in your browser.

**JSON.** The format of that answer. Python turns it into dictionaries and lists.

**One word, many meanings.** A speaker can be a person or a box that makes sound. Wikipedia has a
page that only lists the meanings, and we skip those. `article_titles.txt` says which article we
mean. If you add an object to `object_names.txt`, you only need a line there when the robot tells
you about the wrong thing.

**A wrong name gives a wrong story.** Wikipedia cannot see your object. If CLIP calls a plate a
vinyl record, you hear true facts about the wrong thing. That is why the answer starts with "It
looks like", and why an unsure name is not looked up.

**Looking things up, not making them up.** A language model can invent facts. Here, every sentence
after "Wikipedia says" was copied from an article, only without the text in brackets.

**Fakes in tests.** The tests use a pretend Wikipedia. So they are quick, work without the internet,
and can also check what happens when Wikipedia is down.

## Limits

- It can only name things in `object_names.txt`. A cup with flamingos on it is "a cup". If you add
  "a flamingo cup" there, it can say that, and then finds the article "Cup", because no article is
  called "Flamingo cup".
- The camera window stands still while it waits for Wikipedia, usually for less than a second. After
  5 seconds without a reply it gives up.
- Wikipedia's text is free to use under the license CC BY-SA, if you say where it comes from. That is
  one reason for the words "Wikipedia says" and the link.

## Files

| File | What it does |
| --- | --- |
| `src/shape_ai/lookup/wikipedia.py` | Asks Wikipedia, and keeps the first sentences |
| `src/shape_ai/lookup/answers.py` | Decides what to say |
| `src/shape_ai/lookup/article_titles.txt` | Which article fits which object |
| `tests/test_lookup.py` | Automatic checks |
