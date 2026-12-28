"""Our own network that writes a sentence about a picture, one word at a time.

This is generative AI, the same idea as in ChatGPT but about a thousand times smaller. It
knows one trick: given the picture and the words so far, how likely is every next word?

    picture + "a person holding a"  ->  book 21%, phone 9%, box 4%, ...

Pick a word, add it to the sentence and ask again, until the word is <end>. Because the
picture is part of every question, another picture gives another sentence.
"""

from pathlib import Path

import torch
from torch import nn

from .captions import END, FILLER, MAX_WORDS, START
from .eyes import EYE_WIDTH, Clip
from .pieces import WordCutter

WIDTH = 384
ROUNDS = 3
HEADS = 6

SENTENCES = 40  # how many sentences it writes, before CLIP picks one
BOLDNESS = 0.6  # 0: always the most likely word. 1: as varied as the training sentences
CARE_FOR_GRAMMAR = 0.06  # how much the writer's own opinion counts next to CLIP's
WORD_CHOICES = 30  # it never picks a word outside the 30 most likely ones


class Look(nn.Module):
    """Attention: every word collects what it needs from other places.

    Each word asks a question. Each place has a label and a content. The better the label
    fits the question, the more of that content the word gets.
    """

    def __init__(self) -> None:
        super().__init__()
        self.question = nn.Linear(WIDTH, WIDTH)
        self.label_and_content = nn.Linear(WIDTH, 2 * WIDTH)
        self.result = nn.Linear(WIDTH, WIDTH)

    def forward(self, words: torch.Tensor, places: torch.Tensor, only_before: bool) -> torch.Tensor:
        """only_before: a word sees only itself and the words before it."""

        def split(x: torch.Tensor) -> torch.Tensor:  # six questions at the same time
            return x.unflatten(-1, (HEADS, -1)).transpose(1, 2)

        label, content = self.label_and_content(places).chunk(2, dim=-1)
        found = nn.functional.scaled_dot_product_attention(
            split(self.question(words)), split(label), split(content), is_causal=only_before
        )
        return self.result(found.transpose(1, 2).flatten(2))


class WriterRound(nn.Module):
    """Every word looks at the words before it, then at the picture, then thinks."""

    def __init__(self) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))
        self.look_back, self.look_at_picture = Look(), Look()
        self.think = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH)
        )
        # Switches off 10% of the numbers at random during training, so that the network
        # cannot learn the training sentences by heart.
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, picture: torch.Tensor) -> torch.Tensor:
        words = self.norms[0](x)
        x = x + self.look_back(words, words, only_before=True)
        # Sentences about the same picture stand in one long row here. So the picture is
        # prepared once for all of them, which makes the training much faster.
        words = self.norms[1](x).reshape(len(picture), -1, WIDTH)
        x = x + self.look_at_picture(words, picture, only_before=False).view_as(x)
        return x + self.drop(self.think(self.norms[2](x)))


class Writer(nn.Module):
    """What the eyes saw and the words so far in, a score for every possible next word out."""

    def __init__(self, word_count: int) -> None:
        super().__init__()
        self.see = nn.Sequential(nn.LayerNorm(EYE_WIDTH), nn.Linear(EYE_WIDTH, WIDTH))
        self.word = nn.Embedding(word_count, WIDTH)
        self.place = nn.Embedding(MAX_WORDS + 2, WIDTH)  # first word, second word, ...
        nn.init.normal_(self.word.weight, std=0.02)
        nn.init.normal_(self.place.weight, std=0.02)
        self.rounds = nn.ModuleList(WriterRound() for _ in range(ROUNDS))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(
        self, seen: torch.Tensor, words: torch.Tensor, wanted: torch.Tensor | None = None
    ) -> torch.Tensor:
        """seen: (pictures, 50, 768). words: (sentences, words), with the same number of
        sentences for every picture, and those of the first picture first.

        wanted: True for the places where scores are needed. Scoring 10,000 possible words
        is slow, so the training skips the filler at the end of short sentences.
        """
        picture = self.see(seen)
        x = self.word(words) + self.place(torch.arange(words.shape[1]))
        for one_round in self.rounds:
            x = one_round(x, picture)
        if wanted is not None:
            x = x[wanted]
        return self.norm(x) @ self.word.weight.T  # how well does each word fit here?


@torch.no_grad()
def write(
    writer: Writer, seen: torch.Tensor, count: int, seed: int
) -> list[tuple[list[int], float]]:
    """Write `count` sentences about what the eyes saw in one picture.

    Returns the word numbers of each sentence, and how natural the writer finds it: the
    average logarithm of the chances of its words. 0 is perfect, and strange sentences are
    far below 0.

    The words are drawn by lot: a likely word has many tickets. The seed makes the lot
    repeatable, so the same picture with the same seed gives the same sentences.
    """
    lot = torch.Generator().manual_seed(seed)
    words = torch.full((count, 1), START)
    chances = torch.zeros(count)
    ended = torch.zeros(count, dtype=torch.bool)
    for _ in range(MAX_WORDS + 1):
        scores = writer(seen, words)[:, -1]
        scores[:, [FILLER, START]] = float("-inf")
        best, numbers = scores.topk(min(WORD_CHOICES, scores.shape[1] - 2))
        ticket = torch.multinomial((best / BOLDNESS).softmax(-1), 1, generator=lot)
        word = numbers.gather(1, ticket)
        chance = scores.log_softmax(-1).gather(1, word)[:, 0]
        chances += torch.where(ended, 0.0, chance)
        words = torch.cat([words, torch.where(ended[:, None], FILLER, word)], dim=1)
        ended |= word[:, 0] == END
        if ended.all():
            break
    sentences = []
    for row, chance in zip(words.tolist(), chances.tolist()):
        if END in row:  # leave out what was not finished in time
            length = row.index(END)
            sentences.append((row[1:length], chance / length))
    return sentences


class Author:
    """The trained writer with its word list, and CLIP as the critic."""

    def __init__(self, clip: Clip, cutter: WordCutter, writer: Writer, words: list[str]) -> None:
        self.clip = clip
        self.cutter = cutter
        self.writer = writer.eval()
        self.words = words

    @classmethod
    def load(cls, path: Path, clip: Clip, cutter: WordCutter) -> "Author":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        writer = Writer(len(saved["words"]))
        writer.load_state_dict(saved["writer"])
        return cls(clip, cutter, writer, saved["words"])

    def sentences(self, seen: torch.Tensor, seed: int = 0) -> list[tuple[str, float]]:
        """Different sentences about one picture, each with a score, the best first.

        seen: the 50 rows from Clip.look(). The writer sometimes invents things. CLIP compares
        every sentence with the picture, so an invented cat ends up at the bottom. But CLIP
        does not mind bad grammar, so the writer's own opinion counts a little too.
        """
        drafts = {
            " ".join(self.words[word] for word in draft): natural
            for draft, natural in write(self.writer, seen, SENTENCES, seed)
            if draft
        }
        if not drafts:
            return []
        meanings = self.clip.text_meaning([self.cutter.cut_text(text) for text in drafts])
        fits = (meanings @ self.clip.picture_meaning(seen)[0]).tolist()
        scored = [
            (text, fit + CARE_FOR_GRAMMAR * natural)
            for (text, natural), fit in zip(drafts.items(), fits)
        ]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)
