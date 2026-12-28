"""Train the network that writes sentences about pictures.

    python scripts/train_writer.py --coco data/coco

    python scripts/train_writer.py --coco data/coco --start-from models/writer.pt \
        --lessons data/lessons/held data/lessons/objects --epochs 2 --rate 2e-4

Run scripts/prepare_captions.py first. The result is models/writer.pt. See docs/descriptions.md.

The second command trains a finished writer further, on photos and practice pictures of people
who hold something up (scripts/prepare_lessons.py makes them). A network that only sees new
lessons forgets the old ones. So everyday photos from COCO stay in the mix: all photos where
somebody holds something, and a different part of the others in every epoch.
"""

import argparse
from collections.abc import Iterator
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.describe.captions import (  # noqa: E402
    FILLER, choose_words, clean, read_captions, to_numbers,
)
from shape_ai.describe.writer import Writer  # noqa: E402
from shape_ai.seed import set_seed  # noqa: E402

PER_PICTURE = 5  # sentences per photo


HOLDING = {"holding", "holds", "held"}


class Captions:
    """What CLIP saw in each of a set of photos, with the sentences as word numbers."""

    def __init__(self, seen: Path, sentences: list[list[list[str]]]) -> None:
        self.seen = np.load(seen, mmap_mode="r")
        self.sentences = sentences  # for every photo a few sentences, each a list of words

    @classmethod
    def from_coco(cls, coco: Path, split: str) -> "Captions":
        order = json.loads((coco / f"{split}_order.json").read_text())
        sentences = read_captions(coco / "annotations" / f"captions_{split}.json")
        return cls(coco / f"{split}_seen.npy", [sentences.get(number, []) for number in order])

    @classmethod
    def from_lessons(cls, folder: Path) -> "Captions":
        """A folder made by scripts/prepare_lessons.py."""
        sentences = json.loads((folder / "sentences.json").read_text())
        return cls(folder / "seen.npy", [[clean(text) for text in some] for some in sentences])

    def encode(self, number: dict[str, int]) -> None:
        self.encoded = []
        for some in self.sentences:
            lists = [to_numbers(sentence, number) for sentence in some]
            self.encoded.append([one for one in lists if one][:PER_PICTURE])

    def usable(self) -> np.ndarray:
        """The rows of the photos that have at least one sentence."""
        return np.array([row for row, some in enumerate(self.encoded) if some])

    def held(self) -> np.ndarray:
        """The rows of the photos where a person wrote that something is held."""
        return np.array([
            row for row in self.usable()
            if any(HOLDING & set(sentence) for sentence in self.sentences[row])
        ])


def load_rows(seen: np.ndarray, rows: np.ndarray) -> dict[int, np.ndarray] | np.ndarray:
    """Copy these rows to memory, in order: jumping around on a disk is slow.

    Nearly all rows of a file (up to 9 GB) may not fit, so then they stay on the disk.
    """
    if len(rows) > 60_000:
        return seen
    return {int(row): np.array(seen[row]) for row in np.sort(rows)}


def batches(
    parts: list[tuple[Captions, np.ndarray]], size: int, mix: np.random.Generator | None
) -> Iterator[tuple]:
    """Give (what CLIP saw, the sentences), five for each photo.

    parts: sets of photos, each with the rows to use. mix puts all of them in a random order.
    If a photo has fewer sentences, the empty lines hold only FILLER, which teaches nothing.
    """
    places = np.array([(part, row) for part, (_, rows) in enumerate(parts) for row in rows])
    if mix is not None:
        mix.shuffle(places)
    loaded = [load_rows(captions.seen, rows) for captions, rows in parts]
    for start in range(0, len(places), size):
        chosen = sorted(map(tuple, places[start : start + size].tolist()))
        seen = np.stack([loaded[part][row] for part, row in chosen])
        texts = [parts[part][0].encoded[row] for part, row in chosen]
        longest = max(len(text) for some in texts for text in some)
        words = torch.full((len(chosen), PER_PICTURE, longest), FILLER)
        for lines, some in zip(words, texts):
            for line, text in zip(lines, some):
                line[: len(text)] = torch.tensor(text)
        yield torch.from_numpy(seen.astype(np.float32)), words.flatten(0, 1)


def loss_of(writer: Writer, batch: tuple, smoothing: float = 0.0) -> torch.Tensor:
    """How surprised is the writer by the real next word? Lower is better.

    It sees all words but the last, and must guess all words but the first. So one sentence
    of ten words is ten small exercises at once.
    """
    seen, words = batch
    answers = words[:, 1:]
    wanted = answers != FILLER
    scores = writer(seen, words[:, :-1], wanted)
    return nn.functional.cross_entropy(
        scores.float(), answers[wanted], label_smoothing=smoothing
    )


def validate(writer: Writer, captions: Captions) -> float:
    writer.eval()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        photos = [(captions, captions.usable())]
        losses = [loss_of(writer, batch).item() for batch in batches(photos, 100, None)]
    writer.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sentence writer.")
    parser.add_argument("--coco", type=Path, default=PROJECT / "data" / "coco")
    parser.add_argument("--out", type=Path, default=PROJECT / "models" / "writer.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64, help="photos per step")
    parser.add_argument("--rate", type=float, default=6e-4, help="the highest learning rate")
    parser.add_argument("--start-from", type=Path, help="train this writer further")
    parser.add_argument(
        "--lessons", type=Path, nargs="*", default=[], help="folders with extra lessons"
    )
    parser.add_argument(
        "--coco-photos", type=int, default=24_000,
        help="with --lessons: how many other COCO photos in every epoch",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    set_seed(args.seed)

    train = Captions.from_coco(args.coco, "train2017")
    check = Captions.from_coco(args.coco, "val2017")
    lessons = [Captions.from_lessons(folder) for folder in args.lessons]
    if args.start_from:
        saved = torch.load(args.start_from, map_location="cpu", weights_only=True)
        words = saved["words"]  # its word list belongs to its weights
    else:
        words = choose_words(sentence for some in train.sentences for sentence in some)
    number = {word: place for place, word in enumerate(words)}
    for captions in (train, check, *lessons):
        captions.encode(number)

    writer = Writer(len(words))
    if args.start_from:
        writer.load_state_dict(saved["writer"])
        print(f"before: validation loss {validate(writer, check):.3f}", flush=True)
    size = sum(numbers.numel() for numbers in writer.parameters())
    print(f"{len(words)} words, {size / 1e6:.1f} million weights", flush=True)
    always = [(lesson, lesson.usable()) for lesson in lessons]
    others = train.usable()
    if lessons:
        always.append((train, train.held()))
        others = np.setdiff1d(others, train.held())
    others_count = min(args.coco_photos, len(others)) if lessons else len(others)
    photos = others_count + sum(len(rows) for _, rows in always)
    print(f"{photos} photos in every epoch", flush=True)
    steps = args.epochs * math.ceil(photos / args.batch)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=args.rate, weight_decay=0.05)
    # Warm up in the first 3% of the steps, then go slower and slower.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=steps, pct_start=0.03
    )
    mix = np.random.default_rng(args.seed)
    best, history, began, step = float("inf"), [], time.time(), 0
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        parts = [*always, (train, mix.choice(others, others_count, replace=False))]
        for count, batch in enumerate(batches(parts, args.batch, mix), start=1):
            with torch.autocast("cpu", torch.bfloat16):
                loss = loss_of(writer, batch, smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
            step += 1
            if step % 100 == 0:
                minutes = (time.time() - began) / 60
                print(f"step {step}/{steps}  loss {total / count:.3f}  {minutes:.0f} min",
                      flush=True)
        score = validate(writer, check)
        history.append({"epoch": epoch, "train": total / count, "validation": score})
        print(f"epoch {epoch}: validation loss {score:.3f}", flush=True)
        # Keep the version that does best on photos it never saw. The lessons are a different
        # kind of picture, and those photos can't tell if they helped: then keep the last one.
        if lessons or score < best:
            best = score
            torch.save(
                {"writer": writer.state_dict(), "words": words, "history": history,
                 "seed": args.seed},
                args.out,
            )


if __name__ == "__main__":
    main()
