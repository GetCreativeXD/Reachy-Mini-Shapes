"""Train the network that writes sentences about pictures.

    python scripts/train_writer.py --coco data/coco

Run scripts/prepare_captions.py first. The result is models/writer.pt. See docs/descriptions.md.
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
    FILLER, choose_words, read_captions, to_numbers,
)
from shape_ai.describe.writer import Writer  # noqa: E402
from shape_ai.seed import set_seed  # noqa: E402

PER_PICTURE = 5  # sentences per photo


class Captions:
    """What CLIP saw in each photo of one split, with the sentences as word numbers."""

    def __init__(self, coco: Path, split: str) -> None:
        self.seen = np.load(coco / f"{split}_seen.npy", mmap_mode="r")
        order = json.loads((coco / f"{split}_order.json").read_text())
        sentences = read_captions(coco / "annotations" / f"captions_{split}.json")
        self.sentences = [sentences.get(number, []) for number in order]

    def encode(self, number: dict[str, int]) -> None:
        self.encoded = []
        for some in self.sentences:
            lists = [to_numbers(sentence, number) for sentence in some]
            self.encoded.append([one for one in lists if one][:PER_PICTURE])

    def batches(self, size: int, mix: np.random.Generator | None) -> Iterator[tuple]:
        """Give (what CLIP saw, the sentences), five for each photo.

        If a photo has fewer, the empty lines hold only FILLER, which teaches nothing."""
        rows = np.array([row for row, some in enumerate(self.encoded) if some])
        if mix is not None:
            mix.shuffle(rows)
        for start in range(0, len(rows), size):
            chosen = np.sort(rows[start : start + size])  # in order, the disk reads faster
            seen = torch.from_numpy(self.seen[chosen].astype(np.float32))
            some = [text for row in chosen for text in self.encoded[row]]
            words = torch.full((len(chosen), PER_PICTURE, max(map(len, some))), FILLER)
            for lines, row in zip(words, chosen):
                for line, text in zip(lines, self.encoded[row]):
                    line[: len(text)] = torch.tensor(text)
            yield seen, words.flatten(0, 1)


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
        losses = [loss_of(writer, batch).item() for batch in captions.batches(100, None)]
    writer.train()
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sentence writer.")
    parser.add_argument("--coco", type=Path, default=PROJECT / "data" / "coco")
    parser.add_argument("--out", type=Path, default=PROJECT / "models" / "writer.pt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64, help="photos per step")
    parser.add_argument("--rate", type=float, default=6e-4, help="the highest learning rate")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    set_seed(args.seed)

    train, check = Captions(args.coco, "train2017"), Captions(args.coco, "val2017")
    words = choose_words(sentence for some in train.sentences for sentence in some)
    number = {word: place for place, word in enumerate(words)}
    train.encode(number)
    check.encode(number)

    writer = Writer(len(words))
    size = sum(numbers.numel() for numbers in writer.parameters())
    print(f"{len(words)} words, {size / 1e6:.1f} million weights", flush=True)
    steps = args.epochs * math.ceil(sum(map(bool, train.encoded)) / args.batch)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=args.rate, weight_decay=0.05)
    # Warm up in the first 3% of the steps, then go slower and slower.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=steps, pct_start=0.03
    )
    mix = np.random.default_rng(args.seed)
    best, history, began, step = float("inf"), [], time.time(), 0
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for count, batch in enumerate(train.batches(args.batch, mix), start=1):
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
        if score < best:  # keep the version that does best on photos it never saw
            best = score
            torch.save(
                {"writer": writer.state_dict(), "words": words, "history": history,
                 "seed": args.seed},
                args.out,
            )


if __name__ == "__main__":
    main()
