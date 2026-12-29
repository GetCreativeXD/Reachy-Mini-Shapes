"""Train the network that works out what a question means. See docs/understanding.md.

    python scripts/train_understander.py

It learns from src/shape_ai/speech/wordings/train.txt and is then tested on test.txt, with
wordings it has never seen. Add your own lines to train.txt and run it again: it takes about a
minute. The network goes to models/understander.pt, the scores to reports/understander.json.
"""

import argparse
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.describe.eyes import load_clip  # noqa: E402
from shape_ai.describe.pieces import WordCutter  # noqa: E402
from shape_ai.speech.commands import Intent, parse  # noqa: E402
from shape_ai.speech.understander import (  # noqa: E402
    ANSWERS, IntentNetwork, Understander, read_meanings
)
from shape_ai.speech.wordings import OTHER, read_wordings, simplify, write_out  # noqa: E402

SEED = 42
STEPS = 1500
PER_LINE = 20  # at most this many sentences from one line of train.txt
OPENINGS = ("", "", "", "hey robot", "okay", "so", "um", "please", "and", "hey")


def training_sentences(test: set[str]) -> tuple[list[str], list[int], list[float]]:
    """Sentences, their answers, and how often each may be drawn.

    Every intent gets the same share, and every line within it too. Otherwise a line with a
    hundred variations would drown out "help". Sentences of the test are left out.
    """
    chance = random.Random(SEED)
    sentences: list[str] = []
    answers: list[int] = []
    shares: list[float] = []
    for intent, lines in read_wordings("train").items():
        for line in lines:
            options = [one for one in write_out(line) if simplify(one) not in test]
            picked = chance.sample(options, min(len(options), PER_LINE))
            for sentence in picked:
                opening = chance.choice(OPENINGS)
                sentences += [sentence, f"{opening} {sentence}".strip()]
                answers += [ANSWERS.index(intent)] * 2
                shares += [1 / len(lines) / len(picked) / 2] * 2
    return sentences, answers, shares


def train(meanings: torch.Tensor, answers: torch.Tensor, shares: torch.Tensor) -> IntentNetwork:
    network = IntentNetwork()
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=0.05)
    # Label smoothing asks for 95% and not for 100%, so the network does not become too sure.
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.05)
    for step in range(1, STEPS + 1):
        batch = torch.multinomial(shares, 256, replacement=True)
        loss = loss_function(network(meanings[batch]), answers[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print(f"  step {step}: loss {loss.item():.3f}")
    return network


def score(understand, wordings: dict[str, list[str]]) -> dict:
    """Right, asked back, or wrong. For OTHER, saying "that was not for me" is right."""
    result = {"right": 0, "asked back": 0, "wrong": 0, "mistakes": []}
    for intent, sentences in wordings.items():
        for sentence in sentences:
            command = understand(sentence)
            found = OTHER if command.intent is Intent.NOT_UNDERSTOOD else command.intent.name
            if command.guess:
                result["asked back"] += 1
            elif found == intent:
                result["right"] += 1
            else:
                result["wrong"] += 1
                result["mistakes"].append(f"{sentence}: {found}, should be {intent}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the network that understands questions.")
    parser.add_argument("--clip", type=Path, default=PROJECT / "models" / "clip" / "ViT-B-32.pt")
    parser.add_argument("--output", type=Path, default=PROJECT / "models" / "understander.pt")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports" / "understander.json")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    wordings = read_wordings("test")
    test = {simplify(one) for sentences in wordings.values() for one in sentences}
    sentences, answers, shares = training_sentences(test)
    print(f"Learning from {len(sentences)} sentences...")
    clip = load_clip(args.clip)
    meanings = read_meanings(clip, WordCutter(), sentences)
    network = train(meanings, torch.tensor(answers), torch.tensor(shares))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), args.output)

    understander = Understander(network, clip)
    report = {
        "sentences": len(test),
        "network": score(understander.understand, wordings),
        "fixed rules": score(parse, wordings),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(test)} new wordings   right   asked back   wrong")
    for name in ("network", "fixed rules"):
        row = report[name]
        print(f"  {name:15} {row['right']:8} {row['asked back']:12} {row['wrong']:7}")
    print("\nMistakes of the network:")
    print("\n".join(f"  {mistake}" for mistake in report["network"]["mistakes"]))


if __name__ == "__main__":
    main()
