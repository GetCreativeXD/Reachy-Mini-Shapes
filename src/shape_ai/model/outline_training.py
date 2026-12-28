"""Train the two networks for held objects. See docs/outline_finder.md.

First the finder, on practice pictures with known masks. Then the judge, on the outlines
that the trained finder draws, so that it learns from the finder's real mistakes.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional

from shape_ai.data.build import load_image
from shape_ai.data.config import ANSWER_NAMES, UNKNOWN_NAME
from shape_ai.data.held import LONG_THING, load_photos, make_held, make_held_and_mask, plan_held

from .outline_finder import (
    VIEW_SIZE,
    OutlineJudge,
    OutlineNet,
    cut_out,
    find_closely,
)

# Pictures of each shape, of each unknown kind, and with an empty hand.
TRAIN_COUNTS = (1700, 260, 1200)
VALIDATION_COUNTS = (60, 8, 60)
JUDGE_TRAIN_COUNTS = (1900, 330, 1300)
JUDGE_VALIDATION_COUNTS = (100, 15, 100)
FIRST_INDEX = 10_000  # numbers that generate_held.py never uses
JUDGE_FIRST_INDEX = 30_000  # new pictures for the judge
LONG_SHARE = 0.63  # remotes and phones, only for the judge: this many for each rectangle
OBJECT_REPEATS = 3  # real photos are few, so the judge sees each one three times
BATCH_SIZE = 32
JUDGE_BATCH_SIZE = 64
JUDGE_EPOCHS = 25
TOP_LEARNING_RATE = 3e-3

# Filled once in every worker process.
_photos: dict = {}
_finder = OutlineNet()


def _load(folder: Path, finder: dict | None = None) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _photos.update(load_photos(folder))
    if finder is not None:
        _finder.load_state_dict(finder)
        _finder.eval()


def _make(job: tuple[str, str, int]) -> tuple[np.ndarray, np.ndarray]:
    kind, split, index = job
    pair = make_held_and_mask(kind, split, index, _photos[split])
    picture, mask = (
        cv2.resize(image, (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA) for image in pair
    )
    return picture, mask


def start_workers(photos: Path, finder: dict | None = None) -> ProcessPoolExecutor:
    """Four helper programs that have the photos in memory."""
    # "spawn" starts clean helper programs. A copy of a program that already uses PyTorch
    # can wait forever.
    return ProcessPoolExecutor(
        4, mp_context=get_context("spawn"), initializer=_load, initargs=(photos, finder)
    )


def make_pictures(
    workers: ProcessPoolExecutor, split: str, counts: tuple[int, int, int], first: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make pictures (N, 3, H, W) and masks (N, 1, H, W), values 0 to 255.

    `first` is the number of the first picture. Other numbers give other pictures.
    """
    jobs = [(kind, split, first + index) for kind, index in plan_held(*counts)]
    pairs = list(workers.map(_make, jobs, chunksize=50))
    pictures = torch.from_numpy(np.stack([picture for picture, _ in pairs]))
    masks = torch.from_numpy(np.stack([mask for _, mask in pairs]))
    return pictures.permute(0, 3, 1, 2), masks.unsqueeze(1)


def move_and_mirror(
    pictures: torch.Tensor, masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift, resize, mirror and recolor. Picture and mask must move together."""
    count = len(pictures)
    scale = torch.empty(count).uniform_(0.8, 1.6)  # above 1 makes the object smaller
    mirror = (torch.rand(count) < 0.5) * 2.0 - 1
    change = torch.zeros(count, 2, 3)
    change[:, 0, 0], change[:, 1, 1] = scale * mirror, scale
    change[:, :, 2] = torch.empty(count, 2).uniform_(-0.2, 0.2)
    grid = functional.affine_grid(change, list(pictures.shape), align_corners=False)
    pictures = functional.grid_sample(
        pictures, grid, padding_mode="reflection", align_corners=False
    )
    masks = functional.grid_sample(masks, grid, align_corners=False)
    return pictures * torch.empty(count, 3, 1, 1).uniform_(0.85, 1.15), masks


def outline_loss(scores: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """How wrong the mask is: pixel by pixel, plus how badly the two areas overlap."""
    found = scores.sigmoid()
    both = (found * masks).sum(dim=(1, 2, 3))
    total = found.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    overlap = (2 * both + 50) / (total + 50)
    return functional.binary_cross_entropy_with_logits(scores, masks) + (1 - overlap).mean()


def measure_overlap(model: OutlineNet, pictures: torch.Tensor, masks: torch.Tensor) -> float:
    """Average shared area divided by total area of both masks. 1 is perfect."""
    model.eval()
    results = []
    with torch.no_grad():
        for start in range(0, len(pictures), 64):
            found = model(pictures[start : start + 64].float() / 255) > 0
            real = masks[start : start + 64] > 127
            shared = (found & real).sum(dim=(1, 2, 3))
            area = (found | real).sum(dim=(1, 2, 3))
            # Nothing there and nothing found is a perfect answer.
            results.append(torch.where(area == 0, 1.0, shared / area.clamp(min=1)))
    return float(torch.cat(results).mean())


def _find(job: tuple[str, str, int] | Path) -> tuple[np.ndarray, int] | None:
    """Make or load one picture. Return the outline found in it, and the right answer."""
    if isinstance(job, Path):
        picture, label = load_image(job), job.parent.name
    else:
        kind, split, index = job
        picture = make_held(kind, split, index, _photos[split])
        label = "rectangle" if kind == LONG_THING else kind
        label = label if label in ANSWER_NAMES else UNKNOWN_NAME
        if split == "train":
            torch.manual_seed(index)
            batch = torch.from_numpy(picture).permute(2, 0, 1).unsqueeze(0).float() / 255
            moved = move_and_mirror(batch, batch[:, :1])[0][0].clamp(0, 1)
            picture = (moved.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    found = find_closely(_finder, picture)
    return None if found is None else (cut_out(*found[1:]), ANSWER_NAMES.index(label))


def find_outlines(
    photos: Path, data: Path, split: str, counts: tuple[int, int, int], finder: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Outlines (N, 2, 64, 64) with values 0..1, and the number of the right answer."""
    jobs: list = [(kind, split, JUDGE_FIRST_INDEX + index) for kind, index in plan_held(*counts)]
    jobs += [(LONG_THING, split, JUDGE_FIRST_INDEX + i) for i in range(int(LONG_SHARE * counts[0]))]
    # Real objects, empty drawn rooms, and shapes that nobody holds.
    objects = sorted((data / "objects" / split).glob("*/*.png"))
    jobs += objects * (OBJECT_REPEATS if split == "train" else 1)
    jobs += sorted((data / "scenes" / split / UNKNOWN_NAME).glob("room*.png"))
    jobs += sorted((data / "extra" / split).glob("*/*.png"))
    with start_workers(photos, finder) as workers:
        found = [pair for pair in workers.map(_find, jobs, chunksize=20) if pair is not None]
    if not found:
        raise ValueError("the finder found no object in any picture; train it longer")
    outlines = torch.from_numpy(np.stack([outline for outline, _ in found]))
    return outlines.float() / 255, torch.tensor([answer for _, answer in found])


def turn_and_mirror(outlines: torch.Tensor) -> torch.Tensor:
    """Turn, resize, mirror and shift each outline a little."""
    count = len(outlines)
    angle, scale = torch.randn(count) * 0.2, torch.empty(count).uniform_(0.85, 1.15)
    mirror = (torch.rand(count) < 0.5) * 2.0 - 1
    change = torch.zeros(count, 2, 3)
    change[:, 0, 0], change[:, 0, 1] = angle.cos() * scale * mirror, -angle.sin() * scale
    change[:, 1, 0], change[:, 1, 1] = angle.sin() * scale * mirror, angle.cos() * scale
    change[:, :, 2] = torch.empty(count, 2).uniform_(-0.08, 0.08)
    grid = functional.affine_grid(change, list(outlines.shape), align_corners=False)
    return functional.grid_sample(outlines, grid, align_corners=False)


def train_judge(
    train_set: tuple[torch.Tensor, torch.Tensor],
    check_set: tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    report: Callable[[str], None],
) -> OutlineJudge:
    """Teach the judge which shape each outline is."""
    outlines, answers = train_set
    judge = OutlineJudge()
    optimizer = torch.optim.AdamW(judge.parameters(), weight_decay=1e-3)
    batches = max(1, len(outlines) // JUDGE_BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, TOP_LEARNING_RATE, total_steps=epochs * batches
    )
    for epoch in range(1, epochs + 1):
        judge.train()
        order = torch.randperm(len(outlines))
        for number in range(batches):
            chosen = order[number * JUDGE_BATCH_SIZE : (number + 1) * JUDGE_BATCH_SIZE]
            # Smoothing keeps the judge from being 100% sure of everything.
            loss = functional.cross_entropy(
                judge(turn_and_mirror(outlines[chosen])), answers[chosen], label_smoothing=0.02
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        judge.eval()
        with torch.no_grad():
            right = (judge(check_set[0]).argmax(dim=1) == check_set[1]).float().mean()
        report(f"judge epoch {epoch:3}/{epochs}  right {right:.1%}")
    return judge


def train_outline_finder(
    photos: Path, epochs: int, seed: int, report: Callable[[str], None] = print,
    train_counts: tuple[int, int, int] = TRAIN_COUNTS,
    validation_counts: tuple[int, int, int] = VALIDATION_COUNTS,
    start_from: Path | None = None,
) -> OutlineNet:
    """Train the finder from zero, or further from a saved file."""
    torch.manual_seed(seed)
    workers = start_workers(photos)
    check_pictures, check_masks = make_pictures(
        workers, "validation", validation_counts, FIRST_INDEX
    )
    model = OutlineNet()
    top_rate = TOP_LEARNING_RATE
    if start_from:
        saved = torch.load(start_from, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["finder"])
        top_rate /= 2  # smaller steps, so that it does not forget what it knows
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4)
    batches = max(1, len(plan_held(*train_counts)) // BATCH_SIZE)
    # Start with small steps, then large ones, then smaller and smaller ones.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, top_rate, total_steps=epochs * batches
    )
    for epoch in range(1, epochs + 1):
        # New pictures in every round, so that it cannot learn them by heart.
        first = FIRST_INDEX * (1 + epoch) + 100_000 * (1 + seed)
        pictures, masks = make_pictures(workers, "train", train_counts, first)
        model.train()
        order, total = torch.randperm(len(pictures)), 0.0
        for number in range(batches):
            chosen = order[number * BATCH_SIZE : (number + 1) * BATCH_SIZE]
            batch, truth = move_and_mirror(
                pictures[chosen].float() / 255, masks[chosen].float() / 255
            )
            loss = outline_loss(model(batch), truth)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        overlap = measure_overlap(model, check_pictures, check_masks)
        report(f"epoch {epoch:3}/{epochs}  loss {total / batches:.3f}  overlap {overlap:.3f}")
    workers.shutdown()
    return model


def train_both(
    photos: Path, data: Path, output: Path, epochs: int, seed: int,
    report: Callable[[str], None] = print, start_from: Path | None = None,
) -> None:
    """Train the finder, then the judge, and save them together in one file.

    With 0 epochs, the finder of `start_from` stays as it is and only the judge is trained.
    """
    if epochs == 0 and start_from:
        saved = torch.load(start_from, map_location="cpu", weights_only=True)
        finder = saved["finder"]
    else:
        finder = train_outline_finder(
            photos, epochs, seed, report, start_from=start_from
        ).state_dict()
    report("Now finding outlines for the judge")
    train_set = find_outlines(photos, data, "train", JUDGE_TRAIN_COUNTS, finder)
    check_set = find_outlines(photos, data, "validation", JUDGE_VALIDATION_COUNTS, finder)
    torch.manual_seed(seed)
    judge = train_judge(train_set, check_set, JUDGE_EPOCHS, report)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"finder": finder, "judge": judge.state_dict(), "seed": seed}, output)
