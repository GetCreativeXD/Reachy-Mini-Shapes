"""Check the outline finder without a trained network."""

from pathlib import Path

import cv2
import numpy as np
import torch

from shape_ai.model.outline_finder import (
    OUTLINE_SIZE,
    VIEW_SIZE,
    OutlineFinder,
    OutlineJudge,
    OutlineNet,
    cut_out,
    draw_silhouette,
    find_closely,
    keep_main_body,
    looks_like_paper,
)
from shape_ai.model.outline_training import (
    find_outlines,
    measure_overlap,
    move_and_mirror,
    train_judge,
    train_outline_finder,
)


def test_one_score_per_pixel():
    scores = OutlineNet()(torch.rand(2, 3, VIEW_SIZE, VIEW_SIZE))
    assert scores.shape == (2, 1, VIEW_SIZE, VIEW_SIZE)


def test_the_object_is_cut_out_large_and_in_the_middle():
    mask = np.zeros((VIEW_SIZE, VIEW_SIZE), dtype=bool)
    mask[10:40, 60:120] = True  # twice as wide as high, in a corner
    certainty = mask.astype(np.float32)
    certainty[100:, :20] = 1  # another object, which must disappear
    outline = cut_out(certainty, mask)
    assert outline.shape == (2, OUTLINE_SIZE, OUTLINE_SIZE)
    outline = outline[0]
    rows, columns = np.nonzero(outline > 127)
    middle = OUTLINE_SIZE / 2
    assert abs(rows.mean() - middle) < 1.5 and abs(columns.mean() - middle) < 1.5
    assert abs(np.ptp(columns) / np.ptp(rows) - 2) < 0.15
    drawn = draw_silhouette(outline)
    assert drawn[80, 80, 0] < 80 and drawn[2, 2, 0] > 200


def test_loose_bits_are_cut_off_but_corners_stay():
    square = np.zeros((VIEW_SIZE, VIEW_SIZE), dtype=bool)
    square[40:90, 40:90] = True
    with_lamp = square.copy()
    with_lamp[28:42, 60:72] = True
    body = keep_main_body(with_lamp)
    assert not body[:34].any()
    assert body[square].mean() > 0.97
    assert (keep_main_body(square) == square).mean() > 0.99


class BrightnessNet(torch.nn.Module):
    """Stands in for a trained network: bright pixels are the object."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (images.mean(dim=1, keepdim=True) - 0.5) * 40


def test_a_small_object_is_seen_larger_in_the_second_look():
    picture = np.zeros((600, 800, 3), dtype=np.uint8)
    picture[380:520, 420:560] = 255
    view, _, mask = find_closely(BrightnessNet(), picture)
    assert view.shape == (VIEW_SIZE, VIEW_SIZE, 3)
    side = np.sqrt(mask.sum())
    assert abs(side - VIEW_SIZE / 1.8) < 5  # it was 30 pixels in the first look
    assert find_closely(BrightnessNet(), np.zeros((600, 800, 3), dtype=np.uint8)) is None


def test_paper_is_light_pale_and_smooth():
    mask = np.zeros((VIEW_SIZE, VIEW_SIZE), dtype=bool)
    mask[30:100, 30:100] = True
    room = np.full((VIEW_SIZE, VIEW_SIZE, 3), 90, dtype=np.uint8)
    page, red, print_ = room.copy(), room.copy(), room.copy()
    page[mask] = 220
    red[mask] = (220, 30, 30)
    print_[mask] = np.random.default_rng(2).integers(0, 256, (int(mask.sum()), 3))
    assert looks_like_paper(page, mask)
    assert not looks_like_paper(red, mask)
    assert not looks_like_paper(print_, mask)


def test_picture_and_mask_move_together():
    masks = torch.zeros(4, 1, 64, 64)
    masks[:, :, 20:40, 10:30] = 1
    pictures, moved = move_and_mirror(masks.repeat(1, 3, 1, 1), masks)
    inside = moved[:, 0] > 0.99
    assert inside.any() and (pictures[:, 0][inside] > 0.8).all()


def test_an_untrained_network_scores_low():
    pictures = torch.randint(0, 256, (2, 3, VIEW_SIZE, VIEW_SIZE), dtype=torch.uint8)
    masks = torch.zeros(2, 1, VIEW_SIZE, VIEW_SIZE, dtype=torch.uint8)
    masks[:, :, :10, :10] = 255
    assert measure_overlap(OutlineNet(), pictures, masks) < 0.5


def test_training_saves_a_network_that_loads(tmp_path: Path):
    noise = np.random.default_rng(1)
    for split in ("train", "validation", "test"):
        (tmp_path / split).mkdir()
        for use in ("room", "face", "cover"):
            photo = noise.integers(0, 256, (90, 120, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / split / f"{use}_0000.png"), photo)
        hand = np.full((60, 40, 4), 255, dtype=np.uint8)
        cv2.imwrite(str(tmp_path / split / "hand_0000.png"), hand)
    lines: list[str] = []
    finder = train_outline_finder(tmp_path, 1, 0, lines.append, (8, 0, 2), (1, 0, 1))
    assert "overlap" in lines[-1]

    # Count every pixel as "object", so that there surely is something for the judge.
    torch.nn.init.constant_(finder.out.bias, 50.0)
    outlines, answers = find_outlines(
        tmp_path, tmp_path / "no_data", "train", (2, 0, 0), finder.state_dict()
    )
    # Two of each shape, and one long thing more.
    assert outlines.shape == (9, 2, OUTLINE_SIZE, OUTLINE_SIZE) and len(answers) == 9
    judge = train_judge((outlines, answers), (outlines, answers), 1, lines.append)
    assert "judge" in lines[-1]

    output = tmp_path / "outline_finder.pt"
    weights = {"finder": finder.state_dict(), "judge": judge.state_dict()}
    torch.save(weights, output)
    found = OutlineFinder(output).predict(np.zeros((100, 150, 3), dtype=np.uint8))
    assert found is not None and abs(float(found[0].sum()) - 1) < 1e-4


def test_judge_gives_one_score_per_answer():
    assert OutlineJudge()(torch.rand(2, 2, OUTLINE_SIZE, OUTLINE_SIZE)).shape == (2, 5)
