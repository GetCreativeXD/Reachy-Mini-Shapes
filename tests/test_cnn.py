"""Checks for the CNN step. They use a tiny temporary dataset, so they run in seconds."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from shape_ai.data.config import ANSWER_NAMES, CLASS_NAMES, DatasetConfig
from shape_ai.data.generator import make_sample
from shape_ai.model.checkpoint import load_checkpoint, save_checkpoint
from shape_ai.model.dataset import (
    ShapeDataset,
    add_shadow_and_noise,
    augment_image,
    move_image,
)
from shape_ai.model.evaluation import evaluate
from shape_ai.model.network import EMBEDDING_SIZE, ShapeCNN
from shape_ai.model.predictor import Prediction, ShapePredictor, decide
from shape_ai.model.training import TrainingConfig, make_validation_set, train


PICTURE = np.zeros((120, 160, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("shapes")
    for offset, split in enumerate(("train", "validation")):
        for name in CLASS_NAMES:
            folder = root / split / name
            folder.mkdir(parents=True)
            for index in range(8):
                sample = make_sample(DatasetConfig(), name, offset * 100 + index)
                Image.fromarray(sample.image).save(folder / f"{index}.png")
    return root


def test_network_output_shapes():
    model = ShapeCNN(len(ANSWER_NAMES)).eval()
    images = torch.rand(2, 3, 96, 96)
    assert model(images).shape == (2, 5)
    assert model.embed(images).shape == (2, EMBEDDING_SIZE)


def test_every_weight_learns():
    model = ShapeCNN(len(ANSWER_NAMES))
    loss = torch.nn.functional.cross_entropy(model(torch.rand(4, 3, 96, 96)), torch.arange(4))
    loss.backward()
    for name, weights in model.named_parameters():
        assert weights.grad is not None and weights.grad.abs().sum() > 0, name


def test_labels_match_folder_names(tiny_data: Path):
    dataset = ShapeDataset(tiny_data, "train")
    assert len(dataset) == 32
    for path, label in zip(dataset.paths, dataset.labels):
        assert path.parent.name == CLASS_NAMES[label]


def test_missing_images_are_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ShapeDataset(tmp_path, "train")


def test_augmentation_never_changes_side_lengths():
    # A 20x40 white block must stay 20x40 (or 40x20 after a quarter turn).
    image = torch.zeros(3, 96, 96)
    image[:, 10:30, 40:80] = 1
    torch.manual_seed(0)
    for _ in range(30):
        result = augment_image(image)
        assert result.min() >= 0 and result.max() <= 1
        if result[0, 0, 0] > 0.5:  # light and dark were swapped
            result = 1 - result
        rows, columns = torch.nonzero(result[0] > 0.5, as_tuple=True)
        sides = {int(np.ptp(rows.numpy())) + 1, int(np.ptp(columns.numpy())) + 1}
        assert sides == {20, 40}


def test_moving_a_photo_keeps_a_square_square():
    image = torch.zeros(3, 96, 96)
    image[:, 33:63, 33:63] = 1  # 30x30, so its area is 900
    torch.manual_seed(0)
    for _ in range(20):
        rows, columns = torch.nonzero(move_image(image)[0] > 0.5, as_tuple=True)
        points = torch.stack([rows, columns]).float()
        # The spread around the middle is equal in every direction for a square.
        spread = torch.linalg.eigvalsh(torch.cov(points)).sqrt()
        assert spread[1] / spread[0] < 1.05
        assert 0.8**2 * 900 * 0.9 < len(rows) < 1.4**2 * 900 * 1.1


def test_training_uses_scenes_and_photos(tiny_data: Path, tmp_path: Path):
    config = TrainingConfig(epochs=1, batch_size=16, photo_repeats=2)
    train(
        tiny_data, tiny_data, tmp_path / "model.pt", config, torch.device("cpu"),
        more_dirs=[tiny_data], photos_dir=tiny_data,
    )
    # Clean, spoiled, extra, one more set and the photos; 32 pictures each.
    assert len(make_validation_set(tiny_data, tiny_data, [tiny_data], tiny_data)) == 5 * 32


def test_shadow_and_noise_change_the_image_but_stay_in_range():
    image = torch.full((3, 96, 96), 0.7)
    torch.manual_seed(0)
    results = [add_shadow_and_noise(image) for _ in range(30)]
    assert all(r.shape == image.shape and r.min() >= 0 and r.max() <= 1 for r in results)
    unchanged = sum(torch.equal(r, image) for r in results)
    assert 0 < unchanged < 20  # about a quarter should stay clean


def test_same_seed_gives_same_model(tiny_data: Path, tmp_path: Path):
    config = TrainingConfig(epochs=2, batch_size=8)
    histories = [train(tiny_data, tiny_data, tmp_path / f"{run}.pt", config, torch.device("cpu")) for run in "ab"]
    assert histories[0] == histories[1]
    first, second = (load_checkpoint(tmp_path / f"{run}.pt")[0] for run in "ab")
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)


def test_checkpoint_gives_identical_predictions(tmp_path: Path):
    model = ShapeCNN(len(ANSWER_NAMES)).eval()
    save_checkpoint(tmp_path / "model.pt", model, {"epoch": 1}, {})
    loaded, details = load_checkpoint(tmp_path / "model.pt")
    images = torch.rand(2, 3, 96, 96)
    assert torch.equal(model(images), loaded(images))
    assert details["result"]["epoch"] == 1


def test_checkpoint_with_other_classes_is_refused(tmp_path: Path):
    model = ShapeCNN(len(ANSWER_NAMES))
    save_checkpoint(tmp_path / "model.pt", model, {}, {})
    changed = torch.load(tmp_path / "model.pt", weights_only=True)
    changed["answer_names"].reverse()
    torch.save(changed, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="train again"):
        load_checkpoint(tmp_path / "model.pt")


def test_not_sure_below_the_threshold():
    unsure = decide(torch.tensor([0.1, 0.1, 0.45, 0.30, 0.05]), threshold=0.8)
    assert unsure.label is None
    assert unsure.best_guess == "square"
    assert unsure.sentence() == "I'm not sure."


def test_not_sure_when_unknown_is_most_likely():
    unknown = decide(torch.tensor([0.01, 0.02, 0.01, 0.01, 0.95]), threshold=0.8)
    assert unknown.label is None
    assert unknown.sentence() == "I'm not sure."


def test_answer_above_the_threshold():
    sure = decide(torch.tensor([0.01, 0.92, 0.03, 0.03, 0.01]), threshold=0.8)
    assert sure.label == "triangle"
    assert sure.sentence() == "I see a triangle. I am 92% confident."


def test_predictor_accepts_any_image_size(tmp_path: Path):
    save_checkpoint(tmp_path / "model.pt", ShapeCNN(len(ANSWER_NAMES)), {}, {})
    predictor = ShapePredictor(tmp_path / "model.pt")
    prediction = predictor.predict(np.zeros((480, 640, 3), dtype=np.uint8))
    assert sum(prediction.probabilities.values()) == pytest.approx(1, abs=1e-5)


def fake_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answers: list) -> ShapePredictor:
    """A predictor whose looks give these (answer number, confidence) pairs in order."""
    save_checkpoint(tmp_path / "model.pt", ShapeCNN(len(ANSWER_NAMES)), {}, {})
    predictor = ShapePredictor(tmp_path / "model.pt")
    looks = iter(answers)

    def look(image: np.ndarray, threshold: float):
        answer, confidence = next(looks)
        probabilities = torch.full((5,), (1 - confidence) / 4)
        probabilities[answer] = confidence
        return decide(probabilities, threshold)

    monkeypatch.setattr(predictor, "_look", look)
    return predictor


def test_a_sure_answer_needs_no_closer_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prediction = fake_network(monkeypatch, tmp_path, [(0, 0.85)]).predict(PICTURE)
    assert prediction.label == "circle" and prediction.view is None


def test_surely_unknown_needs_no_closer_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Closer looks would cut off parts of a star, until it may look like a triangle.
    prediction = fake_network(monkeypatch, tmp_path, [(4, 0.9)]).predict(PICTURE)
    assert prediction.label is None and prediction.best_guess == "unknown"


def test_a_closer_look_must_be_surer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 85% is enough for the whole picture, but not for a closer look.
    looks = [(4, 0.6), (0, 0.85), (1, 0.95)]
    prediction = fake_network(monkeypatch, tmp_path, looks).predict(PICTURE)
    assert prediction.label == "triangle"
    assert prediction.view.shape == (90, 90, 3)  # 75% of the middle 120x120


def test_a_named_drawing_wins_and_an_unknown_one_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drawing = PICTURE[:50, :50]
    monkeypatch.setattr("shape_ai.model.predictor.copy_largest_drawing", lambda image: drawing)
    named = fake_network(monkeypatch, tmp_path, [(1, 0.95)]).predict(PICTURE)
    assert named.label == "triangle" and named.view is drawing
    # Sure that the drawing is unknown: the whole picture still gets its turn.
    whole = fake_network(monkeypatch, tmp_path, [(4, 0.95), (0, 0.9)]).predict(PICTURE)
    assert whole.label == "circle" and whole.view is None


def test_the_first_answer_stays_if_no_look_is_sure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    looks = [(2, 0.5), (0, 0.6), (1, 0.6), (4, 0.7)]
    prediction = fake_network(monkeypatch, tmp_path, looks).predict(PICTURE)
    assert prediction.label is None and prediction.best_guess == "square"


def test_evaluation_counts_add_up(tiny_data: Path):
    dataset = ShapeDataset(tiny_data, "validation")
    result = evaluate(ShapeCNN(len(ANSWER_NAMES)), dataset, threshold=0.0)
    assert sum(map(sum, result.confusion)) == len(dataset)
    called_unknown = sum(row[-1] for row in result.confusion)
    assert result.answered == len(dataset) - called_unknown
    right = sum(result.confusion[i][i] for i in range(4))
    assert result.accuracy == pytest.approx(right / len(dataset))
    assert len(result.mistakes) == len(dataset) - right
    if result.answered:  # none of these pictures is truly unknown
        assert result.answered_accuracy == pytest.approx(right / result.answered)


class FixedOutlines:
    """Stands in for the outline finder, and always gives the same answer."""

    def __init__(self, name: str, confidence: float) -> None:
        self.probabilities = torch.zeros(len(ANSWER_NAMES))
        self.probabilities[ANSWER_NAMES.index(name)] = confidence

    def predict(self, image, has_drawing=False):
        return self.probabilities, np.zeros((160, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    ("whole_picture", "outline", "confidence", "answer"),
    [
        (None, "square", 0.85, "square"),  # nothing was found yet
        (None, "square", 0.70, None),
        ("rectangle", "square", 0.98, "square"),  # a sure outline corrects it
        ("rectangle", "square", 0.90, "rectangle"),
        ("rectangle", "circle", 0.99, "rectangle"),  # only square against rectangle
        ("triangle", "square", 0.99, "triangle"),
    ],
)
def test_when_the_outline_decides(tmp_path, whole_picture, outline, confidence, answer):
    save_checkpoint(tmp_path / "model.pt", ShapeCNN(len(ANSWER_NAMES)), {}, {})
    predictor = ShapePredictor(tmp_path / "model.pt")
    predictor.outlines = FixedOutlines(outline, confidence)
    first = Prediction(whole_picture, whole_picture or "unknown", 0.9, {})
    predictor._look_at_picture = lambda image, threshold: first
    assert predictor.predict(np.zeros((80, 80, 3), dtype=np.uint8)).label == answer
