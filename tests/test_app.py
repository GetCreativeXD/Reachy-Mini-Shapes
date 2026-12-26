"""Checks for the application. Most use small fakes, so each part is tested alone."""

import json
import logging
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from shape_ai.app.build import AppConfig, build_app
from shape_ai.app.outputs import ConsoleOutput, JsonOutput
from shape_ai.app.pipeline import ShapeApp
from shape_ai.app.responses import FixedResponses
from shape_ai.app.result import ShapeResult
from shape_ai.data.config import ANSWER_NAMES, CLASS_NAMES
from shape_ai.model.checkpoint import save_checkpoint
from shape_ai.model.network import ShapeCNN
from shape_ai.model.predictor import Prediction, decide
from shape_ai.search.embeddings import embed_image, model_fingerprint
from shape_ai.search.store import EmbeddingStore, Example, Match
from shape_ai.sources import ImageSource, SourceError, UnreadableImageError

SCRIPT = Path(__file__).parents[1] / "scripts" / "run_app.py"
PICTURE = np.zeros((12, 16, 3), np.uint8)
PICTURE[3:9, 4:12] = 255  # a white block, because a blank picture has an empty embedding
SURE = decide(torch.tensor([0.02, 0.94, 0.02, 0.01, 0.01]), threshold=0.8)
UNSURE = decide(torch.tensor([0.10, 0.10, 0.45, 0.30, 0.05]), threshold=0.8)
SQUARES = [Match(Example("square.png", "square", "outlined_square"), 0.99)] * 5


class FakeClassifier:
    def __init__(self, prediction: Prediction) -> None:
        self.prediction = prediction

    def predict(self, image: np.ndarray) -> Prediction:
        return self.prediction


class FakeFinder:
    def find(self, image: np.ndarray) -> list[Match]:
        return SQUARES


class FakeCamera(ImageSource):
    """Gives the listed items in turn, then goes on forever. Errors are raised."""

    name = "fake camera"

    def __init__(self, *items: np.ndarray | Exception) -> None:
        self.items = list(items)

    def read(self) -> np.ndarray:
        item = self.items.pop(0) if self.items else PICTURE
        if isinstance(item, Exception):
            raise item
        return item


class Recorder:
    """An output that remembers results. Speech will plug in at the same place."""

    def __init__(self) -> None:
        self.results: list[ShapeResult] = []

    def show(self, result: ShapeResult) -> None:
        self.results.append(result)


def app_that_says(prediction: Prediction, finder: FakeFinder | None = None) -> ShapeApp:
    return ShapeApp(FakeClassifier(prediction), FixedResponses(), finder)


# --- One picture -------------------------------------------------------------


@pytest.mark.parametrize("name", CLASS_NAMES)
def test_each_shape_has_a_fixed_sentence(name: str):
    prediction = Prediction(name, name, 0.9, {})
    assert FixedResponses().build(prediction) == f"I see a {name}."


def test_not_sure_keeps_the_best_guess_separate():
    result = app_that_says(UNSURE).recognize(PICTURE)
    assert result.shape is None
    assert result.best_guess == "square"
    assert result.message == "I'm not sure."


@pytest.mark.parametrize("prediction", [SURE, UNSURE])
def test_examples_never_change_the_answer(prediction: Prediction):
    # All five examples are squares: against the sure answer, and for the unsure guess.
    alone = app_that_says(prediction).recognize(PICTURE).to_dict()
    helped = app_that_says(prediction, FakeFinder()).recognize(PICTURE).to_dict()
    assert alone.pop("similar_examples") == []
    assert len(helped.pop("similar_examples")) == 5
    assert alone == helped


# --- Many pictures -----------------------------------------------------------


def test_limit_stops_an_endless_camera():
    recorder = Recorder()
    assert app_that_says(SURE).run(FakeCamera(), [recorder], limit=3) == 0
    assert [r.picture for r in recorder.results] == ["fake camera"] * 3


def test_a_damaged_picture_is_reported_and_skipped(caplog: pytest.LogCaptureFixture):
    recorder = Recorder()
    camera = FakeCamera(UnreadableImageError("damaged"), PICTURE)
    assert app_that_says(SURE).run(camera, [recorder], limit=2) == 1
    assert len(recorder.results) == 1
    assert "damaged" in caplog.text


def test_a_broken_camera_stops_the_run():
    with pytest.raises(SourceError, match="unplugged"):
        app_that_says(SURE).run(FakeCamera(SourceError("unplugged")), [Recorder()])


# --- Outputs -----------------------------------------------------------------


def test_json_output_can_be_read_back(capsys: pytest.CaptureFixture[str]):
    JsonOutput().show(app_that_says(SURE, FakeFinder()).recognize(PICTURE, "a.png"))
    answer = json.loads(capsys.readouterr().out)
    assert answer["picture"] == "a.png"
    assert answer["shape"] == "triangle"
    assert answer["confidence"] == 0.94
    assert answer["message"] == "I see a triangle."
    assert answer["similar_examples"][0] == {
        "path": "square.png",
        "label": "square",
        "kind": "outlined_square",
        "similarity": 0.99,
    }


def test_console_output_names_the_guess_when_not_sure(capsys: pytest.CaptureFixture[str]):
    ConsoleOutput().show(app_that_says(UNSURE).recognize(PICTURE))
    text = capsys.readouterr().out
    assert "I'm not sure." in text
    assert "Best guess: square, 45.0%" in text


# --- The real parts together, with an untrained model ------------------------


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """A saved model, and a store that holds one picture."""
    model = ShapeCNN(len(ANSWER_NAMES)).eval()
    save_checkpoint(tmp_path / "model.pt", model, {}, {})
    vectors = embed_image(model, PICTURE)[None, :]
    examples = [Example("block.png", "circle", "circle")]
    EmbeddingStore(vectors, examples, model_fingerprint(model), "numpy").save(tmp_path / "store")
    return AppConfig(tmp_path / "model.pt", tmp_path / "store")


def test_real_parts_fit_together(config: AppConfig):
    result = build_app(config).recognize(PICTURE)
    assert result.best_guess in ANSWER_NAMES
    assert result.similar_examples[0].example.path == "block.png"
    assert result.similar_examples[0].similarity == pytest.approx(1, abs=1e-4)


def test_app_works_without_a_store(config: AppConfig, caplog: pytest.LogCaptureFixture):
    app = build_app(AppConfig(config.checkpoint, config.vector_store / "missing"))
    assert "build_vector_store" in caplog.text
    assert app.recognize(PICTURE).similar_examples == ()


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="threshold"):
        AppConfig(Path("m"), Path("s"), threshold=80)
    with pytest.raises(ValueError, match="negative"):
        AppConfig(Path("m"), Path("s"), example_count=-1)


def run_script(monkeypatch: pytest.MonkeyPatch, *arguments: object) -> int:
    """Run scripts/run_app.py as if these words were typed after its name."""
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *map(str, arguments)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return stopped.value.code


def test_script_answers_for_a_folder(
    config: AppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
):
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    Image.fromarray(PICTURE).save(pictures / "a.png")
    (pictures / "b.png").write_text("not a picture")
    Image.fromarray(PICTURE).save(pictures / "c.png")
    model = ("--checkpoint", config.checkpoint, "--store", config.vector_store)

    with caplog.at_level(logging.WARNING):
        assert run_script(monkeypatch, pictures, "--json", *model) == 1  # b.png failed
    answers = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [Path(a["picture"]).name for a in answers] == ["a.png", "c.png"]
    assert "b.png" in caplog.text


def test_script_explains_a_missing_file_and_the_robot(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    model = ("--checkpoint", config.checkpoint, "--store", config.vector_store)
    assert run_script(monkeypatch, "missing.png", *model) == 1
    assert "No such file" in capsys.readouterr().err
    assert run_script(monkeypatch, "--robot", *model) == 1
    assert "not available yet" in capsys.readouterr().err
