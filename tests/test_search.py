"""Checks for the similarity search. No trained model or dataset is needed."""

from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import torch

from shape_ai.data.config import ANSWER_NAMES
from shape_ai.model.network import EMBEDDING_SIZE, ShapeCNN
from shape_ai.model.predictor import decide
from shape_ai.search.embeddings import embed_batch, embed_image, model_fingerprint, normalize
from shape_ai.search.evidence import compare
from shape_ai.search import store as store_module
from shape_ai.search.store import ENGINES, EmbeddingStore, Example, Match


def example(label: str) -> Example:
    return Example(path=f"{label}.png", label=label, kind=label)


@pytest.fixture(params=ENGINES)
def small_store(request: pytest.FixtureRequest) -> EmbeddingStore:
    """Three arrows on a sheet of paper: pointing right, up, and in between."""
    vectors = normalize(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    names = ["circle", "triangle", "square"]
    return EmbeddingStore(vectors, [example(n) for n in names], "model-a", request.param)


def test_best_match_comes_first(small_store: EmbeddingStore):
    matches = small_store.search(normalize(np.array([[5.0, 0.1]]))[0], count=3)
    assert [m.example.label for m in matches] == ["circle", "square", "triangle"]
    assert matches[0].similarity == pytest.approx(1, abs=0.001)
    assert matches[1].similarity == pytest.approx(0.72, abs=0.01)


def test_asking_for_too_many_returns_all(small_store: EmbeddingStore):
    assert len(small_store.search(small_store.vectors[0], count=50)) == 3


def test_a_mac_never_uses_faiss(monkeypatch: pytest.MonkeyPatch):
    # FAISS and PyTorch together stop Python on a Mac ("OMP: Error #15").
    monkeypatch.setattr(sys, "platform", "darwin")
    on_a_mac = runpy.run_path(store_module.__file__)
    assert on_a_mac["ENGINES"] == ("numpy",)
    assert on_a_mac["DEFAULT_ENGINE"] == "numpy"


@pytest.mark.skipif("faiss" not in ENGINES, reason="FAISS is not used on a Mac")
def test_faiss_and_numpy_find_the_same():
    vectors = normalize(np.random.default_rng(0).normal(size=(500, 32)))
    examples = [example(str(row)) for row in range(500)]
    by_faiss, by_numpy = (
        EmbeddingStore(vectors, examples, "m", engine).search_many(vectors[:20] + 0.01, 5)
        for engine in ENGINES
    )
    for a, b in zip(by_faiss, by_numpy):
        assert [m.example for m in a] == [m.example for m in b]
        assert [m.similarity for m in a] == pytest.approx([m.similarity for m in b], abs=1e-5)


def test_save_and_load(small_store: EmbeddingStore, tmp_path: Path):
    small_store.save(tmp_path)
    loaded = EmbeddingStore.load(tmp_path, "model-a", "numpy")
    assert loaded.examples == small_store.examples
    assert np.array_equal(loaded.vectors, small_store.vectors)


def test_store_from_another_model_is_refused(small_store: EmbeddingStore, tmp_path: Path):
    small_store.save(tmp_path)
    with pytest.raises(ValueError, match="different model"):
        EmbeddingStore.load(tmp_path, "model-b")


def test_missing_store_says_what_to_run(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="build_vector_store"):
        EmbeddingStore.load(tmp_path, "model-a")


def test_vectors_must_have_length_one():
    with pytest.raises(ValueError, match="normalize"):
        EmbeddingStore(np.array([[3.0, 4.0]]), [example("circle")], "m")


def test_embeddings_have_length_one_and_ignore_the_batch():
    model = ShapeCNN(len(ANSWER_NAMES))
    images = torch.rand(3, 3, 96, 96)
    together = embed_batch(model, images)
    assert together.shape == (3, EMBEDDING_SIZE)
    assert np.linalg.norm(together, axis=1) == pytest.approx(1, abs=1e-5)
    # An image gets the same embedding alone as in a group.
    assert embed_batch(model, images[1:2])[0] == pytest.approx(together[1], abs=1e-5)
    assert embed_image(model, np.zeros((120, 160, 3), np.uint8)).shape == (EMBEDDING_SIZE,)


def test_fingerprint_changes_with_the_weights():
    model = ShapeCNN(len(ANSWER_NAMES))
    before = model_fingerprint(model)
    assert model_fingerprint(model) == before
    with torch.no_grad():
        model.classifier.bias += 1
    assert model_fingerprint(model) != before


def test_examples_never_change_the_answer():
    prediction = decide(torch.tensor([0.95, 0.02, 0.01, 0.01, 0.01]), threshold=0.8)
    evidence = compare(prediction, [Match(example("square"), 0.99)] * 5)
    assert evidence.prediction is prediction
    assert not evidence.agrees
    assert evidence.sentence().startswith("I see a circle. I am 95% confident.")
    assert "5 square. They do not support" in evidence.sentence()


def test_three_of_five_is_support():
    prediction = decide(torch.tensor([0.95, 0.02, 0.01, 0.01, 0.01]), threshold=0.8)
    names = ["circle", "square", "circle", "square", "circle"]
    assert compare(prediction, [Match(example(n), 0.9) for n in names]).agrees
