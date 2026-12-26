"""Tests for the seed helper. Run with: python -m pytest tests/test_seed.py"""

import random

import numpy as np
import pytest
import torch

from shape_ai.seed import set_seed


@pytest.fixture(autouse=True)
def restore_torch_setting():
    """set_seed changes a PyTorch-wide setting; undo it for the other tests."""
    before = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(before)


def draw_numbers() -> list[float]:
    """Take one random number from each of the three libraries."""
    return [random.random(), float(np.random.rand()), float(torch.rand(1))]


def test_same_seed_repeats_every_library():
    set_seed(7)
    first = draw_numbers()
    set_seed(7)
    assert draw_numbers() == first


def test_different_seed_changes_every_library():
    set_seed(7)
    first = draw_numbers()
    set_seed(8)
    assert all(a != b for a, b in zip(first, draw_numbers()))
