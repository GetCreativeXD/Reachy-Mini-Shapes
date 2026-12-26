"""Make random steps repeatable.

Training is full of random choices: the network's first weights, the order of
the images, the augmentations. Computers make "random" numbers with a formula
that starts from a number called the seed. Same seed, same sequence. That lets
you change one setting and know the change caused the new result, not luck.
"""

import random

import numpy as np
import torch

DEFAULT_SEED = 42  # Any number works. What matters is keeping it the same.


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix Python's, NumPy's and PyTorch's random numbers. Call it once, first.

    Results repeat exactly on the same computer with the same package versions.
    A different processor can round differently and end up slightly different.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # covers the CPU and any graphics card
    # Some operations have a faster version that is not repeatable. Avoid those.
    torch.use_deterministic_algorithms(True)
