"""Every setting of the generated dataset, in one place.

Change a number here, regenerate, and the whole dataset changes with it.
"""

from dataclasses import dataclass

# The position in this tuple is the number the model learns to predict:
# circle = 0, triangle = 1, square = 2, rectangle = 3. Do not reorder it after
# training a model, or the model's answers will get the wrong names.
CLASS_NAMES: tuple[str, ...] = ("circle", "triangle", "square", "rectangle")

# The model has one extra answer for "none of these". It comes last, so the numbers
# of the four real shapes stay the same.
UNKNOWN_NAME: str = "unknown"
ANSWER_NAMES: tuple[str, ...] = (*CLASS_NAMES, UNKNOWN_NAME)

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")

# side ratio = long side / short side. A square is exactly 1.0. If rectangles
# could start at 1.01, some would look identical to squares and even a person
# could not label them. We leave a gap (1.0 to 1.4) with no examples in it.
SQUARE_RATIO: float = 1.0
MIN_RECTANGLE_RATIO: float = 1.4
MAX_RECTANGLE_RATIO: float = 2.5


@dataclass(frozen=True)
class DatasetConfig:
    """The recipe for one dataset. The same recipe always gives the same images."""

    seed: int = 42
    images_per_class: int = 400
    train_fraction: float = 0.70
    validation_fraction: float = 0.15  # whatever is left over becomes the test set

    # Wider than tall, like a camera frame, so preprocessing has real work to do.
    width: int = 160
    height: int = 120
    margin: int = 4  # empty pixels kept between the shape and the image edge

    # Shape size is the square root of its area, in pixels. Every class draws
    # from the same range, so "bigger" is never a clue to the class.
    min_size: float = 32.0
    max_size: float = 56.0

    # Smallest corner allowed in a triangle; avoids needle-thin slivers.
    min_triangle_angle: float = 45.0

    # Minimum brightness gap (0-255) between shape and background.
    min_contrast: float = 60.0

    # Strength of the random speckle, as a standard deviation (0-255 scale).
    max_noise: float = 12.0

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be 0 or greater")
        if min(self.split_counts().values()) < 1:
            raise ValueError("every split needs at least one image per class")

    def split_counts(self) -> dict[str, int]:
        """Number of images per class in each split."""
        train = round(self.images_per_class * self.train_fraction)
        validation = round(self.images_per_class * self.validation_fraction)
        return {
            "train": train,
            "validation": validation,
            "test": self.images_per_class - train - validation,
        }
