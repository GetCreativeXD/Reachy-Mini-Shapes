"""The neural network itself: a small CNN written from scratch, no pretrained weights."""

import torch
from torch import nn

EMBEDDING_SIZE = 64

# How bright red, green and blue look to a person. The three add up to 1.
RED, GREEN, BLUE = 0.299, 0.587, 0.114


def remove_color(images: torch.Tensor) -> torch.Tensor:
    """Turn (N, 3, H, W) color images into (N, 1, H, W) gray ones with equal contrast.

    Colors in our dataset are random, so they say nothing about the shape. Our
    first network received the colors, was distracted by them, and stayed at
    chance level (about 25%). See "What went wrong first" in docs/cnn.md.

    Subtracting the average and dividing by the spread then gives a dark, dull
    picture and a bright, vivid one the same scale.
    """
    weights = images.new_tensor([RED, GREEN, BLUE]).view(1, 3, 1, 1)
    gray = (images * weights).sum(dim=1, keepdim=True)
    average = gray.mean(dim=(2, 3), keepdim=True)
    spread = gray.std(dim=(2, 3), keepdim=True)
    return (gray - average) / (spread + 0.05)  # 0.05: never divide by almost zero


def conv_block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Look for small patterns, then halve the image size.

    Conv2d       slides 3x3 filters over the image. Training decides what each
                 filter looks for (an edge, a corner, a curve...).
    BatchNorm2d  keeps the numbers in a steady range, so training is stable.
    ReLU         replaces negatives with 0. Without a non-linear step like this,
                 many layers would be no more powerful than one.
    MaxPool2d    keeps the strongest value in every 2x2 area. The image shrinks,
                 so the next block's 3x3 filters cover more of the picture.
    """
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ShapeCNN(nn.Module):
    """RGB image in, one score per class out.

    Shapes of the data, for a batch of N images of 96x96 pixels:

        (N, 3, 96, 96)   the color images, values 0..1
        (N, 1, 96, 96)   after remove_color
        (N, 16, 48, 48)  after block 1: edges
        (N, 32, 24, 24)  after block 2: corners and curves
        (N, 64, 12, 12)  after block 3: parts of shapes
        (N, 64, 6, 6)    after block 4: whole shapes
        (N, 64)          the embedding: averaged over all positions
        (N, 4)           one score ("logit") per class

    The words on the right are the usual intuition for what the blocks learn,
    not something we told the network or measured.
    """

    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            conv_block(64, EMBEDDING_SIZE),
        )
        # Dropout hides a random 20% of the embedding during training, so the
        # network cannot lean on a single number. It is off during prediction.
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(EMBEDDING_SIZE, class_count)

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Summarize each image as 64 numbers.

        Averaging over all positions means it matters little where in the image
        the shape is. A later stage can store these numbers for similarity search.
        """
        return self.blocks(remove_color(images)).mean(dim=(2, 3))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw scores. Softmax turns them into probabilities; see predictor.py."""
        return self.classifier(self.dropout(self.embed(images)))


def count_parameters(model: nn.Module) -> int:
    """How many numbers training can adjust."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
