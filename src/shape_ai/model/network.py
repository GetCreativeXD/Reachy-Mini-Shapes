"""The neural network itself: a small CNN written from scratch, no pretrained weights."""

import torch
from torch import nn

EMBEDDING_SIZE = 256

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


def show_lines(gray: torch.Tensor) -> torch.Tensor:
    """Compare every pixel with its surroundings instead of with the whole picture.

    In a photo, a thin pen line is only a little darker than the paper, while a window or a
    dark cupboard differs a lot. After remove_color the line is therefore almost nothing.
    Subtracting the average of the 9x9 pixels around each pixel, and dividing by their
    spread, makes such a line as visible as a strong edge.
    """
    average = nn.functional.avg_pool2d(gray, 9, stride=1, padding=4, count_include_pad=False)
    squares = nn.functional.avg_pool2d(gray**2, 9, stride=1, padding=4, count_include_pad=False)
    spread = (squares - average**2).clamp(min=0).sqrt()
    return (gray - average) / (spread + 0.1)  # 0.1: do not blow up speckle on empty paper


def conv_block(channels_in: int, channels_out: int, layers: int) -> nn.Sequential:
    """Look for small patterns, then halve the image size.

    Conv2d       slides 3x3 filters over the image. Training decides what each
                 filter looks for (an edge, a corner, a curve...).
    BatchNorm2d  keeps the numbers in a steady range, so training is stable.
    ReLU         replaces negatives with 0. Without a non-linear step like this,
                 many layers would be no more powerful than one.
    MaxPool2d    keeps the strongest value in every 2x2 area. The image shrinks,
                 so the next block's 3x3 filters cover more of the picture.

    `layers` is how often the first three are repeated before the pooling.
    """
    parts: list[nn.Module] = []
    for layer in range(layers):
        parts += [
            nn.Conv2d(
                channels_in if layer == 0 else channels_out,
                channels_out,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
        ]
    return nn.Sequential(*parts, nn.MaxPool2d(2))


class ShapeCNN(nn.Module):
    """RGB image in, one score per answer out.

    Shapes of the data, for a batch of N images of 160x160 pixels:

        (N, 3, 160, 160)  the color images, values 0..1
        (N, 2, 160, 160)  the gray picture, and the one that shows thin lines
        (N, 16, 80, 80)   after block 1: edges
        (N, 32, 40, 40)   after block 2: corners and curves
        (N, 64, 20, 20)   after block 3: parts of shapes
        (N, 128, 10, 10)  after block 4: small shapes
        (N, 128, 5, 5)    after block 5: large shapes
        (N, 256)          the embedding: the average and the maximum of each filter
        (N, 5)            one score ("logit") per answer: four shapes and "unknown"

    The words on the right are the usual intuition for what the blocks learn,
    not something we told the network or measured.
    """

    def __init__(self, answer_count: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(2, 16, layers=1),
            conv_block(16, 32, layers=2),
            conv_block(32, 64, layers=2),
            conv_block(64, 128, layers=2),
            conv_block(128, EMBEDDING_SIZE // 2, layers=1),
        )
        # Dropout hides a random 20% of the embedding during training, so the
        # network cannot lean on a single number. It is off during prediction.
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(EMBEDDING_SIZE, answer_count)

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Summarize each image as 256 numbers.

        For each of the 128 filters we keep two facts: the average over all places
        ("how much of this pattern is there?") and the maximum ("is it anywhere?").
        The maximum helps with noise and shadow, which disturb the average. Where in
        the image the shape is matters little to both.

        src/shape_ai/search/ stores these numbers to find similar images.
        """
        gray = remove_color(images)
        found = self.blocks(torch.cat([gray, show_lines(gray)], dim=1))
        return torch.cat([found.mean(dim=(2, 3)), found.amax(dim=(2, 3))], dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return raw scores. Softmax turns them into probabilities; see predictor.py."""
        return self.classifier(self.dropout(self.embed(images)))


def count_parameters(model: nn.Module) -> int:
    """How many numbers training can adjust."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
