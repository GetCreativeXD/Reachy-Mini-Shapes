"""CLIP, a ready-made model that knows how well a picture and a sentence fit together.

OpenAI trained CLIP on 400 million pictures with text. It has two halves:

    picture -> eyes   -> 512 numbers --+
                                       +--> how alike are they?
    text    -> reader -> 512 numbers --+

CLIP cannot write. We use its eyes as they are, and train our own network in writer.py to
put into words what they see. Building on a model that somebody else trained is called
transfer learning. Afterwards, CLIP also checks which sentence fits the picture best.

Both halves are Transformers. The eyes cut the picture into 7 x 7 patches. In 12 rounds, every
patch looks at all the others, so a brown patch can find out that it is part of a box.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .clip_file import download, read_weights

PICTURE_SIZE = 224  # CLIP only accepts this size
PATCH = 32
PATCHES = (PICTURE_SIZE // PATCH) ** 2 + 1  # one extra, which sums up the whole picture
EYE_WIDTH = 768  # how many numbers describe one patch
TEXT_WIDTH = 512
TEXT_LENGTH = 77  # the longest text, in pieces of words
PIECES = 49408  # how many different pieces of words CLIP knows
START_PIECE, END_PIECE = PIECES - 2, PIECES - 1

# CLIP saw all its pictures shifted and scaled by these numbers (red, green, blue).
AVERAGE = (0.48145466, 0.4578275, 0.40821073)
SPREAD = (0.26862954, 0.26130258, 0.27577711)


class QuickGELU(nn.Module):
    """A smooth relative of ReLU, exactly as CLIP was trained with it."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class Round(nn.Module):
    """One round: all parts look at each other ("attention"), then each thinks for itself."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, width // 64, batch_first=True)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(width, 4 * width))
        self.mlp.add_module("gelu", QuickGELU())
        self.mlp.add_module("c_proj", nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        seen = self.ln_1(x)
        x = x + self.attn(seen, seen, seen, need_weights=False, attn_mask=hidden)[0]
        return x + self.mlp(self.ln_2(x))


class Rounds(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList(Round(width) for _ in range(12))

    def forward(self, x: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x, hidden)
        return x


class Eyes(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, EYE_WIDTH, PATCH, stride=PATCH, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(EYE_WIDTH))
        self.positional_embedding = nn.Parameter(torch.zeros(PATCHES, EYE_WIDTH))
        self.ln_pre = nn.LayerNorm(EYE_WIDTH)
        self.transformer = Rounds(EYE_WIDTH)
        self.ln_post = nn.LayerNorm(EYE_WIDTH)
        self.proj = nn.Parameter(torch.zeros(EYE_WIDTH, TEXT_WIDTH))

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        patches = self.conv1(pictures).flatten(2).transpose(1, 2)
        summary = self.class_embedding.expand(len(patches), 1, -1)
        x = torch.cat([summary, patches], dim=1) + self.positional_embedding
        return self.transformer(self.ln_pre(x))


class Clip(nn.Module):
    """The names of the parts are those in OpenAI's file, so its weights fit in here."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = Eyes()
        self.token_embedding = nn.Embedding(PIECES, TEXT_WIDTH)
        self.positional_embedding = nn.Parameter(torch.zeros(TEXT_LENGTH, TEXT_WIDTH))
        self.transformer = Rounds(TEXT_WIDTH)
        self.ln_final = nn.LayerNorm(TEXT_WIDTH)
        self.text_projection = nn.Parameter(torch.zeros(TEXT_WIDTH, TEXT_WIDTH))

    @torch.no_grad()  # CLIP is never trained further
    def look(self, pictures: torch.Tensor) -> torch.Tensor:
        """What is where: 50 rows of 768 numbers for each picture. Row 0 is the summary."""
        return self.visual(pictures)

    @torch.no_grad()
    def picture_meaning(self, seen: torch.Tensor) -> torch.Tensor:
        """512 numbers of length 1 for each picture, from the summary row of look()."""
        meaning = self.visual.ln_post(seen[:, 0]) @ self.visual.proj
        return nn.functional.normalize(meaning, dim=-1)

    @torch.no_grad()
    def text_meaning(self, texts: list[list[int]]) -> torch.Tensor:
        """512 numbers of length 1 for each text. A text is a list of piece numbers.

        Multiply two meanings to compare them: the higher the sum, the better they fit.
        """
        length = max(map(len, texts)) + 2
        pieces = torch.zeros(len(texts), length, dtype=torch.long)
        for row, text in zip(pieces, texts):
            row[: len(text) + 2] = torch.tensor([START_PIECE, *text, END_PIECE])
        x = self.token_embedding(pieces) + self.positional_embedding[:length]
        # Each piece may look back, but not at the pieces that come after it.
        hidden = torch.full((length, length), float("-inf")).triu(1)
        x = self.ln_final(self.transformer(x, hidden))
        ends = torch.tensor([len(text) + 1 for text in texts])
        return nn.functional.normalize(
            x[torch.arange(len(texts)), ends] @ self.text_projection, dim=-1
        )


def load_clip(path: Path) -> Clip:
    """Load CLIP, and download it first if the file is not there."""
    if not path.exists():
        print("Downloading CLIP, the eyes for descriptions (354 MB, only once)...")
        download(path)
    weights = read_weights(path)
    clip = Clip()
    clip.load_state_dict({name: weights[name] for name in clip.state_dict()})
    return clip.eval()


def prepare(image: np.ndarray) -> torch.Tensor:
    """An RGB picture of any size becomes the (3, 224, 224) numbers that CLIP expects.

    The picture is squeezed into a square, without bars and without cutting anything off. For
    naming things that does little harm. The exact shape is the job of our ShapeCNN.
    """
    small = cv2.resize(image, (PICTURE_SIZE, PICTURE_SIZE), interpolation=cv2.INTER_AREA)
    numbers = (small.astype(np.float32) / 255 - np.float32(AVERAGE)) / np.float32(SPREAD)
    return torch.from_numpy(numbers).permute(2, 0, 1)
