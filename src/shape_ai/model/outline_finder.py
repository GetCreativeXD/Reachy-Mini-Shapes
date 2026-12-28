"""Find the object that is held up, and name the shape of its outline.

A game case has a print full of lines, fingers on its edge, and a room behind it. All of
that distracts ShapeCNN. So two small networks of our own split the question in two:

    picture -> OutlineNet   -> outline       "which pixels belong to the object?"
    outline -> OutlineJudge -> "rectangle"   "what shape is this outline?"

ShapePredictor asks them only when ShapeCNN found no shape. Train both with
scripts/train_outline_finder.py. See docs/outline_finder.md.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from shape_ai.data.config import ANSWER_NAMES
from shape_ai.data.preprocess import center_square

VIEW_SIZE = 128  # the network looks at the middle square of the picture, at this size
MIN_AREA = 0.03  # an object must cover at least this share of the view
BORDER = 16  # pixels added on every side for the look from further away
ZOOM = 1.8  # the closer view is this many times as large as the object
SAME_OBJECT = 0.6  # how much the masks of both looks must overlap
BODY_SHARE = 0.5  # loose bits narrower than half the object are cut off
OUTLINE_SIZE = 64  # size of the cut-out outline that the judge sees

# When is an object a sheet of paper? Chosen on the validation pictures.
PAPER_MAX_STEP = 4.0  # brightness change from one pixel to the next that still is smooth
PAPER_MIN_SMOOTH = 0.75  # share of the object that is smooth
PAPER_MIN_LIGHT = 0.6  # brightness, compared with the brightest parts of the picture
PAPER_MAX_COLOR = 75  # 0 is gray, 255 a pure color
PAPER_SQUARE = 0.97  # an outline that is this surely square is a box, not a page

CHANNELS = (32, 48, 96, 128, 160)


def double_conv(channels_in: int, channels_out: int) -> nn.Sequential:
    """Two rounds of "look for small patterns". See conv_block in network.py."""
    parts: list[nn.Module] = []
    for start in (channels_in, channels_out):
        parts += [
            nn.Conv2d(start, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
        ]
    return nn.Sequential(*parts)


class OutlineNet(nn.Module):
    """RGB picture in, one score per pixel out: above 0 means "part of the object".

    This design is called a U-Net. On the way down the picture shrinks, so the network
    sees larger parts of it: "a person holds something here". On the way up it grows
    again. At each size it also gets the numbers from the way down, which still know
    exactly where the edges are.
    """

    def __init__(self) -> None:
        super().__init__()
        # Halve the picture at once. This makes training about four times faster.
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(24), nn.ReLU()
        )
        self.down = nn.ModuleList(
            double_conv(a, b) for a, b in zip((24, *CHANNELS[:-1]), CHANNELS)
        )
        self.up = nn.ModuleList(
            double_conv(CHANNELS[i] + CHANNELS[i - 1], CHANNELS[i - 1])
            for i in range(len(CHANNELS) - 1, 0, -1)
        )
        self.out = nn.Conv2d(CHANNELS[0], 1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        average = images.mean(dim=(2, 3), keepdim=True)
        spread = images.std(dim=(1, 2, 3), keepdim=True)
        x = self.stem((images - average) / (spread + 0.05))
        kept = []
        for level, block in enumerate(self.down):
            x = block(x if level == 0 else nn.functional.max_pool2d(x, 2))
            kept.append(x)
        for block, same_size in zip(self.up, kept[-2::-1]):
            larger = nn.functional.interpolate(x, scale_factor=2.0)
            x = block(torch.cat([larger, same_size], dim=1))
        return nn.functional.interpolate(
            self.out(x), scale_factor=2.0, mode="bilinear", align_corners=False
        )


class OutlineJudge(nn.Sequential):
    """Name the shape of a found outline: one score per answer, like ShapeCNN but smaller.

    ShapeCNN learned from clean shapes. The outlines we find have rough edges, dents where
    fingers were, and round corners, and it was unsure about many of them. This network
    learned from such outlines, so it also knows the bad ones that deserve "unknown".
    """

    def __init__(self) -> None:
        blocks = [
            nn.Sequential(*double_conv(a, b), nn.MaxPool2d(2))
            for a, b in zip((2, 16, 32, 64), (16, 32, 64, 96))
        ]
        super().__init__(
            *blocks, nn.Flatten(), nn.Dropout(0.3), nn.Linear(96 * 4 * 4, len(ANSWER_NAMES))
        )


class OutlineFinder:
    """Load both networks once, then use them on as many pictures as you like."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"no outline finder at {path}")
        # weights_only=True refuses files that try to run code while loading.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.net, self.judge = OutlineNet(), OutlineJudge()
        self.net.load_state_dict(saved["finder"])
        self.judge.load_state_dict(saved["judge"])
        self.net.eval()
        self.judge.eval()

    def predict(
        self, image: np.ndarray, has_drawing: bool = False
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        """Return the five probabilities and a picture of the outline, or None.

        has_drawing: a pen drawing was found in the picture. If the object is the paper it
        is on, the answer is None: people ask about the drawing, not about the page.
        """
        found = find_closely(self.net, image)
        if found is None:
            return None
        view, certainty, mask = found
        outline = cut_out(certainty, mask)
        probabilities = self._judge(outline)
        if has_drawing and looks_like_paper(view, mask):
            # Pages are hardly ever square. A light square box with a logo on it is common.
            if probabilities[ANSWER_NAMES.index("square")] < PAPER_SQUARE:
                return None
        return probabilities, draw_silhouette(outline[1])

    def name_outline(self, certainty: np.ndarray, mask: np.ndarray) -> str:
        """The most likely shape of an outline from find_object()."""
        return ANSWER_NAMES[int(self._judge(cut_out(certainty, mask)).argmax())]

    def _judge(self, outline: np.ndarray) -> torch.Tensor:
        batch = torch.from_numpy(outline).unsqueeze(0).float() / 255
        with torch.no_grad():
            return self.judge(batch).softmax(dim=1)[0]


def shrink_view(image: np.ndarray) -> np.ndarray:
    """The middle square of the picture, as small as the network wants it."""
    return cv2.resize(center_square(image), (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA)


def find_object(net: OutlineNet, view: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return how certain each pixel is (0 to 1), and the mask of the largest object.

    The network looks three times: at the picture, at its mirror image, and from a little
    further away. The average is steadier than one look.
    """
    certainty = np.mean(_three_looks(net, view), axis=0)
    mask = _largest_area(certainty > 0.5)
    if mask is None or mask.mean() < MIN_AREA:
        return None
    return certainty, mask


def find_closely(
    net: OutlineNet, image: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Find the object, then zoom in on it and find it again, for a sharper outline.

    Returns the view that was used, how certain each pixel is, and the mask. The second look
    only counts when it finds the same object. A small object has few pixels in the first.
    """
    square = center_square(image)
    view = shrink_view(square)
    found = find_object(net, view)
    if found is None:
        return None
    rows, columns = np.nonzero(keep_main_body(found[1]))
    scale = len(square) / VIEW_SIZE
    side = min(len(square), round(ZOOM * scale * max(np.ptp(rows), np.ptp(columns))))
    # Keep the closer view inside the picture.
    left, top = (
        int(np.clip((places.min() + places.max()) / 2 * scale - side / 2, 0, len(square) - side))
        for places in (columns, rows)
    )
    close_view = shrink_view(square[top : top + side, left : left + side])
    close = find_object(net, close_view)
    if close is not None:
        # The first mask, cut and enlarged in the same way, should show the same object.
        move = np.float32([
            [VIEW_SIZE / side * scale, 0, -left * VIEW_SIZE / side],
            [0, VIEW_SIZE / side * scale, -top * VIEW_SIZE / side],
        ])
        size = (VIEW_SIZE, VIEW_SIZE)
        first = cv2.warpAffine(found[1].astype(np.float32), move, size) > 0.5
        if (first & close[1]).sum() >= SAME_OBJECT * (first | close[1]).sum():
            return close_view, *close
    return view, *found


def looks_like_paper(view: np.ndarray, mask: np.ndarray) -> bool:
    """Is the object light, pale and smooth? Printed covers are busy, so they are not."""
    inside = cv2.erode(mask.astype(np.uint8), np.ones((13, 13), np.uint8), borderValue=0) > 0
    if inside.sum() < 50:
        return False
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY).astype(np.float32)
    steps = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8
    smooth = (steps[inside] < PAPER_MAX_STEP).mean() >= PAPER_MIN_SMOOTH
    light = np.median(gray[inside]) >= PAPER_MIN_LIGHT * np.percentile(gray, 95)
    colorfulness = cv2.cvtColor(view, cv2.COLOR_RGB2HSV)[..., 1]
    return bool(smooth and light and np.median(colorfulness[inside]) <= PAPER_MAX_COLOR)


def cut_out(certainty: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return two pictures of the object, large and in the middle: (2, 64, 64).

    The first shows it as it was found, the second only its main body, see keep_main_body.
    255 means "surely the object", 0 "surely not", and values between show doubts. The main
    body decides the size and position, so a lamp above the object does not shift it.
    """
    # Keep the soft edge of this object, but nothing of other objects.
    near = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    body = keep_main_body(mask)
    rows, columns = np.nonzero(body)
    scale = OUTLINE_SIZE / (1.4 * max(np.ptp(rows), np.ptp(columns), 1))
    middle = OUTLINE_SIZE / 2
    move = np.float32([
        [scale, 0, middle - scale * (columns.min() + columns.max()) / 2],
        [0, scale, middle - scale * (rows.min() + rows.max()) / 2],
    ])
    pictures = [np.where(area, certainty, 0).astype(np.float32) for area in (near, body)]
    size = (OUTLINE_SIZE, OUTLINE_SIZE)
    return np.stack([(cv2.warpAffine(p, move, size) * 255).astype(np.uint8) for p in pictures])


def keep_main_body(mask: np.ndarray) -> np.ndarray:
    """Remove loose bits that hang on the object, such as a lamp or a piece of a hand.

    Shaving off a thick layer all around makes the bits disappear and leaves the core of the
    object. Growing the core back by a little more than that layer returns its corners.
    """
    side = math.sqrt(mask.sum())
    layer = max(3, int(BODY_SHARE * side)) | 1  # brushes need an odd size
    edge = layer + 2  # room to work in, so that the picture border does not matter
    area = np.pad(mask.astype(np.uint8), edge)
    core = _largest_area(cv2.erode(area, _disc(layer)) > 0)
    if core is None:
        return mask
    grown = cv2.dilate(core.astype(np.uint8), _disc(layer + 2 * max(1, int(0.05 * side))))
    body = _largest_area((grown > 0) & (area > 0))
    return mask if body is None else body[edge:-edge, edge:-edge]


def _disc(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _three_looks(net: OutlineNet, view: np.ndarray) -> list[np.ndarray]:
    """How certain each pixel is part of the object, 0 to 1, for each look."""
    wide = cv2.copyMakeBorder(view, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_REFLECT)
    wide = cv2.resize(wide, (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA)
    batch = torch.from_numpy(np.stack([view, view[:, ::-1], wide]))
    with torch.no_grad():
        scores = net(batch.permute(0, 3, 1, 2).float() / 255)
    plain, mirrored, far = scores.sigmoid()[:, 0].numpy()
    full = VIEW_SIZE + 2 * BORDER
    far = cv2.resize(far, (full, full))[BORDER:-BORDER, BORDER:-BORDER]
    return [plain, mirrored[:, ::-1], far]


def _largest_area(found: np.ndarray) -> np.ndarray | None:
    """Keep only the largest connected area."""
    count, numbers, facts, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8))
    if count < 2:  # number 0 is the background
        return None
    return numbers == 1 + int(facts[1:, cv2.CC_STAT_AREA].argmax())


def draw_silhouette(outline: np.ndarray, size: int = 160) -> np.ndarray:
    """Draw the outline as a dark shape on a light background, for people and for search."""
    shape = cv2.resize(outline, (size, size)).astype(float) / 255
    return np.repeat((215 - 150 * shape)[..., None], 3, axis=2).astype(np.uint8)
