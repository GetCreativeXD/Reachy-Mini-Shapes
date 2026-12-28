"""Draw the similar photos next to each other, so a person can check what the search found."""

from collections.abc import Sequence
from pathlib import Path
import zipfile

import cv2
import numpy as np

from shape_ai.search.store import Match

SIDE = 192  # pixels for one photo
LINE = 24  # pixels for the text below it


def draw_examples(matches: Sequence[Match], photos: Path, out: Path) -> bool:
    """photos: the zip file of the photo store. False if there is nothing to draw."""
    if not matches or not photos.exists():
        return False
    tiles = []
    with zipfile.ZipFile(photos) as archive:
        for match in matches:
            data = np.frombuffer(archive.read(match.example.path), np.uint8)
            tiles.append(_tile(cv2.imdecode(data, cv2.IMREAD_COLOR), match))
    out.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out), np.hstack(tiles))


def _tile(photo: np.ndarray, match: Match) -> np.ndarray:
    scale = SIDE / max(photo.shape[:2])
    photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    rows, columns = photo.shape[:2]
    tile = np.full((SIDE + LINE, SIDE, 3), 255, np.uint8)
    top, left = (SIDE - rows) // 2, (SIDE - columns) // 2
    tile[top : top + rows, left : left + columns] = photo
    text = f"{match.example.label} {match.similarity:.2f}"
    cv2.putText(
        tile, text, (4, SIDE + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA
    )
    return tile
