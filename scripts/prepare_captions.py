"""Get the COCO photos ready for training the writer. Only needed if you train it yourself.

    python scripts/prepare_captions.py --coco data/coco --split val2017
    python scripts/prepare_captions.py --coco data/coco --split train2017

data/coco must hold train2017.zip, val2017.zip and annotations_trainval2017.zip from
https://cocodataset.org (19 GB). See docs/descriptions.md.

CLIP looks at every photo once, and what it saw is saved. The training then reads these
numbers and not the photos, which makes it many times faster. The result needs 9 GB.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.describe.eyes import EYE_WIDTH, PATCHES, load_clip, prepare  # noqa: E402

BATCH = 64


def main() -> None:
    parser = argparse.ArgumentParser(description="Let CLIP look at the COCO photos.")
    parser.add_argument("--coco", type=Path, default=PROJECT / "data" / "coco")
    parser.add_argument("--split", choices=("train2017", "val2017"), required=True)
    parser.add_argument("--clip", type=Path, default=PROJECT / "models" / "clip" / "ViT-B-32.pt")
    args = parser.parse_args()

    with zipfile.ZipFile(args.coco / "annotations_trainval2017.zip") as archive:
        archive.extract(f"annotations/captions_{args.split}.json", args.coco)

    clip = load_clip(args.clip)
    with zipfile.ZipFile(args.coco / f"{args.split}.zip") as photos:
        names = sorted(name for name in photos.namelist() if name.endswith(".jpg"))
        numbers = [int(Path(name).stem) for name in names]
        (args.coco / f"{args.split}_order.json").write_text(json.dumps(numbers))
        # A memmap is a table on the disk that behaves like one in memory.
        table = np.lib.format.open_memmap(
            args.coco / f"{args.split}_seen.npy", "w+", np.float16,
            (len(names), PATCHES, EYE_WIDTH),
        )

        def load(data: bytes) -> torch.Tensor:
            half_size = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            return prepare(cv2.cvtColor(half_size, cv2.COLOR_BGR2RGB))

        def load_batch(start: int) -> torch.Tensor:
            return torch.stack([load(d) for d in read_files(names[start : start + BATCH])])

        def read_files(some: list[str]) -> list[bytes]:
            return [photos.read(name) for name in some]

        # One helper prepares the next photos while CLIP looks at these ones.
        with ThreadPoolExecutor(1) as helper:
            starts = range(0, len(names), BATCH)
            coming = helper.submit(load_batch, 0)
            for start in tqdm(starts, desc=args.split):
                pictures = coming.result()
                if start + BATCH < len(names):
                    coming = helper.submit(load_batch, start + BATCH)
                # bfloat16 rounds the numbers a little, and is much faster on many computers.
                with torch.autocast("cpu", torch.bfloat16):
                    seen = clip.look(pictures)
                table[start : start + len(pictures)] = seen.float().numpy()
        table.flush()


if __name__ == "__main__":
    main()
