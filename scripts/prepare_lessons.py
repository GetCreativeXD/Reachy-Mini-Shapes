"""Make extra lessons for the sentence writer: people who hold something up to the camera.

    python scripts/prepare_lessons.py --coco data/coco

Everyday photos rarely look like a webcam picture. This script glues things from COCO photos
into a hand in front of a face (src/shape_ai/data/held_things.py), so that the true sentence is
known. CLIP looks at each picture, and what it sees goes to data/lessons/held. Then run
scripts/train_writer.py with --lessons. See docs/descriptions.md.

It needs data/backgrounds (scripts/download_open_images.py) and the COCO files
annotations/instances_train2017.json and annotations/captions_train2017.json.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from urllib.request import urlopen
import zipfile

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.data.held import load_photos  # noqa: E402
from shape_ai.data.held_things import PRINTS, THINGS, CutOut, make_held_thing  # noqa: E402
from shape_ai.describe.eyes import Clip, load_clip, prepare  # noqa: E402
from shape_ai.describe.names import NameGuesser  # noqa: E402
from shape_ai.describe.pieces import WordCutter  # noqa: E402

SERVER = "https://s3.amazonaws.com/images.cocodataset.org/train2017"
PER_KIND = 160  # cut-outs of each kind of thing
SMALLEST_SIDE, SMALLEST_AREA = 45, 9000  # pixels; smaller things would look blurred
THIN = {"knife", "fork", "spoon", "toothbrush", "remote", "scissors", "umbrella", "tie"}
SEED = 5


def choose_things(instances: Path) -> list[tuple[str, dict]]:
    """Whole things with a clean outline, at most PER_KIND of each kind."""
    data = json.loads(instances.read_text())
    kinds = {kind["id"]: kind["name"] for kind in data["categories"]}
    sizes = {image["id"]: (image["width"], image["height"]) for image in data["images"]}
    found = defaultdict(list)
    for thing in data["annotations"]:
        kind = kinds[thing["category_id"]]
        if kind not in THINGS and kind not in PRINTS:
            continue
        x, y, w, h = thing["bbox"]
        width, height = sizes[thing["image_id"]]
        if (
            # Two outlines mean that something else stands in front of it.
            thing["iscrowd"] or len(thing["segmentation"]) != 1
            or min(w, h) < SMALLEST_SIDE or w * h < SMALLEST_AREA
            # At the edge of the photo, a part of it is missing.
            or x < 3 or y < 3 or x + w > width - 3 or y + h > height - 3
            or (thing["area"] < 0.3 * w * h and kind not in THIN)
        ):
            continue
        found[kind].append(thing)
    mix = np.random.default_rng(SEED)
    return [
        (kind, things[row]) for kind, things in sorted(found.items())
        for row in mix.permutation(len(things))[:PER_KIND]
    ]


def cut_out(chosen: tuple[str, dict]) -> CutOut | None:
    """Download the photo and keep only the thing; everything else becomes transparent."""
    kind, thing = chosen
    try:
        with urlopen(f"{SERVER}/{thing['image_id']:012d}.jpg", timeout=30) as reply:
            photo = cv2.imdecode(np.frombuffer(reply.read(), np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None  # one photo less does not matter
    mask = np.zeros(photo.shape[:2], np.uint8)
    outline = np.array(thing["segmentation"][0]).reshape(-1, 2).round().astype(np.int32)
    cv2.fillPoly(mask, [outline], 255)
    # One pixel smaller, so that no edge of the old background comes along.
    mask = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (0, 0), 0.8)
    x, y, w, h = (int(number) for number in thing["bbox"])
    picture = np.dstack([cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), mask])
    return CutOut(kind, picture[y : y + h + 1, x : x + w + 1].copy())


def keep_clear_ones(clip: Clip, cut_outs: list[CutOut]) -> list[CutOut]:
    """Leave out what CLIP does not recognize: half a knife would teach nonsense."""
    kinds = sorted({one.kind for one in cut_outs})
    guesser = NameGuesser(clip, WordCutter(), kinds)
    clear = []
    for start in tqdm(range(0, len(cut_outs), 32), desc="checking cut-outs"):
        some = cut_outs[start : start + 32]
        with torch.no_grad():
            meanings = clip.picture_meaning(
                clip.look(torch.stack([prepare(on_gray(one.picture)) for one in some]))
            )
        best = (meanings @ guesser.meanings.T).topk(2).indices.tolist()
        clear += [one for one, row in zip(some, best) if one.kind in {kinds[i] for i in row}]
    return clear


def on_gray(picture: np.ndarray) -> np.ndarray:
    """In the middle of a gray square, so that prepare() cuts nothing off."""
    rows, columns = picture.shape[:2]
    side = int(1.15 * max(rows, columns))
    square = np.full((side, side, 3), 128, np.uint8)
    top, left = (side - rows) // 2, (side - columns) // 2
    share = picture[..., 3:] / 255
    square[top : top + rows, left : left + columns] = picture[..., :3] * share + 128 * (1 - share)
    return square


def save_cut_outs(cut_outs: list[CutOut], file: Path) -> None:
    with zipfile.ZipFile(file, "w") as archive:
        for number, one in enumerate(cut_outs):
            png = cv2.imencode(".png", cv2.cvtColor(one.picture, cv2.COLOR_RGBA2BGRA))[1]
            archive.writestr(f"{one.kind}/{number:05d}.png", png.tobytes())


def load_cut_outs(file: Path) -> list[CutOut]:
    cut_outs = []
    with zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            png = np.frombuffer(archive.read(name), np.uint8)
            picture = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
            cut_outs.append(CutOut(name.split("/")[0], picture))
    return cut_outs


def main() -> None:
    parser = argparse.ArgumentParser(description="Make lessons about held things.")
    parser.add_argument("--coco", type=Path, default=PROJECT / "data" / "coco")
    parser.add_argument("--backgrounds", type=Path, default=PROJECT / "data" / "backgrounds")
    parser.add_argument("--clip", type=Path, default=PROJECT / "models" / "clip" / "ViT-B-32.pt")
    parser.add_argument("--save-to", type=Path, default=PROJECT / "data" / "lessons")
    parser.add_argument("--count", type=int, default=16_000, help="how many pictures")
    args = parser.parse_args()

    clip = load_clip(args.clip)
    folder = args.save_to / "held"
    folder.mkdir(parents=True, exist_ok=True)
    saved = args.save_to / "cut_outs.zip"
    if not saved.exists():
        chosen = choose_things(args.coco / "annotations" / "instances_train2017.json")
        with ThreadPoolExecutor(24) as workers:  # many small downloads at the same time
            found = list(tqdm(workers.map(cut_out, chosen), "downloading", len(chosen)))
        save_cut_outs(keep_clear_ones(clip, [one for one in found if one]), saved)
    cut_outs = load_cut_outs(saved)
    things = [one for one in cut_outs if one.kind in THINGS]
    prints = [one for one in cut_outs if one.kind in PRINTS]
    print(f"{len(things)} things and {len(prints)} prints")

    photos = load_photos(args.backgrounds)["train"]
    rng = np.random.default_rng(SEED)
    seen = np.lib.format.open_memmap(
        folder / "seen.npy", "w+", np.float16, (args.count, 50, 768)
    )
    sentences = []
    for start in tqdm(range(0, args.count, 32), desc="held things"):
        made = [
            make_held_thing(rng, photos, things, prints)
            for _ in range(min(32, args.count - start))
        ]
        views = torch.stack([prepare(picture) for picture, _, _ in made])
        with torch.autocast("cpu", torch.bfloat16):
            seen[start : start + len(made)] = clip.look(views).float().numpy()
        sentences += [some for _, _, some in made]
    (folder / "sentences.json").write_text(json.dumps(sentences))


if __name__ == "__main__":
    main()
