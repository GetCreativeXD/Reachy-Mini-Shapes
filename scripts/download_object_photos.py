"""Download photos of real objects from Openverse, a search engine for free pictures.

    python scripts/download_object_photos.py
    python scripts/download_object_photos.py --per-object 3 --only circle

Based on Ben's download script, with the same objects and licenses. The changes:

- Several photos per object, because the first result is often the wrong thing.
- It never deletes photos. Run it again to continue where it stopped.
- The list of sources is saved after every photo, so a stop halfway loses nothing.
- Photos come from Openverse's own server, as copies of about 600 pixels.

A photo gets its label from the search words, and those can be wrong: a search for "coin"
may show a pile of coins. So look at every photo before training with it.

The photos go to data/objects/candidates/<shape>/, which git ignores. sources.csv next to it
holds the creator and license of each photo. BY and BY-SA photos ask you to name them.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PROJECT = Path(__file__).resolve().parents[1]
API = "https://api.openverse.org/v1/images/"
LICENSES = "cc0,by,by-sa"
WAIT = 4  # seconds between searches; Openverse allows 20 per minute without an account
LONGEST_WAIT = 120  # stop if the server asks for more than this
HEADERS = {"User-Agent": "python-urllib"}

OBJECTS = {
    "circle": (
        "plate", "wall clock", "coin", "bicycle wheel", "compact disc", "frisbee", "donut",
        "pizza", "frying pan", "tire", "round mirror", "bracelet", "ring", "steering wheel",
        "orange fruit",
    ),
    "rectangle": (
        "book", "smartphone", "laptop computer", "wooden door", "window", "television",
        "cardboard box", "mirror", "picture frame", "brick", "tablet computer",
        "playing card", "license plate", "notebook", "envelope",
    ),
    "square": (
        "sticky note", "square floor tile", "square coaster", "chessboard", "square cracker",
        "square napkin", "square picture frame", "square window", "square box", "Rubik cube",
        "square cushion", "post-it note", "square plate", "square clock", "square canvas",
    ),
    "triangle": (
        "yield road sign", "pizza slice", "set square ruler", "triangular flag", "nacho chip",
        "triangular sandwich", "guitar pick", "pyramid", "roof gable", "triangular pennant",
        "triangular road sign", "musical triangle instrument", "triangular sail",
        "triangular ruler", "triangular prism",
    ),
}

FIELDS = (
    "file", "shape", "object", "title", "creator", "license", "license_url", "source_page",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download photos of real objects.")
    parser.add_argument("--per-object", type=int, default=8, help="photos per object")
    parser.add_argument("--only", choices=tuple(OBJECTS), help="one shape instead of all four")
    parser.add_argument("--save-to", type=Path, default=PROJECT / "data" / "objects")
    args = parser.parse_args()

    sources = args.save_to / "sources.csv"
    args.save_to.mkdir(parents=True, exist_ok=True)
    done = read_sources(sources)
    for shape, names in OBJECTS.items():
        if args.only and shape != args.only:
            continue
        for name in names:
            download_object(args.save_to, sources, done, shape, name, args.per_object)
    print(f"{len(done)} photos in {args.save_to / 'candidates'}")
    print("Now look at every photo. The labels come from the search words only.")


def download_object(
    root: Path, sources: Path, done: set[str], shape: str, name: str, count: int
) -> None:
    """Download the first few photos for one object, except those we already have."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    files = [f"candidates/{shape}/{slug}_{number:02d}.jpg" for number in range(count)]
    if all(file in done for file in files):
        return
    print(f"{shape}: {name}", flush=True)
    query = urlencode({"q": name, "license": LICENSES, "page_size": 20})
    answer = fetch(f"{API}?{query}")
    results = json.loads(answer)["results"] if answer else []
    for file, result in zip(files, results):
        if file in done:
            continue
        photo = fetch(f"{API}{result['id']}/thumb/")
        if photo is None:
            print(f"  could not download {file}")
            continue
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(photo)
        add_source(sources, {
            "file": file, "shape": shape, "object": name,
            "title": result.get("title") or "", "creator": result.get("creator") or "",
            "license": f"{result.get('license')} {result.get('license_version') or ''}".strip(),
            "license_url": result.get("license_url") or "",
            "source_page": result.get("foreign_landing_url") or "",
        })
        done.add(file)
    time.sleep(WAIT)


def fetch(url: str, tries: int = 4) -> bytes | None:
    """Return what is at this address, or None. If the server is busy, wait and try again."""
    for attempt in range(tries):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=45) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429:  # 429 means "too many requests, wait"
                print(f"  the server answered {error.code}")
                return None
            seconds = seconds_to_wait(error)
            if seconds > LONGEST_WAIT:
                raise SystemExit(
                    f"Openverse asks us to wait {seconds / 3600:.1f} hours. Your photos so far "
                    "are saved. Run the same command again after that."
                )
            print(f"  the server is busy, waiting {seconds} seconds")
            time.sleep(seconds)
        except (URLError, TimeoutError) as error:
            print(f"  no connection ({error}), trying again")
            time.sleep(5)
    return None


def seconds_to_wait(error: HTTPError) -> int:
    """Read the waiting time from the server's answer, such as "available in 35 seconds"."""
    found = re.search(r"available in (\d+) second", error.read().decode(errors="replace"))
    return int(found.group(1)) + 1 if found else 30


def read_sources(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as file:
        return {row["file"] for row in csv.DictReader(file)}


def add_source(path: Path, row: dict[str, str]) -> None:
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
