"""Check the object downloader without using the internet."""

import csv
import io
import json
from pathlib import Path
import sys
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_object_photos as downloader  # noqa: E402


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the internet by a fake one that knows three photos. Returns the requests."""
    urls = []
    found = [{"id": f"id{n}", "title": "A plate", "creator": "Ann", "license": "by",
              "license_version": "4.0"} for n in range(3)]

    def fetch(url: str) -> bytes | None:
        urls.append(url)
        if "?" in url:
            return json.dumps({"results": found}).encode()
        return None if "id1" in url else b"photo"  # the second photo is missing

    monkeypatch.setattr(downloader, "fetch", fetch)
    monkeypatch.setattr(downloader.time, "sleep", lambda seconds: None)
    return urls


def test_saves_photos_and_sources_and_continues(tmp_path: Path, requests: list[str]):
    sources = tmp_path / "sources.csv"
    downloader.download_object(tmp_path, sources, set(), "circle", "wall clock", 3)
    names = sorted(path.name for path in tmp_path.glob("candidates/circle/*"))
    assert names == ["wall-clock_00.jpg", "wall-clock_02.jpg"]
    with sources.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["creator"] for row in rows] == ["Ann", "Ann"]
    assert rows[0]["license"] == "by 4.0"

    # A second run asks only for the photo that is still missing.
    requests.clear()
    done = downloader.read_sources(sources)
    downloader.download_object(tmp_path, sources, done, "circle", "wall clock", 3)
    assert [url for url in requests if "thumb" in url] == [f"{downloader.API}id1/thumb/"]


def test_every_object_has_one_shape():
    names = [name for group in downloader.OBJECTS.values() for name in group]
    assert len(names) == len(set(names)) == 60


def test_stops_when_the_server_asks_for_a_long_wait(monkeypatch: pytest.MonkeyPatch):
    def busy(request, timeout: int):
        answer = io.BytesIO(b'{"detail": "Expected available in 35959 seconds."}')
        raise HTTPError(downloader.API, 429, "Too many requests", {}, answer)

    monkeypatch.setattr(downloader, "urlopen", busy)
    with pytest.raises(SystemExit, match="10.0 hours"):
        downloader.fetch(downloader.API)
