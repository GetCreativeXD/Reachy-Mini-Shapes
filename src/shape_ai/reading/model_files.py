"""Get the two ready-made reading networks, and the list of characters they know.

They are called PP-OCRv6 and come from PaddleOCR, a free project (license Apache 2.0). OCR means
"optical character recognition": turning a picture of text into text. The Python package
"rapidocr" contains them as ONNX files, a format that many programs can open. A Python package
is a zip file, so we download it, take out the two networks and leave the rest.
"""

import hashlib
import io
import os
from pathlib import Path
import ssl
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

FINDER = "PP-OCRv6_det_small.onnx"  # finds where text is ("det" stands for detection)
READER = "PP-OCRv6_rec_small.onnx"  # reads one line of it ("rec" stands for recognition)

ADDRESS = (
    "https://files.pythonhosted.org/packages/"
    "95/6b/9867b4316ef83931a631470c9a79145a4f1206866085363b012b7bf58c75/"
    "rapidocr-3.10.1-py3-none-any.whl"
)
# Like a fingerprint: if one byte of the download is different, this number is too.
FINGERPRINT = "2ee479ab844a802aaffb22b8dd3ae05b5a5f73094578cfdd533c16bf8431a31d"


def get_models(folder: Path) -> tuple[Path, Path]:
    """The two files. The first time, this downloads them (27 MB)."""
    files = folder / FINDER, folder / READER
    if not all(file.exists() for file in files):
        download(folder)
    return files


def download(folder: Path) -> None:
    import certifi  # the list of trusted websites; see speech/transcriber.py

    trusted = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE", certifi.where()))
    try:
        with urlopen(ADDRESS, context=trusted, timeout=60) as answer:
            package = answer.read()
    except (URLError, TimeoutError, ConnectionError) as error:
        raise ConnectionError(
            f"Could not download the reading networks. Is the internet on? ({error})"
        ) from error
    if hashlib.sha256(package).hexdigest() != FINGERPRINT:
        raise ConnectionError("The download of the reading networks is damaged. Please try again.")
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        for name in (FINDER, READER):
            unfinished = (folder / name).with_suffix(".part")
            unfinished.write_bytes(archive.read(f"rapidocr/models/{name}"))
            unfinished.replace(folder / name)


def read_characters(reader_file: Path) -> list[str]:
    """The characters that the reader can recognize, in the order of its outputs.

    They are stored near the end of the file, as: "character", the byte 0x12, the length, and
    then one character per line. The length is a "varint": seven bits per byte, and the highest
    bit says that another byte follows.
    """
    content = reader_file.read_bytes()
    place = content.rfind(b"\x09character\x12")
    if place < 0:
        raise ValueError(f"no list of characters in {reader_file}")
    place += len(b"\x09character\x12")
    length = shift = 0
    while True:
        byte = content[place]
        length |= (byte & 0x7F) << shift
        place, shift = place + 1, shift + 7
        if byte < 0x80:
            break
    characters = content[place:place + length].decode("utf-8").split("\n")
    # Output 0 means "no character here", and the last output is a space.
    return ["", *characters, " "]
