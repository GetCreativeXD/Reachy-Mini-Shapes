"""Get CLIP from the internet, and read the numbers ("weights") out of OpenAI's file.

The file is a TorchScript program, a format that the newest PyTorch no longer opens. It is
also just a zip file: one small pickle file that lists the weights by name, and one binary
file per weight. So we open the zip and read only the weights. The program is never run.
"""

import hashlib
import os
from pathlib import Path
import pickle
import shutil
import ssl
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

import numpy as np
import torch

FINGERPRINT = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
ADDRESS = f"https://openaipublic.azureedge.net/clip/models/{FINGERPRINT}/ViT-B-32.pt"


def download(path: Path) -> None:
    """Download CLIP (354 MB), and check that every byte is right before using the file."""
    import certifi  # the list of trusted websites; see speech/transcriber.py

    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    trusted = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE", certifi.where()))
    try:
        with urlopen(ADDRESS, context=trusted, timeout=60) as answer:
            with unfinished.open("wb") as file:
                shutil.copyfileobj(answer, file)
    except (URLError, TimeoutError, ConnectionError) as error:
        raise ConnectionError(f"Could not download CLIP. Is the internet on? ({error})") from error
    with unfinished.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != FINGERPRINT:
            raise ConnectionError("The download of CLIP is damaged. Please try again.")
    unfinished.replace(path)


class _Part:
    """Stands in for every part of OpenAI's program. It only keeps what is inside."""

    def __setstate__(self, inside: dict[str, Any]) -> None:
        self.inside = inside


class _WeightReader(pickle.Unpickler):
    """Reads the list of weights. Pickle files can start programs, so we allow two things:
    a part of the model, and a table of numbers. Anything else is an error."""

    def __init__(self, archive: zipfile.ZipFile, folder: str) -> None:
        super().__init__(archive.open(f"{folder}/data.pkl"))
        self.archive, self.folder = archive, folder

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("__torch__"):
            return _Part
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self._table
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        if module == "torch" and name.endswith("Storage"):
            return name  # the kind of numbers, such as "HalfStorage"
        raise pickle.UnpicklingError(f"unexpected {module}.{name} in the CLIP file")

    def persistent_load(self, place: tuple) -> np.ndarray:
        _, kind, number, *_ = place
        types = {"HalfStorage": np.float16, "FloatStorage": np.float32, "LongStorage": np.int64}
        return np.frombuffer(self.archive.read(f"{self.folder}/data/{number}"), types[kind])

    @staticmethod
    def _table(numbers: np.ndarray, start: int, size: tuple, steps: tuple, *_: Any) -> torch.Tensor:
        flat = torch.from_numpy(numbers.astype(np.float32))
        return flat.as_strided(size, steps, start).contiguous()


def read_weights(path: Path) -> dict[str, torch.Tensor]:
    """All weights in the file, by name, such as "visual.conv1.weight"."""
    with zipfile.ZipFile(path) as archive:
        folder = archive.namelist()[0].split("/")[0]
        return dict(_flatten(_WeightReader(archive, folder).load()))


def _flatten(part: _Part, name: str = ""):
    for key, value in part.inside.items():
        if isinstance(value, _Part):
            yield from _flatten(value, f"{name}{key}.")
        elif isinstance(value, torch.Tensor):
            yield name + key, value
