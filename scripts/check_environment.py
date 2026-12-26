"""Check that Python, PyTorch and the other packages work on this computer.

Run from the project folder:
    python scripts/check_environment.py

The script exits with an error if something is missing, so run it first whenever
the project behaves strangely.
"""

import importlib
import platform
import sys

# The name you import is not always the name you install:
# "pip install opencv-python" gives you "import cv2".
PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "opencv-python": "cv2",
    "numpy": "numpy",
    "pillow": "PIL",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "tqdm": "tqdm",
    "shape_ai (our code)": "shape_ai",
}
if sys.platform != "darwin":  # not used on a Mac; see src/shape_ai/search/store.py
    PACKAGES["faiss-cpu"] = "faiss"


def find_missing_packages() -> list[str]:
    """Import every package, print its version, and return the ones that fail."""
    missing = []
    for install_name, import_name in PACKAGES.items():
        try:
            module = importlib.import_module(import_name)
        except ImportError as error:
            print(f"  MISSING  {install_name}: {error}")
            missing.append(install_name)
        else:
            version = getattr(module, "__version__", "")
            print(f"  ok       {install_name} {version}")
    return missing


def choose_device() -> str:
    """Return the fastest device PyTorch can use: "cuda", "mps" or "cpu"."""
    import torch

    if torch.cuda.is_available():  # NVIDIA graphics card
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon Mac
        return "mps"
    return "cpu"  # Always available, and fast enough for our small images


def tensor_demo(device: str) -> bool:
    """Do one small calculation on the device and check the answer.

    A tensor is a grid of numbers. Images, model weights and predictions are all
    tensors, and "@" (matrix multiplication) is the main operation in a network.
    """
    import torch

    inputs = torch.tensor([[1.0, 2.0]], device=device)  # shape (1, 2)
    weights = torch.tensor([[3.0], [4.0]], device=device)  # shape (2, 1)
    result = inputs @ weights  # 1*3 + 2*4 = 11, shape (1, 1)

    print(f"  [1, 2] @ [3, 4] = {result.item()} (calculated on {result.device})")
    return result.item() == 11.0


def main() -> int:
    """Run every check. Return 0 for success or 1 for failure."""
    print(f"Python {platform.python_version()} on {platform.system()}")

    print("\nPackages")
    if find_missing_packages():
        print("\nFAILED: run  python -m pip install -r requirements.txt")
        return 1

    import torch

    device = choose_device()
    print("\nHardware")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  Device to use:  {device}")

    print("\nTensor test")
    if not tensor_demo(device):
        print("\nFAILED: PyTorch gave a wrong answer")
        return 1

    print("\nEverything works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
