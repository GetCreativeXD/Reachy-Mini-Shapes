"""Ask the trained CNN about one picture. See docs/cnn.md.

    python scripts/predict_cnn.py photo.png
"""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # lets this run without installing

from shape_ai.model.predictor import DEFAULT_THRESHOLD, ShapePredictor  # noqa: E402
from shape_ai.sources import FileSource, SourceError  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one image with the CNN.")
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT / "models" / "shape_cnn.pt"
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    try:
        image = FileSource(args.image).read()
    except SourceError as error:
        raise SystemExit(str(error))
    prediction = ShapePredictor(args.checkpoint, args.threshold).predict(image)
    print(prediction.sentence())
    for name, probability in prediction.probabilities.items():
        print(f"  {name:10} {probability:6.1%}")


if __name__ == "__main__":
    main()
