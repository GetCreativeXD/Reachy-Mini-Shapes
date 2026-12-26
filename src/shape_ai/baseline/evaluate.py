"""Turn a list of right and wrong answers into scores."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from shape_ai.baseline.opencv_shapes import UNKNOWN


def confusion_matrix(
    actual: Sequence[str], predicted: Sequence[str], class_names: Sequence[str]
) -> np.ndarray:
    """Count every (true shape, answer) pair.

    Rows are the true shapes. Columns are the answers, with "unknown" last.
    Correct answers land on the diagonal, so anything else is a mistake.
    """
    columns = [*class_names, UNKNOWN]
    matrix = np.zeros((len(class_names), len(columns)), dtype=int)
    for truth, answer in zip(actual, predicted, strict=True):
        matrix[class_names.index(truth), columns.index(answer)] += 1
    return matrix


def score(matrix: np.ndarray, class_names: Sequence[str]) -> dict:
    """Compute accuracy, plus precision and recall for each shape.

    Recall:    of all real circles, how many did we call a circle?
    Precision: of everything we called a circle, how many really were?
    An "unknown" answer counts as wrong, because every image has a shape.
    """
    correct = np.diag(matrix)  # ignores the extra "unknown" column
    actual_totals = matrix.sum(axis=1)
    answer_totals = matrix.sum(axis=0)[: len(class_names)]
    return {
        "images": int(matrix.sum()),
        "accuracy": float(correct.sum() / matrix.sum()),
        "unknown": int(matrix[:, -1].sum()),
        "per_class": {
            name: {
                "precision": float(correct[i] / max(answer_totals[i], 1)),
                "recall": float(correct[i] / max(actual_totals[i], 1)),
            }
            for i, name in enumerate(class_names)
        },
    }


def format_matrix(matrix: np.ndarray, class_names: Sequence[str]) -> str:
    """Lay the confusion matrix out as a Markdown table."""
    header = ["true \\ answer", *class_names, UNKNOWN]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name, row in zip(class_names, matrix, strict=True):
        lines.append("| " + " | ".join([name, *map(str, row)]) + " |")
    return "\n".join(lines)
