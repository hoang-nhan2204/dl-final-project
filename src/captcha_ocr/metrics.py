"""Case-sensitive OCR metrics and assignment-only regression scores on fixed IDs."""

import math

from .tokens import ALPHABET, LABEL_LENGTH


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def regression_metrics(true_ids: list[int], pred_ids: list[int]) -> dict:
    if not true_ids or len(true_ids) != len(pred_ids):
        raise ValueError("Need equal, nonempty ID vectors")
    errors = [a - b for a, b in zip(true_ids, pred_ids)]
    sse = sum(value ** 2 for value in errors)
    mean = sum(true_ids) / len(true_ids)
    sst = sum((value - mean) ** 2 for value in true_ids)
    score = 1 - sse / sst if sst > 0 else None
    return {"MAE": sum(map(abs, errors)) / len(errors), "RMSE": math.sqrt(sse / len(errors)),
            "R2": score, "NSE": score}


def ocr_metrics(truth: list[str], predictions: list[str]) -> dict:
    if not truth or len(truth) != len(predictions):
        raise ValueError("Need equal, nonempty label vectors")
    for label in truth + predictions:
        if len(label) != LABEL_LENGTH or any(char not in ALPHABET for char in label):
            raise ValueError(f"Invalid label/prediction: {label!r}")
    count = len(truth)
    positions = [sum(a[i] == b[i] for a, b in zip(truth, predictions)) / count
                 for i in range(LABEL_LENGTH)]
    ids = [[ALPHABET.index(char) for label in labels for char in label]
           for labels in (truth, predictions)]
    return {
        "samples": count, "characters": count * LABEL_LENGTH,
        "exact_match": sum(a == b for a, b in zip(truth, predictions)) / count,
        "character_accuracy": sum(positions) / LABEL_LENGTH,
        "CER": sum(edit_distance(a, b) for a, b in zip(truth, predictions))
               / (count * LABEL_LENGTH),
        "position_accuracy": positions,
        "regression_on_character_ids": regression_metrics(*ids),
    }
