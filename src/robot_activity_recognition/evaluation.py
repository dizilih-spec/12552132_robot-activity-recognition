"""Post-processing of model outputs and the evaluation metrics used in the report."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from robot_activity_recognition.constants import ACTION_NAMES, NUMBER_OF_CLASSES


def logits_to_class_ids(logits: np.ndarray) -> np.ndarray:
    """Pick the most likely class per segment."""
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] != NUMBER_OF_CLASSES:
        raise ValueError(f"Expected logits of shape (N, {NUMBER_OF_CLASSES}), got {logits.shape}")
    return logits.argmax(axis=1)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)  # avoids overflow in exp
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def class_ids_to_names(class_ids: np.ndarray) -> list[str]:
    return [ACTION_NAMES[int(class_id)] for class_id in class_ids]


def classification_metrics(true_labels: np.ndarray, predicted_labels: np.ndarray) -> dict:
    """Macro-F1 is the primary metric (every action counts equally, regardless of frequency);
    accuracy is reported for comparison with the course's starter metrics and earlier work.
    Only classes that occur in ``true_labels`` enter the macro average, otherwise a class
    missing from a small test split would count as F1 = 0."""
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)
    present_classes = np.unique(true_labels)
    per_class_f1 = f1_score(
        true_labels, predicted_labels, labels=present_classes, average=None, zero_division=0
    )
    return {
        "accuracy": 100.0 * float(accuracy_score(true_labels, predicted_labels)),
        "macro_f1": 100.0 * float(per_class_f1.mean()),
        "per_class_f1": {
            ACTION_NAMES[int(class_id)]: 100.0 * float(score)
            for class_id, score in zip(present_classes, per_class_f1, strict=True)
        },
        "confusion_matrix": confusion_matrix(
            true_labels, predicted_labels, labels=list(range(NUMBER_OF_CLASSES))
        ).tolist(),
    }
