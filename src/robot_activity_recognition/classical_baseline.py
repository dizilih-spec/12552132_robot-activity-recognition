"""Random Forest on hand-crafted statistics: the "classic" that the deep models must beat.

This re-implements the feature pipeline of my earlier Machine Learning (384.185) project so
that both approaches are evaluated on exactly the same recording-level split.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from robot_activity_recognition.data.preprocessing import (
    duration_feature,
    make_quaternions_consistent,
)
from robot_activity_recognition.data.segments import DatasetSplits
from robot_activity_recognition.evaluation import classification_metrics


def statistical_features(segment: np.ndarray) -> np.ndarray:
    """Per channel: mean, std, min, max, first and last value; plus the log duration."""
    segment = make_quaternions_consistent(segment)
    per_channel = [
        segment.mean(axis=0),
        segment.std(axis=0),
        segment.min(axis=0),
        segment.max(axis=0),
        segment[0],
        segment[-1],
    ]
    return np.concatenate(per_channel + [[duration_feature(len(segment))]]).astype(np.float32)


def feature_matrix(sequences: list[np.ndarray]) -> np.ndarray:
    return np.stack([statistical_features(sequence) for sequence in sequences])


def run_random_forest_baseline(
    splits: DatasetSplits, number_of_trees: int = 300, seed: int = 0
) -> dict:
    forest = RandomForestClassifier(n_estimators=number_of_trees, random_state=seed, n_jobs=-1)
    forest.fit(feature_matrix(splits.train.sequences), splits.train.labels)
    return {
        "name": "random_forest",
        "validation_metrics": classification_metrics(
            splits.validation.labels, forest.predict(feature_matrix(splits.validation.sequences))
        ),
        "test_metrics": classification_metrics(
            splits.test.labels, forest.predict(feature_matrix(splits.test.sequences))
        ),
    }
