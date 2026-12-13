import numpy as np
import pytest
import torch

from robot_activity_recognition.constants import NO_ACTION_ID, NUMBER_OF_CLASSES
from robot_activity_recognition.data.segments import SegmentCollection, split_by_recording
from robot_activity_recognition.evaluation import (
    class_ids_to_names,
    classification_metrics,
    logits_to_class_ids,
    softmax,
)
from robot_activity_recognition.models import MODEL_CLASSES, build_model
from robot_activity_recognition.training import inverse_square_root_class_weights


def test_logits_to_class_ids_and_names():
    logits = np.zeros((2, NUMBER_OF_CLASSES))
    logits[0, 3] = 5.0
    logits[1, NO_ACTION_ID] = 1.0
    assert logits_to_class_ids(logits).tolist() == [3, NO_ACTION_ID]
    assert class_ids_to_names([3, NO_ACTION_ID]) == ["insert_small_gear", "no_action"]
    with pytest.raises(ValueError):
        logits_to_class_ids(np.zeros((2, 5)))


def test_softmax_is_a_stable_probability_distribution():
    probabilities = softmax(np.array([[1000.0, 0.0, -1000.0]]))
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_macro_f1_ignores_classes_absent_from_ground_truth():
    metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 0]))
    assert metrics["accuracy"] == 75.0
    assert set(metrics["per_class_f1"]) == {"pick_small_gear", "pick_medium_gear"}
    assert metrics["macro_f1"] == pytest.approx(100 * (0.8 + 2 / 3) / 2)
    assert np.array(metrics["confusion_matrix"]).shape == (NUMBER_OF_CLASSES, NUMBER_OF_CLASSES)


def test_class_weights_favour_rare_classes_and_average_one():
    weights = inverse_square_root_class_weights(np.array([0] * 100 + [1] * 4))
    assert weights[1] > weights[0]
    assert weights[2] == 0
    assert weights[:2].mean().item() == pytest.approx(1.0)


@pytest.mark.parametrize("architecture", sorted(MODEL_CLASSES))
def test_every_architecture_maps_batch_to_logits(architecture):
    model = build_model(architecture, input_channels=38, number_of_classes=NUMBER_OF_CLASSES)
    logits = model(torch.randn(4, 38, 64))
    assert logits.shape == (4, NUMBER_OF_CLASSES)


def test_split_by_recording_never_shares_a_recording():
    names = np.array([f"rec_{i // 5}" for i in range(50)])
    collection = SegmentCollection([np.zeros((3, 2))] * 50, np.zeros(50, dtype=int), names)
    splits = split_by_recording(collection, np.array(["train"] * 50), seed=1)
    sets = [set(s.recording_names) for s in (splits.train, splits.validation, splits.test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in (splits.train, splits.validation, splits.test)) == 50
