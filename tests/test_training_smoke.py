"""End-to-end smoke test: fake raw dataset -> cache -> one short training run on the CPU.

Testing the training procedure is optional in the assignment; this cheap version still catches
broken wiring between cache, preprocessing, model and training loop on every commit.
"""

from fake_dataset import write_fake_dataset

from robot_activity_recognition.classical_baseline import run_random_forest_baseline
from robot_activity_recognition.config import ExperimentConfig, OptimizationSettings
from robot_activity_recognition.data.cache_builder import build_cache
from robot_activity_recognition.data.dataset import PreprocessingSettings
from robot_activity_recognition.data.segments import load_segment_collection, split_by_recording
from robot_activity_recognition.training import train_experiment


def test_pipeline_trains_and_saves_outputs(tmp_path):
    write_fake_dataset(str(tmp_path / "dataset"), number_of_recordings=8, segments_per_recording=8)
    cache_path = str(tmp_path / "cache.npz")
    build_cache(str(tmp_path / "dataset"), cache_path, verbose=False)
    collection, original_splits = load_segment_collection(cache_path)
    splits = split_by_recording(collection, original_splits, seed=0)

    config = ExperimentConfig(
        name="smoke",
        architecture="cnn",
        model_hyperparameters={"hidden_channels": 16, "number_of_blocks": 2},
        preprocessing=PreprocessingSettings(sequence_length=16),
        optimization=OptimizationSettings(number_of_epochs=3, training_batch_size=16),
    )
    result = train_experiment(config, splits, str(tmp_path / "run"), device="cpu", verbose=False)

    assert 1 <= result.best_epoch <= 3
    assert len(result.history) == 3
    assert (tmp_path / "run" / "model.pt").exists()
    assert (tmp_path / "run" / "result.json").exists()

    ensemble_config = ExperimentConfig(
        name="smoke_ensemble",
        architecture="gru",
        model_hyperparameters={"hidden_channels": 8, "number_of_layers": 1},
        preprocessing=PreprocessingSettings(
            sequence_length=16, channel_groups=["gripper_positions", "measured_wrench"]
        ),
        optimization=OptimizationSettings(number_of_epochs=2, training_batch_size=16),
        ensemble_size=2,
    )
    ensemble = train_experiment(ensemble_config, splits, None, device="cpu", verbose=False)
    assert 0.0 <= ensemble.test_metrics["macro_f1"] <= 100.0

    baseline = run_random_forest_baseline(splits, number_of_trees=10)
    # Fake classes are separable by their mean, so the forest must be nearly perfect.
    assert baseline["test_metrics"]["accuracy"] > 80
