"""Experiment configuration, loaded from YAML files in ``configs/``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import yaml

from robot_activity_recognition.data.augmentation import AugmentationSettings
from robot_activity_recognition.data.dataset import PreprocessingSettings


@dataclass
class OptimizationSettings:
    number_of_epochs: int = 80
    training_batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # Stop when validation macro-F1 has not improved for this many epochs.
    early_stopping_patience: int = 20
    # Rare actions get a larger loss weight (inverse square-root of their frequency).
    use_class_weights: bool = True
    label_smoothing: float = 0.0


@dataclass
class ExperimentConfig:
    name: str = "baseline_cnn"
    architecture: str = "cnn"
    model_hyperparameters: dict[str, Any] = field(default_factory=dict)
    preprocessing: PreprocessingSettings = field(default_factory=PreprocessingSettings)
    augmentation: AugmentationSettings = field(
        default_factory=lambda: AugmentationSettings(1.0, 0.0, 0.0)
    )
    optimization: OptimizationSettings = field(default_factory=OptimizationSettings)
    seed: int = 0
    split_seed: int = 0
    # Number of independently trained networks whose probabilities are averaged.
    ensemble_size: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        nested_types = {
            "preprocessing": PreprocessingSettings,
            "augmentation": AugmentationSettings,
            "optimization": OptimizationSettings,
        }
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        arguments = dict(values)
        for key, nested_type in nested_types.items():
            if key in arguments:
                arguments[key] = nested_type(**arguments[key])
        return cls(**arguments)


def load_config(path: str) -> ExperimentConfig:
    with open(path) as file:
        return ExperimentConfig.from_dict(yaml.safe_load(file) or {})
