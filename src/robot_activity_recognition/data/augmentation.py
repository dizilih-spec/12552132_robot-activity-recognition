"""Cheap time-series augmentations, applied to training segments only.

Each function takes a NumPy random generator explicitly, so augmentation is reproducible
for a fixed seed and testable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AugmentationSettings:
    # Fraction of a segment that a random crop keeps at least. Annotated segment borders
    # are set by hand and are a few frames imprecise, so the model should not rely on them.
    minimum_crop_fraction: float = 0.85
    # Noise added after standardisation (in units of channel standard deviations).
    jitter_standard_deviation: float = 0.03
    # Per-channel multiplicative scale ~ N(1, sigma): mimics sensor calibration drift.
    scaling_standard_deviation: float = 0.05

    @property
    def enabled(self) -> bool:
        return (
            self.minimum_crop_fraction < 1.0
            or self.jitter_standard_deviation > 0.0
            or self.scaling_standard_deviation > 0.0
        )


NO_AUGMENTATION = AugmentationSettings(
    minimum_crop_fraction=1.0, jitter_standard_deviation=0.0, scaling_standard_deviation=0.0
)


def random_temporal_crop(
    sequence: np.ndarray, minimum_fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Keep a random contiguous window covering at least ``minimum_fraction`` of the frames."""
    number_of_frames = len(sequence)
    if minimum_fraction >= 1.0 or number_of_frames < 3:
        return sequence
    minimum_length = max(2, int(np.ceil(minimum_fraction * number_of_frames)))
    crop_length = int(rng.integers(minimum_length, number_of_frames + 1))
    crop_start = int(rng.integers(0, number_of_frames - crop_length + 1))
    return sequence[crop_start : crop_start + crop_length]


def add_gaussian_jitter(
    sequence: np.ndarray, standard_deviation: float, rng: np.random.Generator
) -> np.ndarray:
    if standard_deviation <= 0.0:
        return sequence
    return (sequence + rng.normal(0.0, standard_deviation, size=sequence.shape)).astype(np.float32)


def random_channel_scaling(
    sequence: np.ndarray, standard_deviation: float, rng: np.random.Generator
) -> np.ndarray:
    if standard_deviation <= 0.0:
        return sequence
    scale = rng.normal(1.0, standard_deviation, size=(1, sequence.shape[1]))
    return (sequence * scale).astype(np.float32)
