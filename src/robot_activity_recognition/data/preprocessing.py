"""Deterministic preprocessing shared by training, evaluation and the classical baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_activity_recognition.constants import QUATERNION_CHANNELS

# The gripper of the robot points downwards for almost the whole dataset, which puts the
# orientation quaternion close to (qx, qy, qz, qw) = (0, ±1, 0, 0). Since q and -q describe the
# same rotation, the sensor may report either sign; we always pick the one closest to this
# reference so that the network does not see artificial sign jumps.
REFERENCE_QUATERNION = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

MINIMUM_STANDARD_DEVIATION = 1e-6


def make_quaternions_consistent(
    sequence: np.ndarray, reference: np.ndarray = REFERENCE_QUATERNION
) -> np.ndarray:
    """Flip quaternion signs so they point to the reference hemisphere (returns a copy)."""
    result = np.array(sequence, dtype=np.float32, copy=True)
    quaternions = result[:, QUATERNION_CHANNELS]
    flip = quaternions @ reference < 0
    quaternions[flip] *= -1
    result[:, QUATERNION_CHANNELS] = quaternions
    return result


def resample_to_length(sequence: np.ndarray, target_length: int) -> np.ndarray:
    """Linearly interpolate a (frames, channels) sequence to exactly ``target_length`` frames.

    Segments last between a handful and a few hundred frames; a fixed length lets us batch
    them and makes the model compare actions by shape rather than by speed. The original
    duration is kept separately as a feature (see ``duration_feature``).
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    if len(sequence) == 0:
        raise ValueError("Cannot resample an empty sequence")
    if len(sequence) == 1:
        return np.repeat(sequence, target_length, axis=0)
    source_positions = np.linspace(0.0, 1.0, len(sequence))
    target_positions = np.linspace(0.0, 1.0, target_length)
    return np.stack(
        [np.interp(target_positions, source_positions, channel) for channel in sequence.T], axis=1
    ).astype(np.float32)


def duration_feature(number_of_frames: int) -> float:
    """Log-scaled segment length; the log keeps a 300-frame outlier from dominating."""
    return float(np.log1p(number_of_frames))


@dataclass
class ChannelStandardizer:
    """Per-channel z-score normalisation, fitted on the training set only."""

    mean: np.ndarray
    standard_deviation: np.ndarray

    @classmethod
    def fit(cls, sequences: list[np.ndarray]) -> ChannelStandardizer:
        all_frames = np.concatenate(sequences, axis=0).astype(np.float64)
        standard_deviation = np.maximum(all_frames.std(axis=0), MINIMUM_STANDARD_DEVIATION)
        return cls(
            mean=all_frames.mean(axis=0).astype(np.float32),
            standard_deviation=standard_deviation.astype(np.float32),
        )

    def transform(self, sequence: np.ndarray) -> np.ndarray:
        return ((sequence - self.mean) / self.standard_deviation).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "standard_deviation": self.standard_deviation.tolist()}

    @classmethod
    def from_dict(cls, values: dict[str, list[float]]) -> ChannelStandardizer:
        return cls(
            mean=np.asarray(values["mean"], dtype=np.float32),
            standard_deviation=np.asarray(values["standard_deviation"], dtype=np.float32),
        )
