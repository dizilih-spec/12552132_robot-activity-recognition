"""PyTorch dataset that turns raw cached segments into fixed-size model inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from robot_activity_recognition.constants import (
    CHANNEL_NAMES,
    NUMBER_OF_CHANNELS,
    PROPRIOCEPTION_KEYS,
)
from robot_activity_recognition.data.augmentation import (
    NO_AUGMENTATION,
    AugmentationSettings,
    add_gaussian_jitter,
    random_channel_scaling,
    random_temporal_crop,
)
from robot_activity_recognition.data.preprocessing import (
    ChannelStandardizer,
    duration_feature,
    make_quaternions_consistent,
    resample_to_length,
)
from robot_activity_recognition.data.segments import SegmentCollection


@dataclass
class PreprocessingSettings:
    sequence_length: int = 64
    include_duration_channel: bool = True
    # Sensor groups fed to the model (keys of PROPRIOCEPTION_KEYS); None = all 37 channels.
    # With only ~500 training clips, networks overfit on session-specific details of the
    # pose/joint channels; restricting the input is the most effective regulariser we found.
    channel_groups: list[str] | None = None

    def selected_channel_indices(self) -> list[int]:
        if self.channel_groups is None:
            return list(range(NUMBER_OF_CHANNELS))
        unknown = set(self.channel_groups) - {key for key, _ in PROPRIOCEPTION_KEYS}
        if unknown:
            raise ValueError(f"Unknown channel groups: {sorted(unknown)}")
        return [
            index
            for index, name in enumerate(CHANNEL_NAMES)
            if name.rsplit("_", 1)[0] in self.channel_groups
        ]

    def number_of_input_channels(self, number_of_sensor_channels: int = NUMBER_OF_CHANNELS) -> int:
        selected = (
            number_of_sensor_channels
            if self.channel_groups is None
            else len(self.selected_channel_indices())
        )
        return selected + int(self.include_duration_channel)


def prepare_segment(
    raw_segment: np.ndarray,
    standardizer: ChannelStandardizer,
    preprocessing: PreprocessingSettings,
    augmentation: AugmentationSettings = NO_AUGMENTATION,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Full input pipeline for one segment; returns an array of shape (channels, time)."""
    rng = rng if rng is not None else np.random.default_rng()
    segment = make_quaternions_consistent(raw_segment)
    segment = random_temporal_crop(segment, augmentation.minimum_crop_fraction, rng)
    duration = duration_feature(len(segment))
    segment = resample_to_length(segment, preprocessing.sequence_length)
    segment = standardizer.transform(segment)
    segment = random_channel_scaling(segment, augmentation.scaling_standard_deviation, rng)
    segment = add_gaussian_jitter(segment, augmentation.jitter_standard_deviation, rng)
    if preprocessing.channel_groups is not None:
        segment = segment[:, preprocessing.selected_channel_indices()]
    if preprocessing.include_duration_channel:
        duration_channel = np.full((len(segment), 1), duration, dtype=np.float32)
        segment = np.concatenate([segment, duration_channel], axis=1)
    return np.ascontiguousarray(segment.T, dtype=np.float32)


def fit_standardizer(collection: SegmentCollection) -> ChannelStandardizer:
    return ChannelStandardizer.fit([make_quaternions_consistent(s) for s in collection.sequences])


class SegmentDataset(Dataset):
    def __init__(
        self,
        collection: SegmentCollection,
        standardizer: ChannelStandardizer,
        preprocessing: PreprocessingSettings,
        augmentation: AugmentationSettings = NO_AUGMENTATION,
        seed: int = 0,
    ):
        self.collection = collection
        self.standardizer = standardizer
        self.preprocessing = preprocessing
        self.augmentation = augmentation
        self.rng = np.random.default_rng(seed)
        # Without augmentation every epoch sees identical inputs, so compute them once.
        self.precomputed_inputs = (
            None
            if augmentation.enabled
            else np.stack([self._prepare(segment) for segment in collection.sequences])
        )

    def _prepare(self, raw_segment: np.ndarray) -> np.ndarray:
        return prepare_segment(
            raw_segment, self.standardizer, self.preprocessing, self.augmentation, self.rng
        )

    def __len__(self) -> int:
        return len(self.collection)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.precomputed_inputs is not None:
            model_input = self.precomputed_inputs[index]
        else:
            model_input = self._prepare(self.collection.sequences[index])
        label = int(self.collection.labels[index])
        return torch.from_numpy(model_input), torch.tensor(label, dtype=torch.long)
