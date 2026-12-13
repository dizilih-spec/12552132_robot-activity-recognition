"""Load the proprioception cache and split it into train / validation / test sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentCollection:
    """Variable-length sensor segments with one action label each."""

    sequences: list[np.ndarray]  # each of shape (number_of_frames, number_of_channels)
    labels: np.ndarray
    recording_names: np.ndarray

    def __len__(self) -> int:
        return len(self.sequences)

    def subset(self, indices: np.ndarray) -> SegmentCollection:
        return SegmentCollection(
            sequences=[self.sequences[index] for index in indices],
            labels=self.labels[indices],
            recording_names=self.recording_names[indices],
        )


@dataclass
class DatasetSplits:
    train: SegmentCollection
    validation: SegmentCollection
    test: SegmentCollection


def load_segment_collection(
    cache_path: str, keep_one_camera_per_session: bool = True
) -> tuple[SegmentCollection, np.ndarray]:
    """Return all cached segments and the original split name of each one.

    ``recording_names`` of the returned collection are *session* names (camera suffix
    removed), so that the split below keeps every camera view of a session together.
    Several sessions are stored once per camera ('_cam1', '_cam2') with near-identical
    robot data; by default only the first camera view is kept, otherwise those sessions
    would silently count twice in training and evaluation.
    """
    with np.load(cache_path, allow_pickle=False) as cache:
        signals = cache["signals"]
        offsets = cache["segment_offsets"]
        recording_names = cache["recording_names"]
        groups = cache["recording_groups"] if "recording_groups" in cache else recording_names
        labels = cache["labels"].astype(np.int64)
        original_splits = cache["original_splits"]

    keep = np.ones(len(labels), dtype=bool)
    if keep_one_camera_per_session:
        first_recording_of_group: dict[str, str] = {}
        for index, (recording, group) in enumerate(zip(recording_names, groups, strict=True)):
            first_recording_of_group.setdefault(group, recording)
            keep[index] = first_recording_of_group[group] == recording
    kept_indices = np.flatnonzero(keep)
    collection = SegmentCollection(
        sequences=[signals[offsets[i] : offsets[i + 1]] for i in kept_indices],
        labels=labels[kept_indices],
        recording_names=np.asarray(groups)[kept_indices],
    )
    return collection, np.asarray(original_splits)[kept_indices]


def split_by_recording(
    collection: SegmentCollection,
    original_splits: np.ndarray,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> DatasetSplits:
    """Split so that every recording lands in exactly one set.

    Segments of one recording share the same robot session (same gear positions, lighting,
    sensor offsets). Splitting individual segments randomly would put near-identical
    neighbours into train and test and inflate the score, so we split whole recordings.
    Official 'val'/'test' folders are respected when the dataset provides them.
    """
    original_splits = np.asarray(original_splits)
    if {"val", "test"} <= set(original_splits.tolist()):
        return DatasetSplits(
            train=collection.subset(np.flatnonzero(original_splits == "train")),
            validation=collection.subset(np.flatnonzero(original_splits == "val")),
            test=collection.subset(np.flatnonzero(original_splits == "test")),
        )

    recordings = np.unique(collection.recording_names)
    shuffled = np.random.default_rng(seed).permutation(recordings)
    number_of_test = max(1, round(test_fraction * len(recordings)))
    number_of_validation = max(1, round(validation_fraction * len(recordings)))
    if number_of_test + number_of_validation >= len(recordings):
        raise ValueError(f"Only {len(recordings)} recordings: too few for a three-way split")
    test_recordings = shuffled[:number_of_test]
    validation_recordings = shuffled[number_of_test : number_of_test + number_of_validation]

    in_test = np.isin(collection.recording_names, test_recordings)
    in_validation = np.isin(collection.recording_names, validation_recordings)
    in_train = ~(in_test | in_validation)
    return DatasetSplits(
        train=collection.subset(np.flatnonzero(in_train)),
        validation=collection.subset(np.flatnonzero(in_validation)),
        test=collection.subset(np.flatnonzero(in_test)),
    )
