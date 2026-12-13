"""Write a tiny dataset with the exact on-disk layout of the REASSEMBLE gear dataset.

Signals depend on the class (a class-specific offset plus noise), so a model trained on the
fake data can actually learn something, which the training smoke test relies on.
"""

from __future__ import annotations

import os
import zipfile

import numpy as np

from robot_activity_recognition.data.cache_builder import ACTION_NAMES, PROPRIOCEPTION_KEYS

READINGS_PER_FRAME = 10  # the real sensors deliver 10 readings per camera frame


def write_fake_dataset(
    root: str,
    split: str = "train",
    number_of_recordings: int = 3,
    segments_per_recording: int = 6,
    seed: int = 0,
) -> list[tuple[int, int, int]]:
    """Create ``root/<split>/{annotations,data}/recording_XXX`` and return (label, start, end)."""
    rng = np.random.default_rng(seed)
    written_segments = []
    for recording_index in range(number_of_recordings):
        recording = f"recording_{recording_index:03d}"
        annotation_dir = os.path.join(root, split, "annotations", recording)
        proprioception_dir = os.path.join(root, split, "data", recording, "proprioception")
        os.makedirs(annotation_dir, exist_ok=True)
        os.makedirs(proprioception_dir, exist_ok=True)

        lines = ["frame_start\tframe_end\tsuccess\ttext"]
        frame_index = 0
        for _ in range(segments_per_recording):
            label = int(rng.integers(0, len(ACTION_NAMES)))
            length = int(rng.integers(5, 15))
            start, end = frame_index, frame_index + length - 1
            text = "" if label == len(ACTION_NAMES) - 1 else ACTION_NAMES[label].replace("_", " ")
            lines.append(f"{start}\t{end}\t{int(rng.integers(0, 2))}\t{text}")
            for frame in range(start, end + 1):
                frame_arrays = {
                    key: (label + rng.normal(0, 0.1, size=(READINGS_PER_FRAME, width))).astype(
                        np.float32
                    )
                    for key, width in PROPRIOCEPTION_KEYS
                }
                np.savez(os.path.join(proprioception_dir, f"{frame:05d}.npz"), **frame_arrays)
            written_segments.append((label, start, end))
            frame_index = end + 1
        with open(os.path.join(annotation_dir, "segments.txt"), "w") as file:
            file.write("\n".join(lines) + "\n")
    return written_segments


def zip_directory(directory: str, zip_path: str) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        for folder, _, files in os.walk(directory):
            for file_name in files:
                full_path = os.path.join(folder, file_name)
                archive.write(full_path, os.path.relpath(full_path, directory))
