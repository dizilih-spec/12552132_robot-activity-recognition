"""Convert the raw REASSEMBLE gear dataset into one compact proprioception cache file.

The raw dataset (``train.zip``, ~6 GB) is dominated by JPEG frames, while this project only
uses the proprioceptive sensor streams (~37 values per frame). Reading the zip once and
storing just the sensor data shrinks it to a few megabytes, which makes every later
experiment start in seconds instead of minutes.

This module deliberately imports nothing from the rest of the package (only numpy and the
standard library), so it can be uploaded to Google Colab as a single file and run with::

    python cache_builder.py --source /content/drive/MyDrive/ML_Project/train.zip \
                            --output /content/drive/MyDrive/ML_Project/proprioception_cache.npz

Both an extracted dataset directory and the original zip archive are accepted as source;
the zip is read in place, so the frames never have to be extracted.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import numpy as np

# The 13-class vocabulary of the course's starter code (datamodule/ActionRecognitionDataset.py).
ACTION_NAMES: tuple[str, ...] = (
    "pick_small_gear",
    "pick_medium_gear",
    "pick_large_gear",
    "insert_small_gear",
    "insert_medium_gear",
    "insert_large_gear",
    "remove_small_gear",
    "remove_medium_gear",
    "remove_large_gear",
    "place_small_gear",
    "place_medium_gear",
    "place_large_gear",
    "no_action",
)
NO_ACTION_ID = ACTION_NAMES.index("no_action")

# Fixed channel order, so that a model trained on one cache can be applied to another.
PROPRIOCEPTION_KEYS: tuple[tuple[str, int], ...] = (
    ("pose", 7),  # x, y, z, qx, qy, qz, qw
    ("velocity", 6),
    ("joint_positions", 7),
    ("joint_velocities", 7),
    ("gripper_positions", 2),
    ("gripper_velocities", 2),
    ("measured_wrench", 6),  # fx, fy, fz, tx, ty, tz
)
KNOWN_SPLITS = ("train", "val", "test")


def channel_names() -> list[str]:
    """Human-readable name of every channel in the cache, e.g. ``pose_3``."""
    return [f"{key}_{index}" for key, width in PROPRIOCEPTION_KEYS for index in range(width)]


def action_text_to_id(action_text: str) -> int:
    """Map the free-text label of ``segments.txt`` (e.g. 'pick small gear') to a class id.

    An empty text means the robot did nothing meaningful and maps to ``no_action``. Unknown
    texts raise instead of silently becoming ``no_action`` (as in the starter code), because
    a silent fallback would hide annotation typos inside the largest class.
    """
    normalized = action_text.strip().lower().replace(" ", "_")
    if normalized == "":
        return NO_ACTION_ID
    if normalized not in ACTION_NAMES:
        raise ValueError(f"Unknown action label in segments.txt: {action_text!r}")
    return ACTION_NAMES.index(normalized)


@dataclass
class SegmentAnnotation:
    frame_start: int
    frame_end: int  # inclusive, as in the starter code
    success: int
    label: int


def parse_segments_text(segments_text: str) -> list[SegmentAnnotation]:
    """Parse the tab-separated ``segments.txt`` (header: frame_start, frame_end, success, text)."""
    lines = segments_text.splitlines()
    if not lines:
        return []
    headers = lines[0].strip().split("\t")
    segments = []
    for line in lines[1:]:
        if line.strip() == "":
            continue
        values = line.rstrip("\n").split("\t")
        # A trailing empty 'text' column may be stripped by editors; pad it back.
        values += [""] * (len(headers) - len(values))
        row = dict(zip(headers, values, strict=False))
        segments.append(
            SegmentAnnotation(
                frame_start=int(row["frame_start"]),
                frame_end=int(row["frame_end"]),
                success=int(row["success"]),
                label=action_text_to_id(row.get("text", "")),
            )
        )
    return segments


def proprioception_frame_vector(frame_arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    """Concatenate one frame's sensor readings into a single vector in channel order.

    Each ``.npz`` holds several readings, because the sensors run faster than the camera.
    Like the starter code we keep the *last* reading: it is the one time-aligned with the
    image of that frame. Some frames of the real dataset contain zero readings (the sensor
    message did not arrive in time); for those ``None`` is returned and the caller fills
    the gap from neighbouring frames.
    """
    parts = []
    for key, width in PROPRIOCEPTION_KEYS:
        if key not in frame_arrays:
            raise KeyError(f"Proprioception key {key!r} missing; found {sorted(frame_arrays)}")
        reading = np.asarray(frame_arrays[key])
        if reading.ndim == 2 and reading.shape[0] == 0:
            return None
        last_reading = reading[-1] if reading.ndim == 2 else reading
        if last_reading.shape != (width,):
            raise ValueError(f"{key!r} has shape {last_reading.shape}, expected ({width},)")
        parts.append(last_reading.astype(np.float32))
    return np.concatenate(parts)


# ── Sources: extracted directory or zip archive ─────────────────────────────────────────


@dataclass
class RecordingLocation:
    split: str
    recording_name: str
    segments_file: str
    proprioception_files: list[str] = field(default_factory=list)


def _split_and_recording_from_annotation_path(annotation_path: str) -> tuple[str, str] | None:
    """For '.../train/annotations/rec_01/segments.txt' return ('train', 'rec_01')."""
    parts = PurePosixPath(annotation_path).parts
    if len(parts) < 3 or parts[-1] != "segments.txt" or parts[-3] != "annotations":
        return None
    split = parts[-4] if len(parts) >= 4 and parts[-4] in KNOWN_SPLITS else "train"
    return split, parts[-2]


def _proprioception_directory_for(segments_file: str) -> str:
    """'.../annotations/rec/segments.txt' -> '.../data/rec/proprioception'."""
    parts = list(PurePosixPath(segments_file).parts)
    parts[-3] = "data"
    return str(PurePosixPath(*parts[:-1], "proprioception"))


def _frame_sort_key(path: str) -> tuple[int, str]:
    # Numeric sort so that 'proprio_1000' comes after 'proprio_999' even without zero padding.
    digits = re.findall(r"\d+", PurePosixPath(path).stem)
    return (int(digits[-1]) if digits else -1, path)


class DatasetSource:
    """Uniform read access to an extracted dataset directory or to the zip archive."""

    def __init__(self, source_path: str):
        self.source_path = source_path
        self.zip_file = zipfile.ZipFile(source_path) if zipfile.is_zipfile(source_path) else None
        if self.zip_file is None and not os.path.isdir(source_path):
            raise FileNotFoundError(f"{source_path} is neither a directory nor a zip file")

    def _all_paths(self) -> list[str]:
        if self.zip_file is not None:
            return [name for name in self.zip_file.namelist() if not name.endswith("/")]
        paths = []
        for directory, _, files in os.walk(self.source_path):
            for file_name in files:
                full_path = os.path.join(directory, file_name)
                paths.append(PurePosixPath(os.path.relpath(full_path, self.source_path)).as_posix())
        return paths

    def read_bytes(self, path: str) -> bytes:
        if self.zip_file is not None:
            return self.zip_file.read(path)
        with open(os.path.join(self.source_path, path), "rb") as file:
            return file.read()

    def find_recordings(self) -> list[RecordingLocation]:
        all_paths = self._all_paths()
        recordings: dict[str, RecordingLocation] = {}
        for path in all_paths:
            split_and_name = _split_and_recording_from_annotation_path(path)
            if split_and_name is not None:
                split, name = split_and_name
                recordings[_proprioception_directory_for(path)] = RecordingLocation(
                    split=split, recording_name=name, segments_file=path
                )
        for path in all_paths:
            parent = str(PurePosixPath(path).parent)
            if parent in recordings and path.endswith(".npz"):
                recordings[parent].proprioception_files.append(path)
        for recording in recordings.values():
            recording.proprioception_files.sort(key=_frame_sort_key)
        return sorted(recordings.values(), key=lambda rec: (rec.split, rec.recording_name))


# ── Cache construction ──────────────────────────────────────────────────────────────────


def fill_missing_frames(frame_vectors: list[np.ndarray | None]) -> tuple[np.ndarray, int]:
    """Replace missing frames by the previous valid frame (the next one at the very start).

    Holding the last value is what the robot controller itself does between sensor
    messages, so it is the most physical guess; interpolation would invent motion.
    Returns the filled matrix and the number of frames that had to be filled.
    """
    valid_indices = [index for index, vector in enumerate(frame_vectors) if vector is not None]
    if not valid_indices:
        raise ValueError("Recording has no frame with proprioception readings")
    filled = list(frame_vectors)
    for index in range(valid_indices[0]):
        filled[index] = frame_vectors[valid_indices[0]]
    for index in range(valid_indices[0] + 1, len(filled)):
        if filled[index] is None:
            filled[index] = filled[index - 1]
    return np.stack(filled), len(frame_vectors) - len(valid_indices)


def recording_group(recording_name: str) -> str:
    """'2024-09-24-15-19-44_cam2' -> '2024-09-24-15-19-44'.

    The dataset lists some recordings once per camera. Their robot sensor data is the same
    session, so all camera variants must end up in the same train/validation/test split.
    """
    return re.sub(r"_cam\d+$", "", recording_name)


def load_recording_signals(
    source: DatasetSource, recording: RecordingLocation
) -> tuple[np.ndarray, int]:
    """Return the (number_of_frames, number_of_channels) sensor matrix of one recording
    and the number of frames whose missing readings were filled in."""
    frame_vectors = []
    for frame_file in recording.proprioception_files:
        with np.load(io.BytesIO(source.read_bytes(frame_file)), allow_pickle=False) as frame:
            frame_vectors.append(proprioception_frame_vector(dict(frame)))
    return fill_missing_frames(frame_vectors)


def build_cache(source_path: str, output_path: str, verbose: bool = True) -> dict[str, np.ndarray]:
    """Read every recording once and write all labelled segments to ``output_path``.

    Segments of different length are stored back to back in ``signals`` and recovered with
    ``segment_offsets`` (segment i = signals[offsets[i]:offsets[i+1]]). This avoids pickled
    object arrays, so the cache can be loaded with ``allow_pickle=False``.
    """
    source = DatasetSource(source_path)
    recordings = source.find_recordings()
    if not recordings:
        raise RuntimeError(f"No '<split>/annotations/<recording>/segments.txt' in {source_path}")

    segment_signals, labels, successes, recording_names, groups, splits = [], [], [], [], [], []
    skipped_segments, filled_frames_total, skipped_recordings = 0, 0, []
    for recording_index, recording in enumerate(recordings):
        progress = f"[{recording_index + 1}/{len(recordings)}] {recording.split}/"
        progress += recording.recording_name
        try:
            signals, filled_frames = load_recording_signals(source, recording)
        except ValueError as error:
            # One broken recording should not cost the other 97 a full rerun.
            skipped_recordings.append(recording.recording_name)
            print(f"{progress}: SKIPPED ({error})", flush=True)
            continue
        filled_frames_total += filled_frames
        segments_text = source.read_bytes(recording.segments_file).decode("utf-8")
        for segment in parse_segments_text(segments_text):
            segment_slice = signals[segment.frame_start : segment.frame_end + 1]
            if len(segment_slice) == 0:
                skipped_segments += 1
                continue
            segment_signals.append(segment_slice)
            labels.append(segment.label)
            successes.append(segment.success)
            recording_names.append(f"{recording.split}/{recording.recording_name}")
            groups.append(f"{recording.split}/{recording_group(recording.recording_name)}")
            splits.append(recording.split)
        if verbose:
            filled_note = f" ({filled_frames} empty frames filled)" if filled_frames else ""
            print(f"{progress}: {len(signals)} frames{filled_note}", flush=True)

    lengths = np.array([len(segment) for segment in segment_signals], dtype=np.int64)
    cache = {
        "signals": np.concatenate(segment_signals).astype(np.float32),
        "segment_offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        "labels": np.array(labels, dtype=np.int64),
        "success": np.array(successes, dtype=np.int64),
        "recording_names": np.array(recording_names, dtype=np.str_),
        "recording_groups": np.array(groups, dtype=np.str_),
        "original_splits": np.array(splits, dtype=np.str_),
        "channel_names": np.array(channel_names(), dtype=np.str_),
        "action_names": np.array(ACTION_NAMES, dtype=np.str_),
    }
    np.savez_compressed(output_path, **cache)
    if verbose:
        counts = Counter(ACTION_NAMES[label] for label in labels)
        print(f"\nWrote {len(labels)} segments from {len(recordings)} recordings to {output_path}")
        print(f"Skipped empty segments: {skipped_segments}")
        print(f"Frames with missing readings (filled): {filled_frames_total}")
        print(f"Skipped recordings: {skipped_recordings or 'none'}")
        print(f"Recording groups (sessions): {len(set(groups))}")
        for name in ACTION_NAMES:
            print(f"  {name:<20} {counts.get(name, 0)}")
    return cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True, help="train.zip or extracted dataset folder")
    parser.add_argument("--output", required=True, help="path of the .npz cache to write")
    arguments = parser.parse_args(argv)
    build_cache(arguments.source, arguments.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
