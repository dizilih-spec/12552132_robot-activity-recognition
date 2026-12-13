import numpy as np
import pytest
from fake_dataset import write_fake_dataset, zip_directory

from robot_activity_recognition.data.cache_builder import (
    NO_ACTION_ID,
    action_text_to_id,
    build_cache,
    channel_names,
    parse_segments_text,
    proprioception_frame_vector,
)


def test_action_text_maps_spaces_and_empty_text():
    assert action_text_to_id("pick small gear") == 0
    assert action_text_to_id("Place Large Gear") == 11
    assert action_text_to_id("") == NO_ACTION_ID


def test_unknown_action_text_is_rejected():
    with pytest.raises(ValueError):
        action_text_to_id("juggle gear")


def test_parse_segments_handles_missing_trailing_text_column():
    text = "frame_start\tframe_end\tsuccess\ttext\n0\t24\t1\tpick small gear\n25\t30\t0\n"
    segments = parse_segments_text(text)
    assert [(s.frame_start, s.frame_end, s.success, s.label) for s in segments] == [
        (0, 24, 1, 0),
        (25, 30, 0, NO_ACTION_ID),
    ]


def test_frame_vector_uses_last_high_frequency_reading():
    from robot_activity_recognition.data.cache_builder import PROPRIOCEPTION_KEYS

    frame = {key: np.arange(3 * width).reshape(3, width) for key, width in PROPRIOCEPTION_KEYS}
    vector = proprioception_frame_vector(frame)
    assert vector.shape == (len(channel_names()),)
    assert vector[:7].tolist() == [14, 15, 16, 17, 18, 19, 20]  # last row of 'pose'


@pytest.mark.parametrize("as_zip", [False, True])
def test_build_cache_recovers_every_segment(tmp_path, as_zip):
    dataset_dir = tmp_path / "dataset"
    written = write_fake_dataset(str(dataset_dir), number_of_recordings=2, segments_per_recording=4)
    source = str(dataset_dir)
    if as_zip:
        source = str(tmp_path / "train.zip")
        zip_directory(str(dataset_dir), source)

    cache = build_cache(source, str(tmp_path / "cache.npz"), verbose=False)

    lengths = np.diff(cache["segment_offsets"])
    assert cache["labels"].tolist() == [label for label, _, _ in written]
    assert lengths.tolist() == [end - start + 1 for _, start, end in written]
    assert cache["signals"].shape == (lengths.sum(), len(channel_names()))
    assert set(cache["original_splits"].tolist()) == {"train"}
    # Fake signals equal the label plus small noise, so segment means reveal the label.
    first_segment = cache["signals"][: lengths[0]]
    assert abs(first_segment.mean() - written[0][0]) < 0.1

    reloaded = np.load(tmp_path / "cache.npz", allow_pickle=False)
    assert reloaded["labels"].tolist() == cache["labels"].tolist()


def test_frame_without_readings_returns_none():
    from robot_activity_recognition.data.cache_builder import PROPRIOCEPTION_KEYS

    frame = {key: np.zeros((0, width), dtype=np.float32) for key, width in PROPRIOCEPTION_KEYS}
    assert proprioception_frame_vector(frame) is None


def test_missing_frames_are_filled_with_previous_then_next_valid_frame():
    from robot_activity_recognition.data.cache_builder import fill_missing_frames

    first, second = np.array([1.0, 1.0]), np.array([2.0, 2.0])
    filled, number_filled = fill_missing_frames([None, first, None, second, None])
    assert filled[:, 0].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0]
    assert number_filled == 3
    with pytest.raises(ValueError):
        fill_missing_frames([None, None])


def test_camera_variants_share_one_recording_group():
    from robot_activity_recognition.data.cache_builder import recording_group

    assert recording_group("2024-09-24-15-19-44_cam1") == "2024-09-24-15-19-44"
    assert recording_group("2024-09-24-15-19-44_cam2") == "2024-09-24-15-19-44"
    assert recording_group("recording_001") == "recording_001"


def test_loader_keeps_one_camera_view_per_session(tmp_path):
    from robot_activity_recognition.data.segments import load_segment_collection

    lengths = np.array([2, 2, 3])
    np.savez(
        tmp_path / "cache.npz",
        signals=np.zeros((7, 37), dtype=np.float32),
        segment_offsets=np.concatenate([[0], np.cumsum(lengths)]),
        labels=np.array([1, 1, 4]),
        success=np.ones(3, dtype=int),
        recording_names=np.array(["train/s1_cam1", "train/s1_cam2", "train/s2_cam1"]),
        recording_groups=np.array(["train/s1", "train/s1", "train/s2"]),
        original_splits=np.array(["train"] * 3),
    )
    collection, splits = load_segment_collection(str(tmp_path / "cache.npz"))
    assert collection.recording_names.tolist() == ["train/s1", "train/s2"]
    assert collection.labels.tolist() == [1, 4]
    everything, _ = load_segment_collection(str(tmp_path / "cache.npz"), False)
    assert len(everything) == 3
