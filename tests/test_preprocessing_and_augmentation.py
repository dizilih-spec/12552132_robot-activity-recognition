import numpy as np
import pytest

from robot_activity_recognition.constants import NUMBER_OF_CHANNELS, QUATERNION_CHANNELS
from robot_activity_recognition.data.augmentation import (
    NO_AUGMENTATION,
    AugmentationSettings,
    add_gaussian_jitter,
    random_channel_scaling,
    random_temporal_crop,
)
from robot_activity_recognition.data.dataset import PreprocessingSettings, prepare_segment
from robot_activity_recognition.data.preprocessing import (
    ChannelStandardizer,
    make_quaternions_consistent,
    resample_to_length,
)


def random_segment(number_of_frames=20, seed=0):
    return (
        np.random.default_rng(seed)
        .normal(size=(number_of_frames, NUMBER_OF_CHANNELS))
        .astype(np.float32)
    )


def test_quaternion_sign_is_made_consistent_without_touching_other_channels():
    segment = random_segment(4)
    segment[:, QUATERNION_CHANNELS] = [[0.0, 1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]] * 2
    consistent = make_quaternions_consistent(segment)
    assert (consistent[:, 4] == 1.0).all()  # qy always positive
    np.testing.assert_array_equal(consistent[:, :3], segment[:, :3])
    assert segment[1, 4] == -1.0  # input not modified in place


def test_resampling_keeps_end_points_and_linear_trends():
    ramp = np.linspace(0, 9, 10, dtype=np.float32)[:, None].repeat(3, axis=1)
    resampled = resample_to_length(ramp, 19)
    assert resampled.shape == (19, 3)
    np.testing.assert_allclose(resampled[:, 0], np.linspace(0, 9, 19), atol=1e-5)


def test_resampling_single_frame_and_empty_input():
    assert resample_to_length(np.ones((1, 2)), 5).shape == (5, 2)
    with pytest.raises(ValueError):
        resample_to_length(np.ones((0, 2)), 5)


def test_standardizer_gives_zero_mean_unit_variance_and_survives_round_trip():
    sequences = [random_segment(30, seed) * 5 + 3 for seed in range(3)]
    standardizer = ChannelStandardizer.fit(sequences)
    transformed = np.concatenate([standardizer.transform(s) for s in sequences])
    np.testing.assert_allclose(transformed.mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(transformed.std(axis=0), 1, atol=1e-3)
    restored = ChannelStandardizer.from_dict(standardizer.to_dict())
    np.testing.assert_array_equal(restored.mean, standardizer.mean)


def test_constant_channel_does_not_divide_by_zero():
    sequence = np.ones((10, 3), dtype=np.float32)
    assert np.isfinite(ChannelStandardizer.fit([sequence]).transform(sequence)).all()


def test_temporal_crop_respects_minimum_fraction():
    rng = np.random.default_rng(0)
    segment = random_segment(40)
    for _ in range(50):
        cropped = random_temporal_crop(segment, 0.8, rng)
        assert 32 <= len(cropped) <= 40
    assert random_temporal_crop(segment, 1.0, rng) is segment


def test_jitter_and_scaling_are_reproducible_and_disabled_at_zero():
    segment = random_segment()
    first = add_gaussian_jitter(segment, 0.1, np.random.default_rng(1))
    second = add_gaussian_jitter(segment, 0.1, np.random.default_rng(1))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, segment)
    assert random_channel_scaling(segment, 0.0, np.random.default_rng(1)) is segment


def test_prepared_segment_has_model_input_shape_and_duration_channel():
    segment = random_segment(17)
    standardizer = ChannelStandardizer.fit([segment])
    settings = PreprocessingSettings(sequence_length=32, include_duration_channel=True)
    prepared = prepare_segment(segment, standardizer, settings, NO_AUGMENTATION)
    assert prepared.shape == (NUMBER_OF_CHANNELS + 1, 32)
    np.testing.assert_allclose(prepared[-1], np.log1p(17))


def test_augmentation_changes_input_but_keeps_shape():
    segment = random_segment(30)
    standardizer = ChannelStandardizer.fit([segment])
    settings = PreprocessingSettings(sequence_length=16, include_duration_channel=False)
    plain = prepare_segment(segment, standardizer, settings, NO_AUGMENTATION)
    augmented = prepare_segment(
        segment, standardizer, settings, AugmentationSettings(), np.random.default_rng(0)
    )
    assert augmented.shape == plain.shape == (NUMBER_OF_CHANNELS, 16)
    assert not np.allclose(augmented, plain)


def test_channel_groups_select_only_requested_sensors():
    settings = PreprocessingSettings(
        sequence_length=8, channel_groups=["gripper_positions", "measured_wrench"]
    )
    assert settings.selected_channel_indices() == [27, 28, 31, 32, 33, 34, 35, 36]
    assert settings.number_of_input_channels() == 9  # 8 sensor channels + duration
    segment = random_segment(12)
    prepared = prepare_segment(segment, ChannelStandardizer.fit([segment]), settings)
    assert prepared.shape == (9, 8)
    with pytest.raises(ValueError):
        PreprocessingSettings(channel_groups=["camera"]).selected_channel_indices()
