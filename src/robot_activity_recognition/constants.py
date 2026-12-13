"""Project-wide constants. The raw-data vocabulary lives in ``data/cache_builder.py``,
because that file must stay importable on its own (it is uploaded to Colab alone)."""

from robot_activity_recognition.data.cache_builder import (
    ACTION_NAMES,
    NO_ACTION_ID,
    PROPRIOCEPTION_KEYS,
    channel_names,
)

NUMBER_OF_CLASSES = len(ACTION_NAMES)
CHANNEL_NAMES = tuple(channel_names())
NUMBER_OF_CHANNELS = len(CHANNEL_NAMES)

# Index range of the orientation quaternion (qx, qy, qz, qw) inside the channel vector.
QUATERNION_CHANNELS = slice(3, 7)

__all__ = [
    "ACTION_NAMES",
    "CHANNEL_NAMES",
    "NO_ACTION_ID",
    "NUMBER_OF_CHANNELS",
    "NUMBER_OF_CLASSES",
    "PROPRIOCEPTION_KEYS",
    "QUATERNION_CHANNELS",
]
