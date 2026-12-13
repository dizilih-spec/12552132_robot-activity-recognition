"""Neural network architectures for clip-level action recognition.

All models take a batch of shape (batch, channels, time) and return class logits of shape
(batch, number_of_classes).
"""

from __future__ import annotations

import torch
from torch import nn


class ConvolutionalClassifier(nn.Module):
    """Plain 1D-CNN: stacked Conv-BatchNorm-ReLU blocks followed by global average pooling.

    Global average pooling (instead of flattening) makes the classifier independent of the
    exact position of a pattern in time, e.g. *when* the gripper closes during a pick.
    """

    def __init__(
        self,
        input_channels: int,
        number_of_classes: int,
        hidden_channels: int = 64,
        number_of_blocks: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        channels = input_channels
        for _ in range(number_of_blocks):
            layers += [
                nn.Conv1d(channels, hidden_channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            channels = hidden_channels
        self.feature_extractor = nn.Sequential(*layers)
        self.feature_dimension = hidden_channels
        self.classifier = nn.Linear(hidden_channels, number_of_classes)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(inputs).mean(dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(inputs))


class _TemporalBlock(nn.Module):
    def __init__(
        self, channels_in: int, channels_out: int, kernel_size: int, dilation: int, dropout: float
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2  # 'same' length, non-causal
        self.path = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels_out),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels_out, channels_out, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels_out),
        )
        self.shortcut = (
            nn.Identity()
            if channels_in == channels_out
            else nn.Conv1d(channels_in, channels_out, 1)
        )
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.path(inputs) + self.shortcut(inputs))


class TemporalConvolutionalClassifier(nn.Module):
    """TCN (Bai, Kolter & Koltun, 2018) with residual blocks and exponentially growing dilation.

    The causal padding of the original TCN is dropped: we classify a finished segment, so the
    model may look into the "future" within it.
    """

    def __init__(
        self,
        input_channels: int,
        number_of_classes: int,
        hidden_channels: int = 64,
        number_of_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks = []
        channels = input_channels
        for block_index in range(number_of_blocks):
            blocks.append(
                _TemporalBlock(channels, hidden_channels, kernel_size, 2**block_index, dropout)
            )
            channels = hidden_channels
        self.feature_extractor = nn.Sequential(*blocks)
        self.feature_dimension = hidden_channels
        self.classifier = nn.Linear(hidden_channels, number_of_classes)

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(inputs).mean(dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(inputs))


class RecurrentClassifier(nn.Module):
    """Bidirectional GRU; mean- and max-pooled hidden states feed the classifier."""

    def __init__(
        self,
        input_channels: int,
        number_of_classes: int,
        hidden_channels: int = 64,
        number_of_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.recurrent = nn.GRU(
            input_size=input_channels,
            hidden_size=hidden_channels,
            num_layers=number_of_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if number_of_layers > 1 else 0.0,
        )
        self.feature_dimension = 4 * hidden_channels
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(4 * hidden_channels, number_of_classes)
        )

    def extract_features(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.recurrent(inputs.transpose(1, 2))  # GRU expects (batch, time, ch)
        return torch.cat([hidden_states.mean(dim=1), hidden_states.amax(dim=1)], dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(inputs))


# Channel indices of gripper_positions (2) and gripper_velocities (2) in the cache layout.
GRIPPER_CHANNELS = (27, 28, 29, 30)


class TwoBranchClassifier(nn.Module):
    """TCN over all channels plus a small CNN that sees only the gripper channels.

    In the classical pipeline the hardest confusion was the *gear size* (small vs. medium vs.
    large), which is mostly visible in how far the gripper closes. A dedicated branch gives
    that weak but decisive signal its own features instead of letting it be drowned out by
    the 33 pose, joint and force channels.
    """

    def __init__(
        self,
        input_channels: int,
        number_of_classes: int,
        hidden_channels: int = 64,
        number_of_blocks: int = 4,
        gripper_hidden_channels: int = 16,
        dropout: float = 0.2,
        gripper_channels: tuple[int, ...] = GRIPPER_CHANNELS,
    ):
        super().__init__()
        self.gripper_channels = list(gripper_channels)
        self.main_branch = TemporalConvolutionalClassifier(
            input_channels, number_of_classes, hidden_channels, number_of_blocks, 3, dropout
        ).feature_extractor
        self.gripper_branch = nn.Sequential(
            nn.Conv1d(len(self.gripper_channels), gripper_hidden_channels, 5, padding=2),
            nn.BatchNorm1d(gripper_hidden_channels),
            nn.ReLU(),
            nn.Conv1d(gripper_hidden_channels, gripper_hidden_channels, 5, padding=2),
            nn.BatchNorm1d(gripper_hidden_channels),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_channels + 2 * gripper_hidden_channels, number_of_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        main_features = self.main_branch(inputs).mean(dim=-1)
        gripper_features = self.gripper_branch(inputs[:, self.gripper_channels])
        # Mean and max: max keeps "how closed did the gripper get", which a mean would blur.
        gripper_summary = torch.cat(
            [gripper_features.mean(dim=-1), gripper_features.amax(dim=-1)], dim=-1
        )
        return self.classifier(torch.cat([main_features, gripper_summary], dim=-1))


def summary_statistics(inputs: torch.Tensor) -> torch.Tensor:
    """Per channel: mean, std, min, max, first and last value -> shape (batch, 6 * channels)."""
    return torch.cat(
        [
            inputs.mean(dim=-1),
            inputs.std(dim=-1),
            inputs.amin(dim=-1),
            inputs.amax(dim=-1),
            inputs[..., 0],
            inputs[..., -1],
        ],
        dim=-1,
    )


class StatisticsFusionClassifier(nn.Module):
    """A temporal backbone plus a "level" branch on per-channel summary statistics.

    Error analysis of the first experiments showed that the Random Forest relies most on
    absolute levels of the gripper opening (its mean, minimum, first and last value), which
    encode the gear size. Convolutions followed by average pooling see such levels only
    indirectly, and with ~500 training clips they did not learn them reliably. This branch
    gives the network the same summary statistics the Random Forest receives, computed
    inside the model on the normalised input, while the backbone still learns the temporal
    shape of the motion. Both feature vectors are concatenated before the classifier.
    """

    def __init__(
        self,
        input_channels: int,
        number_of_classes: int,
        backbone: str = "tcn",
        backbone_hyperparameters: dict | None = None,
        statistics_hidden_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = MODEL_CLASSES[backbone](
            input_channels, number_of_classes, **(backbone_hyperparameters or {})
        )
        self.statistics_branch = nn.Sequential(
            nn.Linear(6 * input_channels, statistics_hidden_channels),
            nn.BatchNorm1d(statistics_hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(
                self.backbone.feature_dimension + statistics_hidden_channels, number_of_classes
            ),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        temporal_features = self.backbone.extract_features(inputs)
        level_features = self.statistics_branch(summary_statistics(inputs))
        return self.classifier(torch.cat([temporal_features, level_features], dim=-1))


MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "cnn": ConvolutionalClassifier,
    "tcn": TemporalConvolutionalClassifier,
    "gru": RecurrentClassifier,
    "two_branch": TwoBranchClassifier,
    "statistics_fusion": StatisticsFusionClassifier,
}


def build_model(
    architecture: str, input_channels: int, number_of_classes: int, **hyperparameters
) -> nn.Module:
    if architecture not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown architecture {architecture!r}; choose from {list(MODEL_CLASSES)}"
        )
    return MODEL_CLASSES[architecture](input_channels, number_of_classes, **hyperparameters)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
