from __future__ import annotations

import torch
from torch import nn


class SpatialResidualBlock(nn.Module):
    """Same-resolution residual block without resampling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
            nn.SiLU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
        )
        self.activation = nn.SiLU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(values + 0.25 * self.body(values))


class SpatialConditionalPredictor(nn.Module):
    """Predict patch HF statistics from the full LF patch grid."""

    def __init__(
        self,
        context_channels: int = 19,
        hidden_channels: int = 64,
        target_channels: int = 5,
        blocks: int = 3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(context_channels, hidden_channels, kernel_size=1),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[
                SpatialResidualBlock(hidden_channels)
                for _ in range(blocks)
            ]
        )
        self.head = nn.Conv2d(
            hidden_channels, target_channels, kernel_size=1
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(values)))
