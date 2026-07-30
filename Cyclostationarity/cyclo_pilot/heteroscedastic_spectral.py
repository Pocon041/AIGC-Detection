from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cyclo_pilot.conditional_spectral import (
    PATCH_SIZE,
    conditional_context_names,
    conditional_spectral_tokens,
    conditional_target_names,
)


PHASE_OFFSETS = ((0, 0), (0, 8), (8, 0), (8, 8))


def multiphase_conditional_tokens(
    luma: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 64:
        raise ValueError("luma must be a two-dimensional image >=64 pixels")
    output = []
    for row_offset, column_offset in PHASE_OFFSETS:
        cropped = image[row_offset:, column_offset:]
        if (
            cropped.shape[0] < PATCH_SIZE
            or cropped.shape[1] < PATCH_SIZE
        ):
            raise ValueError("phase crop is smaller than one patch")
        output.append(conditional_spectral_tokens(cropped))
    return output


class HeteroscedasticSpectralMLP(nn.Module):
    def __init__(
        self,
        context_dim: int | None = None,
        hidden_dim: int = 96,
        target_dim: int | None = None,
        scale_minimum: float = 0.05,
    ) -> None:
        super().__init__()
        context_dim = context_dim or len(conditional_context_names())
        target_dim = target_dim or len(conditional_target_names())
        self.scale_minimum = float(scale_minimum)
        self.trunk = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, target_dim)
        self.scale_head = nn.Linear(hidden_dim, target_dim)

    def forward(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(context)
        mean = self.mean_head(hidden)
        scale = F.softplus(self.scale_head(hidden)) + self.scale_minimum
        return mean, scale


def gaussian_nll(
    target: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    residual = (target - mean) / scale
    return 0.5 * torch.mean(residual**2 + 2.0 * torch.log(scale))


def heteroscedastic_objective(
    target: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    mean_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nll = gaussian_nll(target, mean, scale)
    mean_loss = F.smooth_l1_loss(mean, target)
    total = nll + float(mean_loss_weight) * mean_loss
    return total, nll, mean_loss
