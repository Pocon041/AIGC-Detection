from __future__ import annotations

import math

import numpy as np
import torch
from scipy.fft import dctn
from torch import nn


PATCH_SIZE = 16
CONTEXT_DCT_SIZE = 4
TARGET_NAMES = (
    "tail_minus_mid",
    "ultratail_minus_mid",
    "high_fraction_logit",
    "high_entropy",
    "top10_concentration",
)
RESIDUAL_STATISTICS = (
    "mean",
    "median",
    "mean_absolute",
    "rms",
    "absolute_q90",
    "standard_deviation",
)


def conditional_context_names() -> tuple[str, ...]:
    names = ["patch_mean", "patch_log_standard_deviation"]
    names.extend(
        f"low_dct_{row}_{column}"
        for row in range(CONTEXT_DCT_SIZE)
        for column in range(CONTEXT_DCT_SIZE)
        if (row, column) != (0, 0)
    )
    names.extend(("log_mid_to_low_energy", "gradient_anisotropy"))
    return tuple(names)


def conditional_target_names() -> tuple[str, ...]:
    return TARGET_NAMES


def conditional_residual_feature_names() -> tuple[str, ...]:
    names = [
        f"conditional_{target}_{statistic}"
        for target in TARGET_NAMES
        for statistic in RESIDUAL_STATISTICS
    ]
    names.extend(
        f"conditional_{target}_neighbor_autocorrelation"
        for target in TARGET_NAMES
    )
    names.extend(
        f"conditional_correlation_{TARGET_NAMES[first]}__"
        f"{TARGET_NAMES[second]}"
        for first in range(len(TARGET_NAMES))
        for second in range(first + 1, len(TARGET_NAMES))
    )
    return tuple(names)


def _patches(image: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    height = image.shape[0] // size * size
    width = image.shape[1] // size * size
    top = (image.shape[0] - height) // 2
    left = (image.shape[1] - width) // 2
    cropped = image[top : top + height, left : left + width]
    return (
        cropped.reshape(height // size, size, width // size, size)
        .transpose(0, 2, 1, 3)
        .reshape(-1, size, size)
    )


def conditional_spectral_tokens(
    luma: np.ndarray,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 64:
        raise ValueError("luma must be a two-dimensional image >=64 pixels")
    patches = _patches(image) / 255.0
    grid_shape = (
        image.shape[0] // PATCH_SIZE,
        image.shape[1] // PATCH_SIZE,
    )
    means = np.mean(patches, axis=(1, 2))
    centered = patches - means[:, None, None]
    standard_deviation = np.std(centered, axis=(1, 2))
    window = np.outer(
        np.hanning(PATCH_SIZE), np.hanning(PATCH_SIZE)
    )
    coefficients = dctn(
        centered * window[None, :, :],
        axes=(-2, -1),
        norm="ortho",
    )
    power = coefficients**2

    low_block = coefficients[
        :, :CONTEXT_DCT_SIZE, :CONTEXT_DCT_SIZE
    ].copy()
    low_block[:, 0, 0] = 0.0
    low_norm = np.sqrt(np.sum(low_block**2, axis=(1, 2)))
    normalized_low = low_block / np.maximum(
        low_norm[:, None, None], epsilon
    )
    low_coordinates = np.stack(
        [
            normalized_low[:, row, column]
            for row in range(CONTEXT_DCT_SIZE)
            for column in range(CONTEXT_DCT_SIZE)
            if (row, column) != (0, 0)
        ],
        axis=1,
    )

    yy, xx = np.indices((PATCH_SIZE, PATCH_SIZE))
    frequency = np.sqrt(
        (yy / (PATCH_SIZE - 1)) ** 2
        + (xx / (PATCH_SIZE - 1)) ** 2
    ) / math.sqrt(2)
    non_dc = frequency > 0
    low = (frequency > 0) & (frequency < 0.20)
    mid = (frequency >= 0.20) & (frequency < 0.45)
    tail = (frequency >= 0.45) & (frequency < 0.70)
    ultra = frequency >= 0.70
    high = tail | ultra
    low_energy = np.mean(power[:, low], axis=1)
    mid_energy = np.mean(power[:, mid], axis=1)

    vertical_gradient = np.mean(
        np.diff(patches, axis=1) ** 2, axis=(1, 2)
    )
    horizontal_gradient = np.mean(
        np.diff(patches, axis=2) ** 2, axis=(1, 2)
    )
    gradient_anisotropy = (
        horizontal_gradient - vertical_gradient
    ) / np.maximum(
        horizontal_gradient + vertical_gradient, epsilon
    )
    context = np.column_stack(
        (
            means,
            np.log(standard_deviation + epsilon),
            low_coordinates,
            np.log(mid_energy + epsilon)
            - np.log(low_energy + epsilon),
            gradient_anisotropy,
        )
    )

    tail_energy = np.mean(power[:, tail], axis=1)
    ultra_energy = np.mean(power[:, ultra], axis=1)
    total_energy = np.sum(power[:, non_dc], axis=1)
    high_energy = np.sum(power[:, high], axis=1)
    high_fraction = np.clip(
        high_energy / np.maximum(total_energy, epsilon),
        epsilon,
        1.0 - epsilon,
    )
    high_power = power[:, high]
    high_probability = high_power / np.maximum(
        np.sum(high_power, axis=1, keepdims=True), epsilon
    )
    entropy = -np.sum(
        high_probability
        * np.log(np.maximum(high_probability, epsilon)),
        axis=1,
    ) / math.log(high_power.shape[1])
    top_count = max(1, int(math.ceil(0.10 * high_power.shape[1])))
    concentration = np.sum(
        np.sort(high_power, axis=1)[:, -top_count:], axis=1
    ) / np.maximum(np.sum(high_power, axis=1), epsilon)
    target = np.column_stack(
        (
            np.log(tail_energy + epsilon)
            - np.log(mid_energy + epsilon),
            np.log(ultra_energy + epsilon)
            - np.log(mid_energy + epsilon),
            np.log(high_fraction) - np.log1p(-high_fraction),
            entropy,
            concentration,
        )
    )
    if context.shape[1] != len(conditional_context_names()):
        raise RuntimeError("Conditional context feature count mismatch")
    if target.shape[1] != len(conditional_target_names()):
        raise RuntimeError("Conditional target feature count mismatch")
    if not np.all(np.isfinite(context)) or not np.all(
        np.isfinite(target)
    ):
        raise FloatingPointError("Non-finite conditional spectral token")
    return context, target, grid_shape


class ConditionalSpectralMLP(nn.Module):
    def __init__(
        self,
        context_dim: int | None = None,
        hidden_dim: int = 64,
        target_dim: int | None = None,
    ) -> None:
        super().__init__()
        context_dim = context_dim or len(conditional_context_names())
        target_dim = target_dim or len(conditional_target_names())
        self.network = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.network(context)


def conditional_residual_features(
    standardized_residual: np.ndarray,
    grid_shape: tuple[int, int],
    epsilon: float = 1e-8,
) -> np.ndarray:
    residual = np.asarray(standardized_residual, dtype=np.float64)
    if residual.ndim != 2 or residual.shape[1] != len(TARGET_NAMES):
        raise ValueError("standardized_residual has the wrong shape")
    if residual.shape[0] != grid_shape[0] * grid_shape[1]:
        raise ValueError("grid_shape does not match the residual rows")

    features = []
    for values in residual.T:
        absolute = np.abs(values)
        features.extend(
            (
                float(np.mean(values)),
                float(np.median(values)),
                float(np.mean(absolute)),
                float(np.sqrt(np.mean(values**2))),
                float(np.quantile(absolute, 0.90)),
                float(np.std(values)),
            )
        )

    maps = residual.reshape(*grid_shape, residual.shape[1])
    for target_index in range(residual.shape[1]):
        values = maps[:, :, target_index]
        centered = values - np.mean(values)
        variance = float(np.mean(centered**2))
        horizontal = float(
            np.mean(centered[:, 1:] * centered[:, :-1])
        )
        vertical = float(
            np.mean(centered[1:, :] * centered[:-1, :])
        )
        features.append(
            0.5 * (horizontal + vertical) / max(variance, epsilon)
        )

    correlation = np.corrcoef(residual, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    for first in range(residual.shape[1]):
        for second in range(first + 1, residual.shape[1]):
            features.append(float(correlation[first, second]))

    output = np.asarray(features, dtype=np.float64)
    if len(output) != len(conditional_residual_feature_names()):
        raise RuntimeError("Conditional residual feature count mismatch")
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Non-finite conditional residual feature")
    return output
