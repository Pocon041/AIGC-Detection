from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    swt_subbands,
)
from cyclo_pilot.csd_full_v3 import FullSpatialPredictor
from cyclo_pilot.pivot import _correlation, _lagged_correlation


LOCAL_ENERGY_STATISTICS = (
    "median",
    "iqr",
    "upper_tail",
    "standard_deviation",
    "cvar90",
)

DEFAULT_ENVELOPE_LAGS = (
    (1, 0),
    (0, 1),
    (1, 1),
    (1, -1),
    (2, 0),
    (0, 2),
    (4, 0),
    (0, 4),
)

DEFAULT_RESIDUAL_LAGS = (
    (1, 0),
    (0, 1),
    (2, 0),
    (0, 2),
    (4, 0),
    (0, 4),
    (8, 0),
    (0, 8),
)

SPECTRAL_FEATURE_NAMES = (
    "spectrum_tail_powerlaw_residual",
    "spectrum_ultratail_powerlaw_residual",
    "spectrum_tail_minus_mid",
    "spectrum_midband_loglog_slope",
)


@dataclass(frozen=True)
class InnovationSpectrumBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray


def innovation_spectrum_feature_names(
    subband_names: tuple[str, ...],
    envelope_lags: tuple[tuple[int, int], ...] = DEFAULT_ENVELOPE_LAGS,
    residual_lags: tuple[tuple[int, int], ...] = DEFAULT_RESIDUAL_LAGS,
) -> tuple[str, ...]:
    names = [
        f"local_energy_{statistic}_{band}"
        for statistic in LOCAL_ENERGY_STATISTICS
        for band in subband_names
    ]
    names.extend(
        f"local_energy_correlation_{subband_names[left]}__"
        f"{subband_names[right]}"
        for left in range(len(subband_names))
        for right in range(left + 1, len(subband_names))
    )
    names.extend(
        f"local_energy_autocorrelation_dy{dy}_dx{dx}_{band}"
        for dy, dx in envelope_lags
        for band in subband_names
    )
    names.extend(
        f"residual_autocorrelation_dy{dy}_dx{dx}_{band}"
        for dy, dx in residual_lags
        for band in subband_names
    )
    names.extend(
        f"local_energy_context_gradient_correlation_{band}"
        for band in subband_names
    )
    names.extend(
        f"local_energy_predicted_scale_correlation_{band}"
        for band in subband_names
    )
    names.extend(SPECTRAL_FEATURE_NAMES)
    return tuple(names)


def _patch_mean(values: np.ndarray, patch_size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("values must be [channel,H,W]")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    height = array.shape[1] // patch_size * patch_size
    width = array.shape[2] // patch_size * patch_size
    if height < patch_size or width < patch_size:
        raise ValueError("patch_size exceeds the spatial support")
    top = (array.shape[1] - height) // 2
    left = (array.shape[2] - width) // 2
    cropped = array[:, top : top + height, left : left + width]
    grid_height = height // patch_size
    grid_width = width // patch_size
    return cropped.reshape(
        array.shape[0],
        grid_height,
        patch_size,
        grid_width,
        patch_size,
    ).mean(axis=(2, 4))


def radial_spectrum_features(
    luma: np.ndarray,
    epsilon: float = 1e-12,
) -> np.ndarray:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 32:
        raise ValueError("luma must be a two-dimensional image >=32 pixels")
    height, width = image.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    centered = (image - np.mean(image)) * window
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2

    yy, xx = np.indices(image.shape)
    radius = np.sqrt(
        ((yy - (height - 1) / 2) / (height / 2)) ** 2
        + ((xx - (width - 1) / 2) / (width / 2)) ** 2
    )
    edges = np.linspace(0.0, 0.72, 73)
    indices = np.clip(
        np.digitize(radius.reshape(-1), edges) - 1,
        0,
        len(edges) - 2,
    )
    counts = np.bincount(indices, minlength=len(edges) - 1)
    spectrum = np.bincount(
        indices,
        weights=power.reshape(-1),
        minlength=len(edges) - 1,
    ) / np.maximum(counts, 1)
    log_spectrum = np.log(spectrum + epsilon)
    centers = (edges[:-1] + edges[1:]) / 2

    populated = counts > 0
    middle = (
        (centers >= 0.06)
        & (centers <= 0.32)
        & populated
    )
    design = np.column_stack(
        (np.log(centers[middle] + epsilon), np.ones(np.sum(middle)))
    )
    slope, intercept = np.linalg.lstsq(
        design, log_spectrum[middle], rcond=None
    )[0]
    fitted = slope * np.log(centers + epsilon) + intercept
    residual = log_spectrum - fitted
    tail = (
        (centers >= 0.42)
        & (centers <= 0.68)
        & populated
    )
    ultratail = (
        (centers >= 0.55)
        & (centers <= 0.70)
        & populated
    )
    mid_high = (
        (centers >= 0.20)
        & (centers <= 0.32)
        & populated
    )
    output = np.asarray(
        (
            np.mean(residual[tail]),
            np.mean(residual[ultratail]),
            np.mean(log_spectrum[tail])
            - np.mean(log_spectrum[mid_high]),
            slope,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Non-finite radial spectrum feature")
    return output


def conditional_innovation_spectrum_features(
    residual: np.ndarray,
    context: np.ndarray,
    predicted_scale: np.ndarray,
    luma: np.ndarray,
    residual_clip: float,
    patch_size: int,
    envelope_lags: tuple[
        tuple[int, int], ...
    ] = DEFAULT_ENVELOPE_LAGS,
    residual_lags: tuple[
        tuple[int, int], ...
    ] = DEFAULT_RESIDUAL_LAGS,
    epsilon: float = 1e-8,
) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float64)
    low = np.asarray(context, dtype=np.float64)
    scale = np.asarray(predicted_scale, dtype=np.float64)
    if values.ndim != 3 or low.shape != values.shape:
        raise ValueError("residual and context must be [subband,H,W]")
    if scale.shape != values.shape:
        raise ValueError("predicted_scale must match residual")
    clipped = np.clip(values, -residual_clip, residual_clip)

    local_energy = np.log(
        _patch_mean(clipped**2, patch_size) + epsilon
    )
    flattened_energy = local_energy.reshape(len(values), -1)
    medians = np.median(flattened_energy, axis=1)
    q10, q25, q75, q90 = np.quantile(
        flattened_energy, (0.10, 0.25, 0.75, 0.90), axis=1
    )
    standard_deviation = np.std(flattened_energy, axis=1)
    cvar90 = np.asarray(
        [
            np.mean(row[row >= threshold])
            for row, threshold in zip(
                flattened_energy, q90, strict=True
            )
        ]
    )
    local_statistics = (
        medians,
        q75 - q25,
        q90 - medians,
        standard_deviation,
        cvar90,
    )

    centered_energy = (
        flattened_energy
        - np.mean(flattened_energy, axis=1, keepdims=True)
    )
    energy_covariance = (
        centered_energy @ centered_energy.T
        / max(centered_energy.shape[1] - 1, 1)
    )
    energy_scale = np.sqrt(
        np.maximum(np.diag(energy_covariance), epsilon)
    )
    energy_correlation = energy_covariance / np.maximum(
        energy_scale[:, None] * energy_scale[None, :], epsilon
    )
    cross_energy = [
        float(energy_correlation[left, right])
        for left in range(len(values))
        for right in range(left + 1, len(values))
    ]

    def safe_lagged_correlation(
        field: np.ndarray, dy: int, dx: int
    ) -> float:
        if abs(dy) >= field.shape[0] or abs(dx) >= field.shape[1]:
            return 0.0
        return _lagged_correlation(field, dy, dx, epsilon)

    envelope_autocorrelation = [
        safe_lagged_correlation(energy_map, dy, dx)
        for dy, dx in envelope_lags
        for energy_map in local_energy
    ]
    residual_autocorrelation = [
        safe_lagged_correlation(band, dy, dx)
        for dy, dx in residual_lags
        for band in clipped
    ]

    gradient_energy = []
    for approximation in low:
        gradient_y, gradient_x = np.gradient(approximation)
        gradient_energy.append(gradient_y**2 + gradient_x**2)
    local_gradient = np.log(
        _patch_mean(np.stack(gradient_energy), patch_size) + epsilon
    )
    local_scale = np.log(
        _patch_mean(scale**2, patch_size) + epsilon
    )
    context_alignment = [
        _correlation(energy, gradient, epsilon)
        for energy, gradient in zip(
            local_energy, local_gradient, strict=True
        )
    ]
    scale_alignment = [
        _correlation(energy, uncertainty, epsilon)
        for energy, uncertainty in zip(
            local_energy, local_scale, strict=True
        )
    ]

    output = np.asarray(
        (
            *(value for statistic in local_statistics for value in statistic),
            *cross_energy,
            *envelope_autocorrelation,
            *residual_autocorrelation,
            *context_alignment,
            *scale_alignment,
            *radial_spectrum_features(luma),
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(output)):
        raise FloatingPointError(
            "Non-finite conditional innovation spectrum feature"
        )
    return output


def extract_innovation_spectrum_features(
    paths: list[Path],
    model: FullSpatialPredictor,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    residual_clip: float,
    patch_size: int,
    envelope_lags: tuple[
        tuple[int, int], ...
    ] = DEFAULT_ENVELOPE_LAGS,
    residual_lags: tuple[
        tuple[int, int], ...
    ] = DEFAULT_RESIDUAL_LAGS,
    epsilon: float = 1e-8,
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> InnovationSpectrumBatch:
    expected_names = tuple(checkpoint["subband_names"])
    feature_names = innovation_spectrum_feature_names(
        expected_names, envelope_lags, residual_lags
    )
    crop = np.s_[border:-border, border:-border]
    loader = luma_loader or load_luma_center_crop
    rows: list[np.ndarray] = []
    accepted: list[str] = []
    for index, path in enumerate(paths):
        try:
            luma = loader(path, wavelet_config.resolution)
        except (OSError, ValueError):
            continue
        bands = swt_subbands(luma, wavelet_config)
        names = tuple(row[0] for row in bands)
        if names != expected_names:
            raise RuntimeError("Checkpoint and SWT subband order differ")
        contexts_full = np.stack([row[1] for row in bands])
        target_full = np.stack([row[2] for row in bands])
        contexts = torch.from_numpy(contexts_full[:, None]).to(device)
        subbands = torch.arange(len(bands), device=device)
        with torch.inference_mode():
            mean, scale = model(contexts, subbands)
        mean_np = mean.float().cpu().numpy()[:, crop[0], crop[1]]
        scale_np = scale.float().cpu().numpy()[:, crop[0], crop[1]]
        target = target_full[:, crop[0], crop[1]]
        context = contexts_full[:, crop[0], crop[1]]
        residual = (target - mean_np) / scale_np
        rows.append(
            conditional_innovation_spectrum_features(
                residual=residual,
                context=context,
                predicted_scale=scale_np,
                luma=luma,
                residual_clip=residual_clip,
                patch_size=patch_size,
                envelope_lags=envelope_lags,
                residual_lags=residual_lags,
                epsilon=epsilon,
            )
        )
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted innovation spectrum "
                f"{index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError(
            "No eligible images produced innovation spectrum features"
        )
    return InnovationSpectrumBatch(
        paths=accepted,
        subband_names=expected_names,
        feature_names=feature_names,
        features=np.stack(rows),
    )
