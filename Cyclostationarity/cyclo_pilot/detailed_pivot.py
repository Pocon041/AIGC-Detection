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


PER_BAND_FEATURES = (
    "mean",
    "log_energy",
    "skewness",
    "excess_kurtosis",
    "spatial_whiteness",
    "low_frequency_dependence",
)


@dataclass(frozen=True)
class DetailedPivotBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray


def detailed_feature_names(
    subband_names: tuple[str, ...],
) -> tuple[str, ...]:
    names = [
        f"{feature}_{band}"
        for feature in PER_BAND_FEATURES
        for band in subband_names
    ]
    names.extend(
        f"normalized_covariance_{subband_names[left]}__"
        f"{subband_names[right]}"
        for left in range(len(subband_names))
        for right in range(left, len(subband_names))
    )
    return tuple(names)


def detailed_residual_features(
    residual: np.ndarray,
    context: np.ndarray,
    residual_clip: float,
    spatial_stride: int,
    lags: tuple[tuple[int, int], ...],
    epsilon: float = 1e-8,
) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float64)
    low = np.asarray(context, dtype=np.float64)
    if values.ndim != 3 or low.shape != values.shape:
        raise ValueError("residual and context must be [subband,H,W]")
    clipped = np.clip(values, -residual_clip, residual_clip)

    means: list[float] = []
    log_energies: list[float] = []
    skewness: list[float] = []
    kurtosis: list[float] = []
    whiteness: list[float] = []
    dependence: list[float] = []
    for band, approximation in zip(clipped, low, strict=True):
        mean = float(np.mean(band))
        centered = band - mean
        variance = float(np.mean(centered**2))
        standard_deviation = math.sqrt(max(variance, epsilon))
        means.append(mean)
        log_energies.append(
            math.log(float(np.mean(band**2)) + epsilon)
        )
        skewness.append(
            float(np.mean(centered**3) / standard_deviation**3)
        )
        kurtosis.append(
            float(np.mean(centered**4) / max(variance**2, epsilon))
            - 3.0
        )
        whiteness.append(
            float(
                np.mean(
                    [
                        _lagged_correlation(
                            band, dy, dx, epsilon
                        )
                        ** 2
                        for dy, dx in lags
                    ]
                )
            )
        )
        gradient_y, gradient_x = np.gradient(approximation)
        dependence.append(
            float(
                np.mean(
                    [
                        _correlation(band, nuisance, epsilon) ** 2
                        for nuisance in (
                            approximation,
                            gradient_y,
                            gradient_x,
                        )
                    ]
                )
            )
        )

    samples = clipped[:, ::spatial_stride, ::spatial_stride].reshape(
        clipped.shape[0], -1
    ).T
    samples = samples - np.mean(samples, axis=0, keepdims=True)
    covariance = samples.T @ samples / max(len(samples) - 1, 1)
    dimension = covariance.shape[0]
    normalized = (
        dimension
        * covariance
        / max(float(np.trace(covariance)), epsilon)
    )
    covariance_upper = [
        float(normalized[left, right])
        for left in range(dimension)
        for right in range(left, dimension)
    ]
    output = np.asarray(
        (
            *means,
            *log_energies,
            *skewness,
            *kurtosis,
            *whiteness,
            *dependence,
            *covariance_upper,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Non-finite detailed pivot feature")
    return output


def extract_detailed_pivot_features(
    paths: list[Path],
    model: FullSpatialPredictor,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    residual_clip: float,
    spatial_stride: int,
    lags: tuple[tuple[int, int], ...],
    epsilon: float = 1e-8,
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> DetailedPivotBatch:
    expected_names = tuple(checkpoint["subband_names"])
    feature_names = detailed_feature_names(expected_names)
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
            detailed_residual_features(
                residual=residual,
                context=context,
                residual_clip=residual_clip,
                spatial_stride=spatial_stride,
                lags=lags,
                epsilon=epsilon,
            )
        )
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted detailed pivot "
                f"{index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError(
            "No eligible images produced detailed pivot features"
        )
    return DetailedPivotBatch(
        paths=accepted,
        subband_names=expected_names,
        feature_names=feature_names,
        features=np.stack(rows),
    )
