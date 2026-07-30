from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from cyclo_pilot.csd import CSDPatchConfig, load_luma_center_crop, swt_subbands
from cyclo_pilot.csd_full_v3 import FullSpatialPredictor


PIVOT_FEATURE_NAMES = (
    "log_residual_energy",
    "covariance_anisotropy",
    "effective_rank_deficit",
    "spatial_whiteness",
    "low_frequency_dependence",
)


@dataclass(frozen=True)
class PivotFeatureBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    features: np.ndarray
    gains: np.ndarray


@dataclass(frozen=True)
class PivotReference:
    feature_names: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    squared_cap: float


def _correlation(
    left: np.ndarray, right: np.ndarray, epsilon: float
) -> float:
    x = np.asarray(left, dtype=np.float64).reshape(-1)
    y = np.asarray(right, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denominator = math.sqrt(
        float(np.mean(x**2)) * float(np.mean(y**2))
    )
    if denominator <= epsilon:
        return 0.0
    return float(np.mean(x * y) / denominator)


def _lagged_correlation(
    values: np.ndarray, dy: int, dx: int, epsilon: float
) -> float:
    if dy >= 0:
        left_y = slice(0, values.shape[0] - dy)
        right_y = slice(dy, values.shape[0])
    else:
        left_y = slice(-dy, values.shape[0])
        right_y = slice(0, values.shape[0] + dy)
    if dx >= 0:
        left_x = slice(0, values.shape[1] - dx)
        right_x = slice(dx, values.shape[1])
    else:
        left_x = slice(-dx, values.shape[1])
        right_x = slice(0, values.shape[1] + dx)
    return _correlation(
        values[left_y, left_x],
        values[right_y, right_x],
        epsilon,
    )


def residual_geometry_features(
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
    if values.shape[0] < 2:
        raise ValueError("at least two subbands are required")
    clipped = np.clip(values, -residual_clip, residual_clip)
    log_energy = math.log(float(np.mean(clipped**2)) + epsilon)

    samples = clipped[:, ::spatial_stride, ::spatial_stride].reshape(
        clipped.shape[0], -1
    ).T
    samples = samples - np.mean(samples, axis=0, keepdims=True)
    covariance = samples.T @ samples / max(len(samples) - 1, 1)
    dimension = covariance.shape[0]
    trace = float(np.trace(covariance))
    normalized = dimension * covariance / max(trace, epsilon)
    anisotropy = float(
        np.sum((normalized - np.eye(dimension)) ** 2) / dimension
    )
    eigenvalues = np.maximum(
        np.linalg.eigvalsh(covariance), epsilon
    )
    proportions = eigenvalues / np.sum(eigenvalues)
    effective_rank = float(
        np.exp(-np.sum(proportions * np.log(proportions)))
    )
    rank_deficit = 1.0 - effective_rank / dimension

    whiteness_terms = [
        _lagged_correlation(band, dy, dx, epsilon) ** 2
        for band in clipped
        for dy, dx in lags
    ]
    whiteness = float(np.mean(whiteness_terms))

    dependence_terms: list[float] = []
    for band, approximation in zip(clipped, low, strict=True):
        gradient_y, gradient_x = np.gradient(approximation)
        for nuisance in (approximation, gradient_y, gradient_x):
            dependence_terms.append(
                _correlation(band, nuisance, epsilon) ** 2
            )
    dependence = float(np.mean(dependence_terms))
    output = np.asarray(
        (
            log_energy,
            anisotropy,
            rank_deficit,
            whiteness,
            dependence,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Non-finite residual geometry feature")
    return output


def extract_pivot_features(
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
) -> PivotFeatureBatch:
    expected_names = tuple(checkpoint["subband_names"])
    raw_mean = model.target_mean.detach().cpu().numpy()
    raw_scale = model.target_scale.detach().cpu().numpy()
    crop = np.s_[border:-border, border:-border]
    loader = luma_loader or load_luma_center_crop
    rows: list[np.ndarray] = []
    gain_rows: list[np.ndarray] = []
    accepted: list[str] = []
    constant = math.log(2.0 * math.pi)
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
        conditional_error = target - mean_np
        residual = conditional_error / scale_np
        rows.append(
            residual_geometry_features(
                residual,
                context,
                residual_clip,
                spatial_stride,
                lags,
                epsilon,
            )
        )

        raw_mean_map = raw_mean[:, None, None]
        raw_scale_map = raw_scale[:, None, None]
        unconditional_error = target - raw_mean_map
        conditional_mse = np.mean(
            conditional_error**2, axis=(1, 2)
        )
        unconditional_mse = np.mean(
            unconditional_error**2, axis=(1, 2)
        )
        conditional_nll = np.mean(
            0.5
            * (
                residual**2
                + 2.0 * np.log(scale_np)
                + constant
            ),
            axis=(1, 2),
        )
        unconditional_nll = np.mean(
            0.5
            * (
                (unconditional_error / raw_scale_map) ** 2
                + 2.0 * np.log(raw_scale_map)
                + constant
            ),
            axis=(1, 2),
        )
        gain_rows.append(
            np.stack(
                (
                    np.log(
                        (conditional_mse + epsilon)
                        / (unconditional_mse + epsilon)
                    ),
                    conditional_nll - unconditional_nll,
                ),
                axis=1,
            )
        )
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted pivot {index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError("No eligible images produced pivot features")
    return PivotFeatureBatch(
        paths=accepted,
        subband_names=expected_names,
        features=np.stack(rows),
        gains=np.stack(gain_rows),
    )


def fit_pivot_reference(
    features: np.ndarray,
    mad_floor: float,
    squared_cap: float,
) -> tuple[PivotReference, dict[str, object]]:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(PIVOT_FEATURE_NAMES):
        raise ValueError("Unexpected pivot feature matrix shape")
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    floored = mad < mad_floor
    scale = np.maximum(mad, mad_floor)
    return (
        PivotReference(
            feature_names=PIVOT_FEATURE_NAMES,
            center=center,
            scale=scale,
            squared_cap=float(squared_cap),
        ),
        {
            "image_count": len(values),
            "mad_floor_count": int(np.sum(floored)),
            "center": center.tolist(),
            "scale": scale.tolist(),
        },
    )


def score_pivot(
    features: np.ndarray, reference: PivotReference
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)
    standardized = (
        values - reference.center[None, :]
    ) / reference.scale[None, :]
    components = np.minimum(
        standardized**2, reference.squared_cap
    )
    return np.mean(components, axis=1), components


def worst_source_quantile(
    scores_by_source: dict[str, np.ndarray],
    quantile: float,
) -> tuple[float, dict[str, float]]:
    source_thresholds = {
        source: float(
            np.quantile(
                np.asarray(scores, dtype=np.float64),
                quantile,
                method="higher",
            )
        )
        for source, scores in scores_by_source.items()
    }
    return max(source_thresholds.values()), source_thresholds


def reference_to_arrays(
    reference: PivotReference,
) -> dict[str, np.ndarray]:
    return {
        "feature_names": np.asarray(reference.feature_names),
        "center": reference.center,
        "scale": reference.scale,
        "squared_cap": np.asarray(reference.squared_cap),
    }


def reference_from_arrays(
    source: np.lib.npyio.NpzFile,
) -> PivotReference:
    return PivotReference(
        feature_names=tuple(
            str(value) for value in source["feature_names"].tolist()
        ),
        center=source["center"],
        scale=source["scale"],
        squared_cap=float(source["squared_cap"]),
    )
