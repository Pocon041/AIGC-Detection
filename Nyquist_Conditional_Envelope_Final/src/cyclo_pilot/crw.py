from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from cyclo_pilot.csd import CSDPatchConfig, load_luma_center_crop, swt_subbands
from cyclo_pilot.csd_full_v3 import FullSpatialPredictor


LAGS = (
    (1, 0),
    (0, 1),
    (1, 1),
    (1, -1),
    (2, 0),
    (0, 2),
    (2, 2),
    (2, -2),
)
FEATURE_NAMES = (
    "bias",
    "log_energy",
    "corr_1_0",
    "corr_0_1",
    "corr_1_1",
    "corr_1_-1",
    "corr_2_0",
    "corr_0_2",
    "corr_2_2",
    "corr_2_-2",
)


@dataclass
class CRWFeatureBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    conditional: np.ndarray
    unconditional: np.ndarray


@dataclass
class GainFeatureBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    gains: np.ndarray


@dataclass
class CRWReference:
    feature_count: int
    median: np.ndarray
    scale: np.ndarray
    location: np.ndarray
    precision: np.ndarray


def load_full_predictor(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[FullSpatialPredictor, dict[str, object]]:
    saved = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    statistics = saved["statistics"]
    config = saved["model_config"]
    model = FullSpatialPredictor(
        context_mean=statistics["context_mean"].numpy(),
        context_scale=statistics["context_scale"].numpy(),
        target_mean=statistics["target_mean"].numpy(),
        target_scale=statistics["target_scale"].numpy(),
        channels=int(config["channels"]),
        residual_blocks=int(config["residual_blocks"]),
        embedding_dimension=int(config["embedding_dimension"]),
        s_min=float(config["s_min"]),
    )
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval()
    return model, saved


def spatial_whiteness_features(
    residual: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float64)
    center = values - np.mean(values)
    energy = float(np.mean(center**2))
    output = [
        float(np.mean(values)),
        math.log(float(np.mean(values**2)) + epsilon),
    ]
    for dy, dx in LAGS:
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
        correlation = float(
            np.mean(
                center[left_y, left_x] * center[right_y, right_x]
            )
            / max(energy, epsilon)
        )
        output.append(correlation)
    return np.asarray(output, dtype=np.float64)


def extract_crw_features(
    paths: list[Path],
    model: FullSpatialPredictor,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
) -> CRWFeatureBatch:
    expected_names = tuple(checkpoint["subband_names"])
    conditional_rows: list[np.ndarray] = []
    unconditional_rows: list[np.ndarray] = []
    accepted: list[str] = []
    crop = np.s_[border:-border, border:-border]
    raw_mean = model.target_mean.detach().cpu().numpy()
    raw_scale = model.target_scale.detach().cpu().numpy()
    for index, path in enumerate(paths):
        try:
            luma = load_luma_center_crop(path, wavelet_config.resolution)
        except (OSError, ValueError):
            continue
        bands = swt_subbands(luma, wavelet_config)
        names = tuple(row[0] for row in bands)
        if names != expected_names:
            raise RuntimeError("Checkpoint and SWT subband order differ")
        contexts = torch.from_numpy(
            np.stack([row[1] for row in bands])[:, None]
        ).to(device)
        subbands = torch.arange(len(bands), device=device)
        with torch.inference_mode():
            mean, scale = model(contexts, subbands)
        mean_np = mean.float().cpu().numpy()
        scale_np = scale.float().cpu().numpy()
        target = np.stack([row[2] for row in bands])
        conditional_residual = (
            target[:, crop[0], crop[1]]
            - mean_np[:, crop[0], crop[1]]
        ) / scale_np[:, crop[0], crop[1]]
        unconditional_residual = (
            target[:, crop[0], crop[1]]
            - raw_mean[:, None, None]
        ) / raw_scale[:, None, None]
        conditional_rows.append(
            np.stack(
                [
                    spatial_whiteness_features(values)
                    for values in conditional_residual
                ]
            )
        )
        unconditional_rows.append(
            np.stack(
                [
                    spatial_whiteness_features(values)
                    for values in unconditional_residual
                ]
            )
        )
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted {index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError("No eligible images produced CRW features")
    return CRWFeatureBatch(
        paths=accepted,
        subband_names=expected_names,
        conditional=np.stack(conditional_rows),
        unconditional=np.stack(unconditional_rows),
    )


def extract_gain_features(
    paths: list[Path],
    model: FullSpatialPredictor,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    epsilon: float = 1e-8,
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> GainFeatureBatch:
    expected_names = tuple(checkpoint["subband_names"])
    raw_mean = model.target_mean.detach().cpu().numpy()
    raw_scale = model.target_scale.detach().cpu().numpy()
    crop = np.s_[border:-border, border:-border]
    rows: list[np.ndarray] = []
    accepted: list[str] = []
    constant = math.log(2.0 * math.pi)
    loader = luma_loader or load_luma_center_crop
    for index, path in enumerate(paths):
        try:
            luma = loader(path, wavelet_config.resolution)
        except (OSError, ValueError):
            continue
        bands = swt_subbands(luma, wavelet_config)
        names = tuple(row[0] for row in bands)
        if names != expected_names:
            raise RuntimeError("Checkpoint and SWT subband order differ")
        contexts = torch.from_numpy(
            np.stack([row[1] for row in bands])[:, None]
        ).to(device)
        subbands = torch.arange(len(bands), device=device)
        with torch.inference_mode():
            mean, scale = model(contexts, subbands)
        mean_np = mean.float().cpu().numpy()[:, crop[0], crop[1]]
        scale_np = scale.float().cpu().numpy()[:, crop[0], crop[1]]
        target = np.stack([row[2] for row in bands])[
            :, crop[0], crop[1]
        ]
        raw_mean_map = raw_mean[:, None, None]
        raw_scale_map = raw_scale[:, None, None]
        conditional_error = target - mean_np
        unconditional_error = target - raw_mean_map
        conditional_mse = np.mean(conditional_error**2, axis=(1, 2))
        unconditional_mse = np.mean(
            unconditional_error**2, axis=(1, 2)
        )
        log_mse_ratio = np.log(
            (conditional_mse + epsilon)
            / (unconditional_mse + epsilon)
        )
        conditional_nll = np.mean(
            0.5
            * (
                (conditional_error / scale_np) ** 2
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
        rows.append(
            np.stack(
                (log_mse_ratio, conditional_nll - unconditional_nll),
                axis=1,
            )
        )
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted gains {index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError("No eligible images produced gain features")
    return GainFeatureBatch(
        paths=accepted,
        subband_names=expected_names,
        gains=np.stack(rows),
    )


def fit_crw_reference(
    features: np.ndarray,
    feature_count: int,
    mad_floor: float,
) -> tuple[CRWReference, dict[str, object]]:
    values = np.asarray(features, dtype=np.float64)[..., :feature_count]
    subbands = values.shape[1]
    median = np.median(values, axis=0)
    mad = 1.4826 * np.median(
        np.abs(values - median[None, :, :]), axis=0
    )
    floored = mad < mad_floor
    scale = np.maximum(mad, mad_floor)
    location = np.empty((subbands, feature_count), dtype=np.float64)
    precision = np.empty(
        (subbands, feature_count, feature_count), dtype=np.float64
    )
    minimum_eigenvalues: list[float] = []
    condition_numbers: list[float] = []
    for subband in range(subbands):
        standardized = (
            values[:, subband] - median[subband]
        ) / scale[subband]
        estimator = LedoitWolf(assume_centered=False).fit(standardized)
        location[subband] = estimator.location_
        precision[subband] = estimator.precision_
        eigenvalues = np.linalg.eigvalsh(estimator.covariance_)
        minimum_eigenvalues.append(float(np.min(eigenvalues)))
        condition_numbers.append(
            float(np.max(eigenvalues) / np.min(eigenvalues))
        )
    return (
        CRWReference(
            feature_count=feature_count,
            median=median,
            scale=scale,
            location=location,
            precision=precision,
        ),
        {
            "mad_floor_count": int(np.sum(floored)),
            "minimum_covariance_eigenvalue": min(minimum_eigenvalues),
            "maximum_covariance_condition_number": max(condition_numbers),
        },
    )


def score_crw(
    features: np.ndarray,
    reference: CRWReference,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)[
        ..., :reference.feature_count
    ]
    standardized = (
        values - reference.median[None, :, :]
    ) / reference.scale[None, :, :]
    centered = standardized - reference.location[None, :, :]
    subband_scores = np.einsum(
        "nkd,kde,nke->nk",
        centered,
        reference.precision,
        centered,
    ) / reference.feature_count
    return np.mean(subband_scores, axis=1), subband_scores


def reference_to_arrays(
    prefix: str,
    reference: CRWReference,
) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_feature_count": np.asarray(
            reference.feature_count, dtype=np.int64
        ),
        f"{prefix}_median": reference.median,
        f"{prefix}_scale": reference.scale,
        f"{prefix}_location": reference.location,
        f"{prefix}_precision": reference.precision,
    }


def reference_from_arrays(
    source: np.lib.npyio.NpzFile,
    prefix: str,
) -> CRWReference:
    return CRWReference(
        feature_count=int(source[f"{prefix}_feature_count"]),
        median=source[f"{prefix}_median"],
        scale=source[f"{prefix}_scale"],
        location=source[f"{prefix}_location"],
        precision=source[f"{prefix}_precision"],
    )


def conformal_pvalue(value: float, sorted_reference: np.ndarray) -> float:
    reference = np.asarray(sorted_reference, dtype=np.float64)
    count = len(reference) - int(
        np.searchsorted(reference, value, side="left")
    )
    return float((1 + count) / (len(reference) + 1))
