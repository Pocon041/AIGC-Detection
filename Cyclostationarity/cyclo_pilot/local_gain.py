from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .crw import FullSpatialPredictor
from .csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    swt_subbands,
)


@dataclass(frozen=True)
class LocalGainBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray


def _patch_means(values: np.ndarray, patch_size: int) -> np.ndarray:
    bands, height, width = values.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"{height}x{width} is not divisible by patch size {patch_size}"
        )
    return values.reshape(
        bands,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    ).mean(axis=(2, 4))


def local_feature_names(
    subband_names: tuple[str, ...],
    patch_sizes: tuple[int, ...],
) -> tuple[str, ...]:
    output: list[str] = []
    for patch_size in patch_sizes:
        for statistic in ("q10", "q50", "q90", "iqr"):
            output.extend(
                f"p{patch_size}_{statistic}_{subband}"
                for subband in subband_names
            )
    return tuple(output)


def extract_local_gain_features(
    paths: list[Path],
    model: FullSpatialPredictor,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    patch_sizes: tuple[int, ...] = (16, 32),
    epsilon: float = 1e-8,
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> LocalGainBatch:
    expected_names = tuple(checkpoint["subband_names"])
    feature_names = local_feature_names(expected_names, patch_sizes)
    raw_mean = model.target_mean.detach().cpu().numpy()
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
        contexts = torch.from_numpy(
            np.stack([row[1] for row in bands])[:, None]
        ).to(device)
        subbands = torch.arange(len(bands), device=device)
        with torch.inference_mode():
            mean, _ = model(contexts, subbands)
        mean_np = mean.float().cpu().numpy()[:, crop[0], crop[1]]
        target = np.stack([row[2] for row in bands])[
            :, crop[0], crop[1]
        ]
        conditional_error = (target - mean_np) ** 2
        unconditional_error = (
            target - raw_mean[:, None, None]
        ) ** 2
        features: list[np.ndarray] = []
        for patch_size in patch_sizes:
            conditional_patch = _patch_means(
                conditional_error, patch_size
            )
            unconditional_patch = _patch_means(
                unconditional_error, patch_size
            )
            gain = np.log(
                (conditional_patch + epsilon)
                / (unconditional_patch + epsilon)
            ).reshape(len(bands), -1)
            quantiles = np.quantile(
                gain, (0.1, 0.25, 0.5, 0.75, 0.9), axis=1
            )
            features.extend(
                (
                    quantiles[0],
                    quantiles[2],
                    quantiles[4],
                    quantiles[3] - quantiles[1],
                )
            )
        row = np.concatenate(features).astype(np.float64)
        if not np.all(np.isfinite(row)):
            raise RuntimeError(f"Non-finite local gain feature: {path}")
        rows.append(row)
        accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(
                f"  extracted local gains {index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError("No eligible images produced local gains")
    return LocalGainBatch(
        paths=accepted,
        subband_names=expected_names,
        feature_names=feature_names,
        features=np.stack(rows),
    )
