"""Phase and higher-order extensions for conditional wavelet innovations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from cyclo_pilot.csd import CSDPatchConfig, load_luma_center_crop, swt_subbands
from cyclo_pilot.csd_full_v3 import FullSpatialPredictor
from cyclo_pilot.innovation_spectrum import (
    conditional_innovation_spectrum_features,
    innovation_spectrum_feature_names,
)
from cyclo_pilot.pivot import _correlation


@dataclass(frozen=True)
class InnovationPhaseBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray


def phase_feature_names(subbands: tuple[str, ...], kind: str = "all") -> tuple[str, ...]:
    names = [f"residual_skewness_{band}" for band in subbands]
    names += [f"residual_excess_kurtosis_{band}" for band in subbands]
    names += [
        f"signed_residual_correlation_{subbands[a]}__{subbands[b]}"
        for a in range(len(subbands)) for b in range(a + 1, len(subbands))]
    for a in range(len(subbands)):
        for b in range(a + 1, len(subbands)):
            if subbands[a].split("_", 1)[1] == subbands[b].split("_", 1)[1]:
                names.append(
                    f"phase_only_coherence_{subbands[a]}__{subbands[b]}")
    if kind == "moments":
        names = names[:2 * len(subbands)]
    elif kind == "skew":
        names = names[:len(subbands)]
    elif kind == "kurtosis":
        names = names[len(subbands):2 * len(subbands)]
    elif kind == "signed":
        names = [name for name in names if name.startswith("signed_residual")]
    elif kind == "coherence":
        names = [name for name in names if name.startswith("phase_only")]
    elif kind != "all":
        raise ValueError(f"unknown innovation phase feature kind: {kind}")
    return tuple(names)


def conditional_phase_features(residual: np.ndarray, residual_clip: float,
                               epsilon: float = 1e-8,
                               kind: str = "all") -> np.ndarray:
    values = np.clip(np.asarray(residual, dtype=np.float64),
                     -residual_clip, residual_clip)
    flattened = values.reshape(len(values), -1)
    center = np.mean(flattened, axis=1, keepdims=True)
    scale = np.maximum(np.std(flattened, axis=1, keepdims=True), epsilon)
    standardized = (flattened - center) / scale
    skewness = np.mean(standardized ** 3, axis=1)
    kurtosis = np.mean(standardized ** 4, axis=1) - 3.0
    if kind == "moments":
        return np.asarray([*skewness, *kurtosis], dtype=np.float64)
    if kind == "skew":
        return np.asarray(skewness, dtype=np.float64)
    if kind == "kurtosis":
        return np.asarray(kurtosis, dtype=np.float64)
    correlations = [
        _correlation(values[a], values[b], epsilon)
        for a in range(len(values)) for b in range(a + 1, len(values))]

    if kind == "signed":
        return np.asarray(correlations, dtype=np.float64)
    window = np.outer(np.hanning(values.shape[1]), np.hanning(values.shape[2]))
    transforms = [np.fft.fft2((band - np.mean(band)) * window)
                  for band in values]
    # Subbands are sorted j1_h,j1_v,j1_d,j2_h,...; same-orientation pairs
    # therefore have equal index modulo three.
    phase = []
    for a in range(len(values)):
        for b in range(a + 1, len(values)):
            if a % 3 != b % 3:
                continue
            cross = transforms[a] * np.conj(transforms[b])
            magnitude = np.abs(cross)
            mask = magnitude >= np.quantile(magnitude, 0.5)
            unit = cross[mask] / np.maximum(magnitude[mask], epsilon)
            phase.append(float(np.abs(np.mean(unit))))
    if kind == "coherence":
        output = np.asarray(phase, dtype=np.float64)
    elif kind == "all":
        output = np.asarray([*skewness, *kurtosis, *correlations, *phase],
                            dtype=np.float64)
    else:
        raise ValueError(f"unknown innovation phase feature kind: {kind}")
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("non-finite conditional phase feature")
    return output


def extract_innovation_phase_features(
    paths: list[Path], model: FullSpatialPredictor, checkpoint: dict[str, object],
    device: torch.device, wavelet_config: CSDPatchConfig, border: int,
    residual_clip: float, patch_size: int, epsilon: float = 1e-8,
    extra_kind: str = "all",
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> InnovationPhaseBatch:
    expected = tuple(checkpoint["subband_names"])
    names = (innovation_spectrum_feature_names(expected) +
             phase_feature_names(expected, extra_kind))
    crop = np.s_[border:-border, border:-border]
    loader = luma_loader or load_luma_center_crop
    rows, accepted = [], []
    for index, path in enumerate(paths):
        try:
            luma = loader(path, wavelet_config.resolution)
        except (OSError, ValueError):
            continue
        bands = swt_subbands(luma, wavelet_config)
        if tuple(row[0] for row in bands) != expected:
            raise RuntimeError("checkpoint and SWT subband order differ")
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
        base = conditional_innovation_spectrum_features(
            residual, context, scale_np, luma, residual_clip, patch_size,
            epsilon=epsilon)
        extra = conditional_phase_features(
            residual, residual_clip, epsilon, extra_kind)
        rows.append(np.concatenate([base, extra])); accepted.append(str(path))
        if (index + 1) % 32 == 0:
            print(f"  extracted innovation phase {index + 1}/{len(paths)} images",
                  flush=True)
    if not rows:
        raise ValueError("no eligible image produced innovation phase features")
    return InnovationPhaseBatch(accepted, expected, names, np.stack(rows))


__all__ = [
    "InnovationPhaseBatch", "conditional_phase_features",
    "extract_innovation_phase_features", "phase_feature_names",
]
