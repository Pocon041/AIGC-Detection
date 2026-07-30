from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


BINOMIAL_2D = np.asarray(
    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
    dtype=np.float32,
) / 16.0


def depthwise_binomial(
    tensor: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    channels = tensor.shape[1]
    kernel = torch.as_tensor(
        BINOMIAL_2D,
        device=tensor.device,
        dtype=tensor.dtype,
    )[None, None].repeat(channels, 1, 1, 1)
    filtered = F.conv2d(
        F.pad(tensor, (1, 1, 1, 1), mode="reflect"),
        kernel,
        groups=channels,
    )
    return tensor + strength * (filtered - tensor)


def robust_reference(
    rows: list[dict[str, float]],
    features: Iterable[str],
    floor: float = 1e-6,
) -> dict[str, dict[str, float]]:
    output = {}
    for feature in features:
        values = np.asarray([row[feature] for row in rows], dtype=np.float64)
        median = float(np.median(values))
        scale = float(1.4826 * np.median(np.abs(values - median)))
        output[feature] = {"center": median, "scale": max(scale, floor)}
    return output


def z_features(
    row: dict[str, float],
    reference: dict[str, dict[str, float]],
) -> dict[str, float]:
    return {
        feature: float(
            (row[feature] - parameters["center"]) / parameters["scale"]
        )
        for feature, parameters in reference.items()
    }


def median_bootstrap_interval(
    values: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    medians = np.median(values[indices], axis=1)
    return [float(x) for x in np.quantile(medians, (0.025, 0.975))]


def paired_median_difference_interval(
    first: np.ndarray,
    second: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    return median_bootstrap_interval(
        np.asarray(first) - np.asarray(second),
        replicates,
        seed,
    )


def sign_flip_pvalue(
    values: np.ndarray,
    replicates: int,
    seed: int,
) -> float:
    values = np.asarray(values, dtype=np.float64)
    observed = float(np.median(values))
    rng = np.random.default_rng(seed)
    signs = rng.choice(
        np.asarray([-1.0, 1.0]),
        size=(replicates, len(values)),
    )
    null_statistics = np.median(signs * values[None], axis=1)
    return float((1 + np.sum(null_statistics >= observed)) / (replicates + 1))


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        value = min(1.0, (count - rank) * pvalues[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def psnr(
    baseline: torch.Tensor,
    intervention: torch.Tensor,
) -> np.ndarray:
    mse = torch.mean(
        (baseline.float() - intervention.float()) ** 2,
        dim=(1, 2, 3),
    )
    values = 10.0 * torch.log10(4.0 / torch.clamp(mse, min=1e-12))
    return values.detach().cpu().numpy()
