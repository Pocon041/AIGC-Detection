from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.fft import dct, dctn
from scipy.ndimage import gaussian_filter

from cyclo_pilot.csd import load_luma_center_crop


RADIAL_POOL_COUNT = 16
RADIAL_DCT_COUNT = 8
ANGULAR_BANDS = (
    (0.15, 0.30),
    (0.30, 0.50),
    (0.50, 0.70),
)
ANGULAR_CENTERS = (
    0.0,
    math.pi / 4,
    math.pi / 2,
    3 * math.pi / 4,
)
LOCAL_DCT_DESCRIPTORS = (
    "tail_minus_mid",
    "ultratail_minus_mid",
    "high_fraction_logit",
    "high_entropy",
    "top10_concentration",
)
LOCAL_STATISTICS = (
    "median",
    "iqr",
    "upper_tail",
    "standard_deviation",
    "cvar90",
)
ANTIALIAS_SIGMAS = (0.6, 1.2, 2.0)


@dataclass(frozen=True)
class SpectralDOFBatch:
    paths: list[str]
    feature_names: tuple[str, ...]
    features: np.ndarray


def spectral_dof_feature_names() -> tuple[str, ...]:
    names = [
        f"radial_powerlaw_residual_bin_{index:02d}"
        for index in range(RADIAL_POOL_COUNT)
    ]
    names.extend(
        (
            "radial_tail_minus_mid",
            "radial_tail_powerlaw_residual",
            "radial_ultratail_powerlaw_residual",
            "radial_midband_loglog_slope",
        )
    )
    names.extend(
        f"radial_shape_dct_{index:02d}"
        for index in range(1, RADIAL_DCT_COUNT + 1)
    )
    names.extend(
        f"angular_log_ratio_band{band}_sector{sector}"
        for band in range(len(ANGULAR_BANDS))
        for sector in range(len(ANGULAR_CENTERS))
    )
    names.extend(
        f"local_dct_{descriptor}_{statistic}"
        for descriptor in LOCAL_DCT_DESCRIPTORS
        for statistic in LOCAL_STATISTICS
    )
    names.extend(
        (
            "dct_tail_effective_rank",
            "dct_tail_stable_rank",
            "dct_tail_top_singular_fraction",
            "dct_tail_lower_half_fraction",
        )
    )
    names.extend(
        f"antialias_log_energy_sigma{sigma:g}"
        for sigma in ANTIALIAS_SIGMAS
    )
    names.extend(
        f"antialias_local_std_sigma{sigma:g}"
        for sigma in ANTIALIAS_SIGMAS
    )
    names.extend(
        f"antialias_local_upper_tail_sigma{sigma:g}"
        for sigma in ANTIALIAS_SIGMAS
    )
    return tuple(names)


def _windowed_power(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape
    window = np.outer(np.hanning(height), np.hanning(width))
    centered = (image - np.mean(image)) * window
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    yy, xx = np.indices(image.shape)
    fy = (yy - (height - 1) / 2) / (height / 2)
    fx = (xx - (width - 1) / 2) / (width / 2)
    radius = np.sqrt(fy**2 + fx**2)
    angle = np.mod(np.arctan2(fy, fx), math.pi)
    return power, radius, angle


def _radial_spectrum(
    power: np.ndarray,
    radius: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, np.log(spectrum + epsilon), counts > 0


def _global_radial_features(
    power: np.ndarray,
    radius: np.ndarray,
    epsilon: float,
) -> list[float]:
    centers, log_spectrum, populated = _radial_spectrum(
        power, radius, epsilon
    )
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

    pool_edges = np.linspace(0.20, 0.68, RADIAL_POOL_COUNT + 1)
    pooled = np.asarray(
        [
            np.mean(
                residual[
                    (centers >= pool_edges[index])
                    & (centers < pool_edges[index + 1])
                    & populated
                ]
            )
            for index in range(RADIAL_POOL_COUNT)
        ],
        dtype=np.float64,
    )
    shape_coefficients = dct(pooled, type=2, norm="ortho")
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
    return [
        *pooled.tolist(),
        float(
            np.mean(log_spectrum[tail])
            - np.mean(log_spectrum[mid_high])
        ),
        float(np.mean(residual[tail])),
        float(np.mean(residual[ultratail])),
        float(slope),
        *shape_coefficients[1 : RADIAL_DCT_COUNT + 1].tolist(),
    ]


def _angle_distance(values: np.ndarray, center: float) -> np.ndarray:
    difference = np.abs(values - center)
    return np.minimum(difference, math.pi - difference)


def _angular_features(
    power: np.ndarray,
    radius: np.ndarray,
    angle: np.ndarray,
    epsilon: float,
) -> list[float]:
    output = []
    half_width = math.pi / 8
    for lower, upper in ANGULAR_BANDS:
        radial_mask = (radius >= lower) & (radius < upper)
        band_power = float(np.mean(power[radial_mask]))
        for center in ANGULAR_CENTERS:
            sector = radial_mask & (
                _angle_distance(angle, center) < half_width
            )
            sector_power = float(np.mean(power[sector]))
            output.append(
                math.log(sector_power + epsilon)
                - math.log(band_power + epsilon)
            )
    return output


def _patches(image: np.ndarray, size: int) -> np.ndarray:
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


def _local_dct_features(
    image: np.ndarray,
    epsilon: float,
) -> tuple[list[float], list[float]]:
    size = 16
    patches = _patches(image, size)
    patches = patches - np.mean(patches, axis=(1, 2), keepdims=True)
    window = np.outer(np.hanning(size), np.hanning(size))
    coefficients = dctn(
        patches * window[None, :, :],
        axes=(-2, -1),
        norm="ortho",
    )
    power = coefficients**2
    yy, xx = np.indices((size, size))
    frequency = np.sqrt(
        (yy / (size - 1)) ** 2 + (xx / (size - 1)) ** 2
    ) / math.sqrt(2)
    non_dc = frequency > 0
    mid = (frequency >= 0.20) & (frequency < 0.45)
    tail = (frequency >= 0.45) & (frequency < 0.70)
    ultra = frequency >= 0.70
    high = tail | ultra

    mid_energy = np.mean(power[:, mid], axis=1)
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
    sorted_power = np.sort(high_power, axis=1)
    concentration = np.sum(
        sorted_power[:, -top_count:], axis=1
    ) / np.maximum(np.sum(high_power, axis=1), epsilon)
    descriptors = np.stack(
        (
            np.log(tail_energy + epsilon)
            - np.log(mid_energy + epsilon),
            np.log(ultra_energy + epsilon)
            - np.log(mid_energy + epsilon),
            np.log(high_fraction) - np.log1p(-high_fraction),
            entropy,
            concentration,
        ),
        axis=1,
    )
    statistics = []
    for column in descriptors.T:
        median = float(np.median(column))
        q25, q75, q90 = np.quantile(column, (0.25, 0.75, 0.90))
        statistics.extend(
            (
                median,
                float(q75 - q25),
                float(q90 - median),
                float(np.std(column)),
                float(np.mean(column[column >= q90])),
            )
        )

    normalized_tail = np.sqrt(high_power)
    normalized_tail /= np.maximum(
        np.linalg.norm(normalized_tail, axis=1, keepdims=True),
        epsilon,
    )
    normalized_tail -= np.mean(
        normalized_tail, axis=0, keepdims=True
    )
    singular_values = np.linalg.svd(
        normalized_tail, compute_uv=False, full_matrices=False
    )
    eigenvalues = singular_values**2
    probability = eigenvalues / max(float(np.sum(eigenvalues)), epsilon)
    effective_rank = math.exp(
        -float(
            np.sum(probability * np.log(np.maximum(probability, epsilon)))
        )
    )
    rank_limit = max(1, min(normalized_tail.shape))
    stable_rank = float(
        np.sum(eigenvalues) / max(float(np.max(eigenvalues)), epsilon)
    )
    half = len(probability) // 2
    dof = [
        effective_rank / rank_limit,
        stable_rank / rank_limit,
        float(probability[0]),
        float(np.sum(probability[half:])),
    ]
    return statistics, dof


def _antialias_features(
    image: np.ndarray,
    epsilon: float,
) -> list[float]:
    variance = float(np.var(image))
    log_energy = []
    local_std = []
    local_upper_tail = []
    for sigma in ANTIALIAS_SIGMAS:
        residual = image - gaussian_filter(image, sigma=sigma, mode="reflect")
        log_energy.append(
            math.log(
                float(np.mean(residual**2))
                / max(variance, epsilon)
                + epsilon
            )
        )
        patch_energy = np.log(
            np.mean(_patches(residual**2, 16), axis=(1, 2))
            / max(variance, epsilon)
            + epsilon
        )
        median = float(np.median(patch_energy))
        q90 = float(np.quantile(patch_energy, 0.90))
        local_std.append(float(np.std(patch_energy)))
        local_upper_tail.append(q90 - median)
    return [*log_energy, *local_std, *local_upper_tail]


def spectral_dof_features(
    luma: np.ndarray,
    epsilon: float = 1e-12,
) -> np.ndarray:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 64:
        raise ValueError("luma must be a two-dimensional image >=64 pixels")
    power, radius, angle = _windowed_power(image)
    radial = _global_radial_features(power, radius, epsilon)
    angular = _angular_features(power, radius, angle, epsilon)
    local, dof = _local_dct_features(image, epsilon)
    antialias = _antialias_features(image, epsilon)
    output = np.asarray(
        (*radial, *angular, *local, *dof, *antialias),
        dtype=np.float64,
    )
    if len(output) != len(spectral_dof_feature_names()):
        raise RuntimeError("Spectral DOF feature count mismatch")
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Non-finite spectral DOF feature")
    return output


def extract_spectral_dof_features(
    paths: list[Path],
    resolution: int,
    luma_loader: Callable[[Path, int], np.ndarray] | None = None,
) -> SpectralDOFBatch:
    loader = luma_loader or load_luma_center_crop
    rows = []
    accepted = []
    for index, path in enumerate(paths):
        try:
            luma = loader(path, resolution)
        except (OSError, ValueError):
            continue
        rows.append(spectral_dof_features(luma))
        accepted.append(str(path))
        if (index + 1) % 64 == 0:
            print(
                f"  extracted spectral DOF "
                f"{index + 1}/{len(paths)} images",
                flush=True,
            )
    if not accepted:
        raise ValueError("No eligible images produced spectral DOF features")
    return SpectralDOFBatch(
        paths=accepted,
        feature_names=spectral_dof_feature_names(),
        features=np.stack(rows),
    )
