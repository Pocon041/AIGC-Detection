from __future__ import annotations

import math

import numpy as np
from scipy.fft import dctn


PATCH_SIZE = 16
CONTEXT_DCT_SIZE = 4
RADIAL_EDGES = (0.45, 0.55, 0.65, 0.75, 0.85, 1.01)
ANGULAR_SECTORS = 4


def context_names() -> tuple[str, ...]:
    names = ["patch_mean", "patch_log_standard_deviation"]
    names.extend(
        f"low_dct_{row}_{column}"
        for row in range(CONTEXT_DCT_SIZE)
        for column in range(CONTEXT_DCT_SIZE)
        if (row, column) != (0, 0)
    )
    names.extend(("log_mid_to_low_energy", "gradient_anisotropy"))
    return tuple(names)


def target_names() -> tuple[str, ...]:
    names = []
    for radial in range(3):
        for angular in range(ANGULAR_SECTORS):
            names.append(f"log_energy_radial{radial}_angular{angular}_minus_mid")
    names.extend(("log_energy_radial3_minus_mid", "log_energy_radial4_minus_mid"))
    for radial in range(5):
        names.extend((f"radial{radial}_entropy", f"radial{radial}_top25_concentration"))
    return tuple(names)


def _patches(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    height = image.shape[0] // PATCH_SIZE * PATCH_SIZE
    width = image.shape[1] // PATCH_SIZE * PATCH_SIZE
    top = (image.shape[0] - height) // 2
    left = (image.shape[1] - width) // 2
    cropped = image[top : top + height, left : left + width]
    grid = (height // PATCH_SIZE, width // PATCH_SIZE)
    patches = (
        cropped.reshape(grid[0], PATCH_SIZE, grid[1], PATCH_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(-1, PATCH_SIZE, PATCH_SIZE)
    )
    return patches, grid


def highdim_conditional_tokens(
    luma: np.ndarray, epsilon: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 64:
        raise ValueError("luma must be a two-dimensional image >=64 pixels")
    patches, grid = _patches(image)
    patches = patches / 255.0
    means = np.mean(patches, axis=(1, 2))
    centered = patches - means[:, None, None]
    standard_deviation = np.std(centered, axis=(1, 2))
    window = np.outer(np.hanning(PATCH_SIZE), np.hanning(PATCH_SIZE))
    coefficients = dctn(
        centered * window[None, :, :], axes=(-2, -1), norm="ortho"
    )
    power = coefficients**2

    low_block = coefficients[:, :CONTEXT_DCT_SIZE, :CONTEXT_DCT_SIZE].copy()
    low_block[:, 0, 0] = 0.0
    low_norm = np.sqrt(np.sum(low_block**2, axis=(1, 2)))
    normalized_low = low_block / np.maximum(low_norm[:, None, None], epsilon)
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
        (yy / (PATCH_SIZE - 1)) ** 2 + (xx / (PATCH_SIZE - 1)) ** 2
    ) / math.sqrt(2)
    angle = np.arctan2(yy, xx + 1e-12)
    low_mask = (frequency > 0) & (frequency < 0.20)
    mid_mask = (frequency >= 0.20) & (frequency < 0.45)
    low_energy = np.mean(power[:, low_mask], axis=1)
    mid_energy = np.mean(power[:, mid_mask], axis=1)
    vertical_gradient = np.mean(np.diff(patches, axis=1) ** 2, axis=(1, 2))
    horizontal_gradient = np.mean(np.diff(patches, axis=2) ** 2, axis=(1, 2))
    gradient_anisotropy = (horizontal_gradient - vertical_gradient) / np.maximum(
        horizontal_gradient + vertical_gradient, epsilon
    )
    context = np.column_stack(
        (
            means,
            np.log(standard_deviation + epsilon),
            low_coordinates,
            np.log(mid_energy + epsilon) - np.log(low_energy + epsilon),
            gradient_anisotropy,
        )
    )

    targets = []
    angular_edges = np.linspace(0.0, math.pi / 2 + 1e-6, ANGULAR_SECTORS + 1)
    radial_masks = []
    for radial in range(5):
        radial_mask = (frequency >= RADIAL_EDGES[radial]) & (
            frequency < RADIAL_EDGES[radial + 1]
        )
        radial_masks.append(radial_mask)
        if radial < 3:
            for angular in range(ANGULAR_SECTORS):
                mask = (
                    radial_mask
                    & (angle >= angular_edges[angular])
                    & (angle < angular_edges[angular + 1])
                )
                if int(np.sum(mask)) < 4:
                    raise RuntimeError("A high-frequency radial-angular bin is too small")
                energy = np.mean(power[:, mask], axis=1)
                targets.append(np.log(energy + epsilon) - np.log(mid_energy + epsilon))
        else:
            energy = np.mean(power[:, radial_mask], axis=1)
            targets.append(np.log(energy + epsilon) - np.log(mid_energy + epsilon))
    for radial_mask in radial_masks:
        band_power = power[:, radial_mask]
        probability = band_power / np.maximum(
            np.sum(band_power, axis=1, keepdims=True), epsilon
        )
        entropy = -np.sum(
            probability * np.log(np.maximum(probability, epsilon)), axis=1
        ) / math.log(band_power.shape[1])
        top_count = max(1, int(math.ceil(0.25 * band_power.shape[1])))
        concentration = np.sum(
            np.sort(band_power, axis=1)[:, -top_count:], axis=1
        ) / np.maximum(np.sum(band_power, axis=1), epsilon)
        targets.extend((entropy, concentration))
    target = np.column_stack(targets)
    if context.shape[1] != len(context_names()) or target.shape[1] != len(target_names()):
        raise RuntimeError(
            f"High-dimensional token mismatch: {context.shape}, {target.shape}"
        )
    if not np.all(np.isfinite(context)) or not np.all(np.isfinite(target)):
        raise FloatingPointError("Non-finite high-dimensional conditional token")
    return context, target, grid
