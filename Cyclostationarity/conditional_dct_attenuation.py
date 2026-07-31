"""Conditional DCT attenuation surrogate for the frozen CISE-P3 operator.

The surrogate modifies only the windowed-DCT coefficients at normalized
frequency ``f >= 0.45``.  The 19-dimensional low-frequency context is copied
verbatim from :func:`conditional_spectral_tokens`; only its five-dimensional
target is recomputed.  This is important: CDAS probes the response of the
frozen conditional predictor to a controlled high-frequency information loss,
not to a changed conditioning signal.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy.fft import dctn

from cyclo_pilot.conditional_spectral import (
    PATCH_SIZE,
    conditional_spectral_tokens,
    conditional_target_names,
)


FREQUENCY_CUTOFF = 0.45
FREQUENCY_SPAN = 0.55


def normalized_dct_frequency(size: int = PATCH_SIZE) -> np.ndarray:
    """Return the radial frequency convention used by CISE-P3.

    Both DCT axes are normalized by ``size - 1`` and the radius by
    ``sqrt(2)``, so the corner frequency is exactly one.
    """

    if size < 2:
        raise ValueError("size must be at least two")
    yy, xx = np.indices((size, size), dtype=np.float64)
    return np.sqrt(
        (yy / (size - 1)) ** 2 + (xx / (size - 1)) ** 2
    ) / math.sqrt(2.0)


def attenuation_mask(
    attenuation_lambda: float,
    size: int = PATCH_SIZE,
) -> np.ndarray:
    """Return the frozen CDAS amplitude response.

    ``A_lambda(f) = 1`` below the cutoff and
    ``exp(-lambda * ((f - 0.45) / 0.55)^2)`` at and above it.
    The value at the cutoff is therefore continuous and exactly one.
    """

    value = float(attenuation_lambda)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("attenuation_lambda must be finite and non-negative")
    frequency = normalized_dct_frequency(size)
    response = np.ones_like(frequency)
    high = frequency >= FREQUENCY_CUTOFF
    response[high] = np.exp(
        -value
        * ((frequency[high] - FREQUENCY_CUTOFF) / FREQUENCY_SPAN) ** 2
    )
    return response


def matched_flat_attenuated_coefficients(
    coefficients: np.ndarray,
    attenuation_lambda: float,
    denominator_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the per-patch energy-matched flat high-band control.

    For every non-degenerate patch, its flat high-band gain is chosen so its
    post-control high-band energy exactly equals the energy after shaped
    attenuation.  Degenerate patches (original high-band energy no greater
    than ``denominator_floor``) receive gain one and are returned in the third
    output for audit.
    """

    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(
            f"coefficients must have shape (patches,{PATCH_SIZE},{PATCH_SIZE})"
        )
    if denominator_floor <= 0.0 or not np.isfinite(denominator_floor):
        raise ValueError("denominator_floor must be finite and positive")
    shaped_response = attenuation_mask(attenuation_lambda)
    high = normalized_dct_frequency(PATCH_SIZE) >= FREQUENCY_CUTOFF
    original_energy = np.sum(values[:, high] ** 2, axis=1)
    shaped_energy = np.sum(
        (values[:, high] * shaped_response[high][None, :]) ** 2, axis=1
    )
    degenerate = original_energy <= denominator_floor
    gain = np.ones(len(values), dtype=np.float64)
    valid = ~degenerate
    gain[valid] = np.sqrt(shaped_energy[valid] / original_energy[valid])
    flat = values.copy()
    flat[:, high] *= gain[:, None]
    return flat, gain, degenerate


def _centered_windowed_dct(luma: np.ndarray) -> np.ndarray:
    image = np.asarray(luma, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 64:
        raise ValueError("luma must be a two-dimensional image >=64 pixels")
    height = image.shape[0] // PATCH_SIZE * PATCH_SIZE
    width = image.shape[1] // PATCH_SIZE * PATCH_SIZE
    top = (image.shape[0] - height) // 2
    left = (image.shape[1] - width) // 2
    cropped = image[top : top + height, left : left + width]
    patches = (
        cropped.reshape(
            height // PATCH_SIZE,
            PATCH_SIZE,
            width // PATCH_SIZE,
            PATCH_SIZE,
        )
        .transpose(0, 2, 1, 3)
        .reshape(-1, PATCH_SIZE, PATCH_SIZE)
        / 255.0
    )
    patches = patches - np.mean(patches, axis=(1, 2))[:, None, None]
    window = np.outer(np.hanning(PATCH_SIZE), np.hanning(PATCH_SIZE))
    return dctn(
        patches * window[None, :, :], axes=(-2, -1), norm="ortho"
    )


def conditional_targets_from_coefficients(
    coefficients: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute the frozen five CISE-P3 targets from patch DCTs."""

    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError(
            f"coefficients must have shape (patches,{PATCH_SIZE},{PATCH_SIZE})"
        )
    if epsilon <= 0.0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    power = values**2
    frequency = normalized_dct_frequency(PATCH_SIZE)
    non_dc = frequency > 0.0
    mid = (frequency >= 0.20) & (frequency < FREQUENCY_CUTOFF)
    tail = (frequency >= FREQUENCY_CUTOFF) & (frequency < 0.70)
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
    concentration = np.sum(
        np.sort(high_power, axis=1)[:, -top_count:], axis=1
    ) / np.maximum(np.sum(high_power, axis=1), epsilon)
    target = np.column_stack(
        (
            np.log(tail_energy + epsilon) - np.log(mid_energy + epsilon),
            np.log(ultra_energy + epsilon) - np.log(mid_energy + epsilon),
            np.log(high_fraction) - np.log1p(-high_fraction),
            entropy,
            concentration,
        )
    )
    if target.shape[1] != len(conditional_target_names()):
        raise RuntimeError("Conditional target feature count mismatch")
    if not np.all(np.isfinite(target)):
        raise FloatingPointError("Non-finite attenuated conditional target")
    return target


def conditional_spectral_attenuation_variants(
    luma: np.ndarray,
    attenuation_lambdas: Iterable[float],
    epsilon: float = 1e-8,
) -> dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    """Compute several attenuated targets with one image/DCT pass.

    The returned context is exactly the original frozen context for every
    variant.  Duplicate lambdas are rejected because caches and audit rows use
    lambda as a key.
    """

    lambdas = tuple(float(value) for value in attenuation_lambdas)
    if not lambdas:
        raise ValueError("at least one attenuation lambda is required")
    if len(set(lambdas)) != len(lambdas):
        raise ValueError("attenuation lambdas must be unique")
    context, _, grid_shape = conditional_spectral_tokens(luma, epsilon=epsilon)
    coefficients = _centered_windowed_dct(luma)
    output: dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int]]] = {}
    for value in lambdas:
        attenuated = coefficients * attenuation_mask(value)[None, :, :]
        target = conditional_targets_from_coefficients(
            attenuated, epsilon=epsilon
        )
        # A copy makes the "unchanged context" contract explicit and prevents
        # one downstream consumer from mutating another lambda's view.
        output[value] = (context.copy(), target, grid_shape)
    return output


def conditional_spectral_attenuation_controls(
    luma: np.ndarray,
    attenuation_lambdas: Iterable[float],
    epsilon: float = 1e-8,
) -> tuple[
    dict[
        str,
        dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    ],
    dict[float, dict[str, float | int]],
]:
    """Compute shaped CDAS variants and matched-flat negative controls.

    One original context and one windowed patch-DCT are shared by all outputs.
    The returned mapping has the keys ``"original"``, ``"shaped"``, and
    ``"flat"``; the original token is stored once at key ``0.0``.
    """

    lambdas = tuple(float(value) for value in attenuation_lambdas)
    if not lambdas:
        raise ValueError("at least one attenuation lambda is required")
    if len(set(lambdas)) != len(lambdas):
        raise ValueError("attenuation lambdas must be unique")
    context, original_target, grid_shape = conditional_spectral_tokens(
        luma, epsilon=epsilon
    )
    coefficients = _centered_windowed_dct(luma)
    output: dict[
        str,
        dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    ] = {"original": {}, "shaped": {}, "flat": {}}
    # The original token is retained under a single 0.0 key so a fresh-real
    # conditional-MSE audit can be performed without another image read.
    output["original"][0.0] = (
        context.copy(),
        original_target,
        grid_shape,
    )
    audit: dict[float, dict[str, float | int]] = {}
    high = normalized_dct_frequency(PATCH_SIZE) >= FREQUENCY_CUTOFF
    for value in lambdas:
        shaped = coefficients * attenuation_mask(value)[None, :, :]
        flat, _, degenerate = matched_flat_attenuated_coefficients(
            coefficients, value
        )
        shaped_energy = np.sum(shaped[:, high] ** 2, axis=1)
        flat_energy = np.sum(flat[:, high] ** 2, axis=1)
        valid = ~degenerate
        relative_error = np.zeros(len(coefficients), dtype=np.float64)
        relative_error[valid] = np.abs(
            flat_energy[valid] - shaped_energy[valid]
        ) / np.maximum(shaped_energy[valid], np.finfo(np.float64).tiny)
        audit[value] = {
            "patch_count": int(len(coefficients)),
            "degenerate_patch_count": int(np.sum(degenerate)),
            "degenerate_patch_fraction": float(np.mean(degenerate)),
            "maximum_non_degenerate_relative_energy_error": float(
                np.max(relative_error[valid]) if np.any(valid) else 0.0
            ),
        }
        for kind, transformed in (("shaped", shaped), ("flat", flat)):
            target = conditional_targets_from_coefficients(transformed, epsilon=epsilon)
            output[kind][value] = (context.copy(), target, grid_shape)
    return output, audit


def conditional_spectral_attenuation_tokens(
    luma: np.ndarray,
    attenuation_lambda: float,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Single-lambda convenience wrapper."""

    value = float(attenuation_lambda)
    return conditional_spectral_attenuation_variants(
        luma, (value,), epsilon=epsilon
    )[value]
