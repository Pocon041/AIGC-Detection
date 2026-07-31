"""Pure numerical primitives for the LCID8 real-only concentration operator.

LCID8 deliberately uses only conditional *location* residuals.  Predicted
Student-t scales are neither read nor used.  The operator is consequently
invariant to every non-zero scalar multiplication and sign change of a patch,
and it measures only how residual energy is distributed inside the patch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .lpics import HAAR_2X2, PHASES_2X2, polyphase_lift_2x2


ORIGINS = 4
SPATIAL_SIZE = 128
TARGETS = 3
RESIDUAL_SHAPE = (ORIGINS, SPATIAL_SIZE, SPATIAL_SIZE, TARGETS)
PATCH_SIZE = 8
PATCH_PIXELS = PATCH_SIZE * PATCH_SIZE
LOG_PATCH_PIXELS = math.log(PATCH_PIXELS)
MAD_TO_SIGMA = 1.482602218505602
CONCENTRATION_TOLERANCE = 1.0e-12


@dataclass(frozen=True)
class LCID8Result:
    score: float
    invalid_windows: int
    total_windows: int

    @property
    def invalid_fraction(self) -> float:
        return self.invalid_windows / max(self.total_windows, 1)


def circular_forward_windows(field: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    """Return every circular forward ``size x size`` window of a 2-D field."""

    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("field must be a finite two-dimensional array")
    if isinstance(size, bool) or int(size) != size or not 1 <= int(size) <= min(values.shape):
        raise ValueError("invalid circular patch size")
    patch = int(size)
    padded = np.pad(values, ((0, patch - 1), (0, patch - 1)), mode="wrap")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (patch, patch))
    return np.asarray(windows[: values.shape[0], : values.shape[1]], dtype=np.float64)


def patch_concentration(patch: np.ndarray) -> tuple[float, bool]:
    """Compute one LCID concentration, returning ``(c, invalid)``.

    Invalid means *only* that the exact maximum absolute residual is zero.
    No epsilon, learned scale, or approximate-zero rule is permitted.
    """

    values = np.asarray(patch, dtype=np.float64)
    if values.shape != (PATCH_SIZE, PATCH_SIZE) or not np.all(np.isfinite(values)):
        raise ValueError(f"patch must be finite with shape {(PATCH_SIZE, PATCH_SIZE)}")
    absolute = np.abs(values)
    maximum = float(np.max(absolute))
    if maximum == 0.0:
        return 0.0, True
    relative = absolute / maximum
    energy = np.square(relative)
    denominator = float(np.sum(energy, dtype=np.float64))
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise FloatingPointError("non-positive LCID8 normalized patch energy")
    probabilities = energy / denominator
    positive = probabilities > 0.0
    sum_p_log_p = float(
        np.sum(
            probabilities[positive] * np.log(probabilities[positive]),
            dtype=np.float64,
        )
    )
    concentration = (LOG_PATCH_PIXELS + sum_p_log_p) / LOG_PATCH_PIXELS
    if not math.isfinite(concentration):
        raise FloatingPointError("non-finite LCID8 concentration")
    if not -CONCENTRATION_TOLERANCE <= concentration <= 1.0 + CONCENTRATION_TOLERANCE:
        raise FloatingPointError("LCID8 concentration left its analytic interval")
    # Only sub-tolerance floating-point drift may be projected to [0,1].
    return float(np.clip(concentration, 0.0, 1.0)), False


def concentration_map(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LCID8 concentrations from circular local sums, without window tensors.

    For ``a_j=e_j**2`` and ``E=sum(a_j)`` inside one window,

    ``sum(p_j log p_j) = sum(a_j log a_j) / E - log(E)``.

    Thus the score needs only local sums of ``a`` and ``a log a``.  A single
    field-wide maximum is divided out before squaring; this common factor
    cancels from every within-window probability, while preventing overflow.
    This is mathematically equivalent to :func:`patch_concentration` and keeps
    the same circular-forward window indexing.
    """

    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("field must be a finite two-dimensional array")
    maximum = float(np.max(np.abs(values)))
    if maximum == 0.0:
        return (
            np.zeros(values.shape, dtype=np.float64),
            np.ones(values.shape, dtype=bool),
        )

    relative = np.abs(values) / maximum
    energy = np.square(relative)
    energy_log_energy = np.zeros_like(energy, dtype=np.float64)
    positive = energy > 0.0
    energy_log_energy[positive] = energy[positive] * np.log(energy[positive])

    local_energy = np.zeros_like(energy, dtype=np.float64)
    local_energy_log_energy = np.zeros_like(energy, dtype=np.float64)
    for dy in range(PATCH_SIZE):
        for dx in range(PATCH_SIZE):
            shift = (-dy, -dx)
            local_energy += np.roll(energy, shift=shift, axis=(0, 1))
            local_energy_log_energy += np.roll(
                energy_log_energy, shift=shift, axis=(0, 1)
            )

    invalid = local_energy == 0.0
    if np.any((~invalid) & (local_energy <= 0.0)):
        raise FloatingPointError("non-positive LCID8 window energy")
    safe_energy = np.where(invalid, 1.0, local_energy)
    sum_p_log_p = local_energy_log_energy / safe_energy - np.log(safe_energy)
    concentration = (LOG_PATCH_PIXELS + sum_p_log_p) / LOG_PATCH_PIXELS
    raw_valid = concentration[~invalid]
    if np.any(raw_valid < -CONCENTRATION_TOLERANCE) or np.any(
        raw_valid > 1.0 + CONCENTRATION_TOLERANCE
    ):
        raise FloatingPointError("LCID8 concentration map left its analytic interval")
    concentration = np.where(invalid, 0.0, np.clip(concentration, 0.0, 1.0))
    if not np.all(np.isfinite(concentration)):
        raise FloatingPointError("non-finite LCID8 concentration map")
    return concentration, invalid


def lcid8_score(residual_field: np.ndarray) -> LCID8Result:
    """Equally average all origin/target circular-window concentrations."""

    residual = np.asarray(residual_field, dtype=np.float64)
    if residual.shape != RESIDUAL_SHAPE or not np.all(np.isfinite(residual)):
        raise ValueError(f"residual_field must be finite with shape {RESIDUAL_SHAPE}")
    score_sum = 0.0
    invalid_count = 0
    window_count = 0
    for origin in range(ORIGINS):
        for target in range(TARGETS):
            concentrations, invalid = concentration_map(residual[origin, :, :, target])
            score_sum += float(np.sum(concentrations, dtype=np.float64))
            invalid_count += int(np.count_nonzero(invalid))
            window_count += int(concentrations.size)
    score = score_sum / window_count
    if not math.isfinite(score):
        raise FloatingPointError("non-finite LCID8 image score")
    return LCID8Result(
        score=float(score),
        invalid_windows=invalid_count,
        total_windows=window_count,
    )


def powered_probability_concentration(
    probabilities: np.ndarray, gamma: float
) -> float:
    """Concentration after the audit transform ``p -> p**gamma / sum``."""

    values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if (
        values.size != PATCH_PIXELS
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or float(np.sum(values)) <= 0.0
        or not math.isfinite(gamma)
        or gamma <= 0.0
    ):
        raise ValueError("invalid probability vector or gamma")
    normalized = values / np.sum(values, dtype=np.float64)
    powered = np.power(normalized, gamma)
    powered /= np.sum(powered, dtype=np.float64)
    positive = powered > 0.0
    entropy = -float(
        np.sum(powered[positive] * np.log(powered[positive]), dtype=np.float64)
    )
    return float(np.clip(1.0 - entropy / LOG_PATCH_PIXELS, 0.0, 1.0))


def haar_detail_scale_reconstruct(luma: np.ndarray, detail_scale: float = 0.5) -> np.ndarray:
    """Scale all three orthonormal 2x2 Haar details and reconstruct pixels.

    The fixed partition origin is ``(0,0)``.  The range coefficient is left
    unchanged, all three detail coefficients are multiplied by
    ``detail_scale``, and the inverse orthonormal transform is scattered back
    to its four pixel phases.  With ``detail_scale in [0,1]`` this is a convex
    blend with each 2x2 block mean and remains in the original value range.
    """

    values = np.asarray(luma, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[0] % 2
        or values.shape[1] % 2
        or not np.all(np.isfinite(values))
        or not math.isfinite(detail_scale)
        or not 0.0 <= detail_scale <= 1.0
    ):
        raise ValueError("invalid luma field or Haar detail scale")
    lifted = polyphase_lift_2x2(values, origin=(0, 0), boundary="error")
    coefficients = lifted @ HAAR_2X2.T
    coefficients[..., 1:] *= float(detail_scale)
    reconstructed_phases = coefficients @ HAAR_2X2
    reconstructed = np.empty_like(values, dtype=np.float64)
    for phase, (dy, dx) in enumerate(PHASES_2X2):
        reconstructed[dy::2, dx::2] = reconstructed_phases[..., phase]
    if not np.all(np.isfinite(reconstructed)):
        raise FloatingPointError("non-finite Haar pixel reconstruction")
    return reconstructed


def robust_location_scale(values: np.ndarray, scale_floor: float) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 2 or not np.all(np.isfinite(array)):
        raise ValueError("normalizer values must be a finite vector")
    if not math.isfinite(scale_floor) or scale_floor <= 0.0:
        raise ValueError("scale_floor must be positive")
    center = float(np.median(array))
    raw_scale = float(MAD_TO_SIGMA * np.median(np.abs(array - center)))
    return {"center": center, "scale": max(raw_scale, scale_floor), "raw_scale": raw_scale}


def standardized_score(value: float, normalizer: dict[str, float]) -> float:
    result = (float(value) - float(normalizer["center"])) / float(normalizer["scale"])
    if not math.isfinite(result):
        raise FloatingPointError("non-finite standardized LCID8 score")
    return result


def conformal_upper_threshold(calibration: np.ndarray, alpha: float = 0.05) -> dict[str, float | int]:
    """Finite-sample upper-tail threshold with a strict ``score > q`` decision."""

    values = np.asarray(calibration, dtype=np.float64)
    if values.ndim != 1 or len(values) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("calibration must be a non-empty finite vector")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    rank = int(math.ceil((len(values) + 1) * (1.0 - alpha)))
    if rank > len(values):
        raise ValueError("calibration set is too small for the requested alpha")
    threshold = float(np.sort(values, kind="mergesort")[rank - 1])
    return {
        "threshold": threshold,
        "rank_1_based": rank,
        "calibration_size": len(values),
        "alpha": float(alpha),
        "decision": "score > threshold",
    }


def one_sided_binomial_upper95(positives: int, total: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper confidence bound."""

    if isinstance(positives, bool) or isinstance(total, bool):
        raise ValueError("counts must be integers")
    successes, count = int(positives), int(total)
    if successes != positives or count != total or count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid binomial counts")
    if successes == count:
        return 1.0
    return float(stats.beta.ppf(0.95, successes + 1, count - successes))


__all__ = [
    "LCID8Result",
    "LOG_PATCH_PIXELS",
    "MAD_TO_SIGMA",
    "PATCH_PIXELS",
    "PATCH_SIZE",
    "RESIDUAL_SHAPE",
    "circular_forward_windows",
    "concentration_map",
    "conformal_upper_threshold",
    "haar_detail_scale_reconstruct",
    "lcid8_score",
    "one_sided_binomial_upper95",
    "patch_concentration",
    "powered_probability_concentration",
    "robust_location_scale",
    "standardized_score",
]
