"""Analytic matched-direct-term multirate controls for LPICS.

The construction deliberately avoids an arbitrary blur control.  A common
analysis filter is followed either by one of the four critically sampled
polyphase masks or by their exact average.  Consequently every phase-specific
reconstruction has the same direct term as the averaged reconstruction, and
their difference contains only the phase-dependent alias terms of this linear
operator.

For the fixed factor-two construction, with ``z = H x``,

``R_p = G (4 M_p z)``, ``B = G z``, and ``A_p = R_p - B``.

The four masks partition the lattice, hence ``mean_p R_p == B`` and
``sum_p A_p == 0`` up to floating-point roundoff.  All filtering uses the same
half-sample-symmetric (SciPy ``reflect``) boundary convention.  Individual
phase reconstructions have the intended shift-invariant interior response but
can differ near the finite-image boundary, so callers must apply the
protocol's common central crop before computing statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d

from cyclo_pilot.lpics import PHASES_2X2


BINOMIAL5 = np.asarray((1.0, 4.0, 6.0, 4.0, 1.0), dtype=np.float64) / 16.0


@dataclass(frozen=True)
class MatchedPolyphaseFamily:
    """Direct-term and phase-dependent outputs of the fixed filter bank."""

    direct: np.ndarray
    reconstructions: np.ndarray
    aliases: np.ndarray


def _validate_kernel(kernel: np.ndarray) -> np.ndarray:
    values = np.asarray(kernel, dtype=np.float64).reshape(-1)
    if values.size < 1 or values.size % 2 != 1:
        raise ValueError("kernel must have positive odd length")
    if not np.all(np.isfinite(values)):
        raise ValueError("kernel must be finite")
    if not np.allclose(values, values[::-1], atol=0.0, rtol=0.0):
        raise ValueError("kernel must be exactly symmetric")
    if not np.isclose(np.sum(values), 1.0, atol=1e-14, rtol=0.0):
        raise ValueError("kernel must have unit DC gain")
    return values


def separable_filter_reflect(
    image: np.ndarray,
    kernel: np.ndarray = BINOMIAL5,
) -> np.ndarray:
    """Apply a separable 2-D FIR with SciPy's fixed ``reflect`` boundary."""

    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("image must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("image must be finite")
    taps = _validate_kernel(kernel)
    filtered = convolve1d(values, taps, axis=0, mode="reflect")
    return convolve1d(filtered, taps, axis=1, mode="reflect")


def polyphase_mask(
    shape: tuple[int, int],
    phase: tuple[int, int],
) -> np.ndarray:
    """Return one binary factor-two sampling mask on the full image lattice."""

    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("shape must contain two positive dimensions")
    if phase not in PHASES_2X2:
        raise ValueError("phase must be one of the four 2x2 phases")
    mask = np.zeros(shape, dtype=np.float64)
    mask[phase[0] :: 2, phase[1] :: 2] = 1.0
    return mask


def matched_polyphase_family(
    image: np.ndarray,
    kernel: np.ndarray = BINOMIAL5,
) -> MatchedPolyphaseFamily:
    """Construct the four matched-direct-term factor-two reconstructions.

    The phase axis of ``reconstructions`` and ``aliases`` is first and follows
    :data:`cyclo_pilot.lpics.PHASES_2X2`.
    """

    taps = _validate_kernel(kernel)
    values = np.asarray(image, dtype=np.float64)
    analysed = separable_filter_reflect(values, taps)
    direct = separable_filter_reflect(analysed, taps)
    reconstructions = np.stack(
        tuple(
            separable_filter_reflect(
                4.0 * polyphase_mask(analysed.shape, phase) * analysed,
                taps,
            )
            for phase in PHASES_2X2
        ),
        axis=0,
    )
    aliases = reconstructions - direct[None, ...]
    return MatchedPolyphaseFamily(
        direct=direct,
        reconstructions=reconstructions,
        aliases=aliases,
    )


def central_crop(image: np.ndarray, border: int) -> np.ndarray:
    """Apply an explicit common spatial crop to the final two axes."""

    values = np.asarray(image)
    if values.ndim < 2:
        raise ValueError("image must have at least two axes")
    if border < 0:
        raise ValueError("border must be non-negative")
    height, width = values.shape[-2:]
    if border == 0:
        return values.copy()
    if 2 * border >= min(height, width):
        raise ValueError("border removes the complete spatial support")
    return values[..., border:-border, border:-border].copy()


def binomial5_direct_transfer(
    omega_y: np.ndarray | float,
    omega_x: np.ndarray | float,
) -> np.ndarray:
    r"""Return the analytic 2-D direct transfer of the fixed H/G cascade.

    Since the centered binomial-5 response is ``cos(omega/2)^4``, the
    analysis/synthesis direct response is
    ``cos(omega_y/2)^8 * cos(omega_x/2)^8``.
    """

    wy = np.asarray(omega_y, dtype=np.float64)
    wx = np.asarray(omega_x, dtype=np.float64)
    return np.cos(wy / 2.0) ** 8 * np.cos(wx / 2.0) ** 8


__all__ = [
    "BINOMIAL5",
    "MatchedPolyphaseFamily",
    "binomial5_direct_transfer",
    "central_crop",
    "matched_polyphase_family",
    "polyphase_mask",
    "separable_filter_reflect",
]
