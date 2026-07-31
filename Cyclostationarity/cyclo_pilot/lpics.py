"""Mathematical primitives for local polyphase innovation spectra (LPICS).

The routines in this module are deliberately data agnostic.  They only
implement the linear algebra needed by an LPICS operator; they do not load
images, fit a detector, or inspect any fake/test distribution.

Conventions
-----------
Images are two-dimensional arrays.  A lifted polyphase field has shape
``[coarse_height, coarse_width, 4]`` with phase order
``((0, 0), (0, 1), (1, 0), (1, 1))``.  Two notions of origin are kept
separate:

* :func:`polyphase_lift_2x2` changes the *spatial partition origin* by
  rolling the image before forming coarse cells;
* :func:`transform_phase_origin` is only a gauge relabeling of the same four
  physical samples inside an already lifted cell.

This distinction is essential: invariance to gauge relabeling alone does not
establish invariance to a one-pixel change of the actual cell partition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


PHASES_2X2: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
)

# Orthonormal separable 2-D Haar transform.  The first row is the range
# (block-average) coordinate; the remaining rows span its null complement.
HAAR_2X2 = 0.5 * np.asarray(
    (
        (1.0, 1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0, -1.0),
        (1.0, 1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0, 1.0),
    ),
    dtype=np.float64,
)


@dataclass(frozen=True)
class SpectrumSummary:
    """Trace-normalized covariance-spectrum statistics.

    ``normalized_eigenvalues`` are returned in ascending order.  A covariance
    whose trace is not greater than ``epsilon`` has no defined normalized
    shape: ``valid`` is false and its shape-valued outputs are ``NaN``.  This
    makes the degeneracy explicit instead of silently turning a zero matrix
    into an isotropic one.
    """

    normalized_eigenvalues: np.ndarray
    effective_rank: np.ndarray
    logdet: np.ndarray
    trace: np.ndarray
    valid: np.ndarray


def _validate_origin(origin: tuple[int, int]) -> tuple[int, int]:
    if len(origin) != 2:
        raise ValueError("origin must contain exactly two coordinates")
    oy, ox = origin
    if oy not in (0, 1) or ox not in (0, 1):
        raise ValueError("each phase-origin coordinate must be 0 or 1")
    return int(oy), int(ox)


def phase_origin_permutation(
    from_origin: tuple[int, int] = (0, 0),
    to_origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Return the channel permutation for a 2x2 phase-origin change.

    The returned integer array ``permutation`` follows NumPy indexing
    semantics: ``new = old[..., permutation]``.  Thus output channel ``j``
    contains the same physical phase sample described relative to
    ``to_origin`` as the selected input channel described relative to
    ``from_origin``.
    """

    from_y, from_x = _validate_origin(from_origin)
    to_y, to_x = _validate_origin(to_origin)
    phase_to_index = {phase: index for index, phase in enumerate(PHASES_2X2)}
    permutation = []
    for relative_y, relative_x in PHASES_2X2:
        physical_y = (to_y + relative_y) % 2
        physical_x = (to_x + relative_x) % 2
        old_relative = (
            (physical_y - from_y) % 2,
            (physical_x - from_x) % 2,
        )
        permutation.append(phase_to_index[old_relative])
    return np.asarray(permutation, dtype=np.int64)


def transform_phase_origin(
    lifted: np.ndarray,
    from_origin: tuple[int, int] = (0, 0),
    to_origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Relabel the final phase axis of a lifted field."""

    field = np.asarray(lifted)
    if field.ndim < 1 or field.shape[-1] != 4:
        raise ValueError("lifted must have a final phase axis of length 4")
    permutation = phase_origin_permutation(from_origin, to_origin)
    return np.take(field, permutation, axis=-1)


def polyphase_lift_2x2(
    image: np.ndarray,
    *,
    origin: tuple[int, int] = (0, 0),
    boundary: Literal["wrap", "trim", "error"] = "wrap",
) -> np.ndarray:
    """Lift a grayscale image into all four 2x2 polyphase components.

    Boundary behavior is explicit:

    - ``"wrap"`` (default) periodically appends one row and/or column when an
      input dimension is odd;
    - ``"trim"`` drops the final row and/or column to obtain even support;
    - ``"error"`` rejects odd support.

    The returned array is ``float64`` and has the phase axis last.
    """

    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if min(values.shape) < 1:
        raise ValueError("image must have non-empty spatial support")
    origin_y, origin_x = _validate_origin(origin)

    odd_height = values.shape[0] % 2
    odd_width = values.shape[1] % 2
    if boundary == "wrap":
        if odd_height or odd_width:
            values = np.pad(
                values,
                ((0, odd_height), (0, odd_width)),
                mode="wrap",
            )
    elif boundary == "trim":
        even_height = values.shape[0] - odd_height
        even_width = values.shape[1] - odd_width
        if even_height < 2 or even_width < 2:
            raise ValueError("trim boundary leaves no complete 2x2 cell")
        values = values[:even_height, :even_width]
    elif boundary == "error":
        if odd_height or odd_width:
            raise ValueError("image dimensions must be even with boundary='error'")
    else:
        raise ValueError("boundary must be 'wrap', 'trim', or 'error'")

    # A partition with origin (oy, ox) starts its first complete cell at that
    # spatial phase.  Periodic rolling makes all four origins have identical
    # support and ensures that a one-pixel circular image shift merely
    # permutes the set of partition-origin representations.
    if origin_y or origin_x:
        values = np.roll(values, shift=(-origin_y, -origin_x), axis=(0, 1))
    canonical = np.stack(
        tuple(values[dy::2, dx::2] for dy, dx in PHASES_2X2),
        axis=-1,
    )
    return canonical


def haar_range_null(lifted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the orthonormal 2-D Haar transform to a lifted phase field.

    Returns ``(range_coefficient, null_coefficients)`` with shapes ``[...,]``
    and ``[..., 3]`` respectively.  Energy is preserved because
    :data:`HAAR_2X2` is orthonormal.
    """

    field = np.asarray(lifted, dtype=np.float64)
    if field.ndim < 1 or field.shape[-1] != 4:
        raise ValueError("lifted must have a final phase axis of length 4")
    transformed = field @ HAAR_2X2.T
    return transformed[..., 0], transformed[..., 1:]


def trace_preserving_shrinkage(
    covariance: np.ndarray,
    rho: float,
) -> np.ndarray:
    r"""Shrink covariance matrices toward an isotropic target.

    For a symmetric ``d x d`` covariance ``C`` this computes

    .. math::

        (1-\rho) C + \rho \frac{\operatorname{tr}(C)}{d} I.

    The trace is preserved up to floating-point error.  If ``rho > 0`` and
    the input has positive trace, the output is positive definite even when
    the empirical covariance is rank deficient.  A zero-trace covariance
    necessarily remains zero; positive definiteness and exact trace
    preservation cannot both hold in that degenerate case.
    """

    matrices = np.asarray(covariance, dtype=np.float64)
    if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("covariance must end in equal square matrix axes")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [0, 1]")
    symmetric = 0.5 * (matrices + np.swapaxes(matrices, -1, -2))
    dimension = symmetric.shape[-1]
    trace = np.trace(symmetric, axis1=-2, axis2=-1)
    identity = np.eye(dimension, dtype=np.float64)
    target = (trace / dimension)[..., None, None] * identity
    shrunk = (1.0 - rho) * symmetric + rho * target
    return 0.5 * (shrunk + np.swapaxes(shrunk, -1, -2))


def local_covariance_3x3(
    coefficients: np.ndarray,
    *,
    boundary: Literal["wrap", "reflect", "valid"] = "wrap",
    shrinkage: float = 0.1,
) -> np.ndarray:
    """Estimate a centered covariance from each local 3x3 neighborhood.

    ``coefficients`` must have shape ``[height, width, channels]``.  The nine
    vectors in each window are centered by their window mean and the unbiased
    denominator ``9 - 1`` is used.  ``"wrap"`` and ``"reflect"`` preserve the
    input spatial size; ``"valid"`` returns shape ``[H-2, W-2, C, C]``.
    Trace-preserving shrinkage is applied after covariance estimation.
    """

    field = np.asarray(coefficients, dtype=np.float64)
    if field.ndim != 3:
        raise ValueError("coefficients must have shape [height,width,channels]")
    height, width, channels = field.shape
    if min(height, width, channels) < 1:
        raise ValueError("coefficients must have non-empty axes")

    if boundary in ("wrap", "reflect"):
        if boundary == "reflect" and (height < 2 or width < 2):
            raise ValueError("reflect boundary requires height and width >= 2")
        padded = np.pad(field, ((1, 1), (1, 1), (0, 0)), mode=boundary)
    elif boundary == "valid":
        if height < 3 or width < 3:
            raise ValueError("valid boundary requires height and width >= 3")
        padded = field
    else:
        raise ValueError("boundary must be 'wrap', 'reflect', or 'valid'")

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        window_shape=(3, 3),
        axis=(0, 1),
    )
    # sliding_window_view produces [out_h,out_w,C,3,3].
    samples = windows.transpose(0, 1, 3, 4, 2).reshape(
        windows.shape[0],
        windows.shape[1],
        9,
        channels,
    )
    centered = samples - np.mean(samples, axis=-2, keepdims=True)
    covariance = np.einsum(
        "...nc,...nd->...cd",
        centered,
        centered,
        optimize=True,
    ) / 8.0
    return trace_preserving_shrinkage(covariance, shrinkage)


def trace_normalized_spectrum(
    covariance: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> SpectrumSummary:
    """Compute normalized eigenvalues, effective rank, and normalized logdet.

    For eigenvalues ``lambda_i`` and positive trace, ``p_i = lambda_i / sum
    lambda_i``.  Effective rank is ``exp(-sum p_i log p_i)`` and ``logdet`` is
    ``sum log(p_i)``.  Tiny negative eigenvalues caused by roundoff are clipped
    to zero.  Entries with trace at most ``epsilon`` are marked invalid and
    receive ``NaN`` shape statistics.
    """

    matrices = np.asarray(covariance, dtype=np.float64)
    if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
        raise ValueError("covariance must end in equal square matrix axes")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    symmetric = 0.5 * (matrices + np.swapaxes(matrices, -1, -2))
    eigenvalues = np.linalg.eigvalsh(symmetric)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    trace = np.sum(eigenvalues, axis=-1)
    valid = trace > epsilon
    normalized = np.full_like(eigenvalues, np.nan)
    np.divide(
        eigenvalues,
        trace[..., None],
        out=normalized,
        where=valid[..., None],
    )

    safe_probabilities = np.where(
        np.isfinite(normalized),
        np.maximum(normalized, epsilon),
        np.nan,
    )
    entropy = -np.sum(
        np.where(
            normalized > 0.0,
            normalized * np.log(safe_probabilities),
            0.0,
        ),
        axis=-1,
    )
    effective_rank = np.where(valid, np.exp(entropy), np.nan)
    logdet = np.where(
        valid,
        np.sum(np.log(safe_probabilities), axis=-1),
        np.nan,
    )
    return SpectrumSummary(
        normalized_eigenvalues=normalized,
        effective_rank=effective_rank,
        logdet=logdet,
        trace=trace,
        valid=valid,
    )


def patch_cvar(patch_scores: np.ndarray, *, alpha: float = 0.9) -> float:
    """Return the exact empirical upper-tail CVaR of finite patch scores.

    ``alpha`` is the lower cumulative-mass cutoff, so the retained upper-tail
    mass is ``1 - alpha``.  Fractional order-statistic weighting is used when
    that mass is not an integer number of patches.  Consequently, CVaR is not
    sensitive to an arbitrary quantile tie convention.
    """

    scores = np.asarray(patch_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("patch_scores must be non-empty")
    if not np.all(np.isfinite(scores)):
        raise ValueError("patch_scores must contain only finite values")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must lie in [0, 1)")

    descending = np.sort(scores)[::-1]
    tail_mass = (1.0 - alpha) * scores.size
    whole = int(np.floor(tail_mass))
    fraction = tail_mass - whole
    total = float(np.sum(descending[:whole]))
    if fraction > 0.0:
        total += fraction * float(descending[whole])
    return total / tail_mass


__all__ = [
    "HAAR_2X2",
    "PHASES_2X2",
    "SpectrumSummary",
    "haar_range_null",
    "local_covariance_3x3",
    "patch_cvar",
    "phase_origin_permutation",
    "polyphase_lift_2x2",
    "trace_normalized_spectrum",
    "trace_preserving_shrinkage",
    "transform_phase_origin",
]
