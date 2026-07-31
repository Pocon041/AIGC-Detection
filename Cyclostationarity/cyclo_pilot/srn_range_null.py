"""Native all-origin range/null tokens for SRN-CPL.

This module is deliberately data agnostic.  It converts a two-dimensional
luma array into local vectors consisting of a 3x3 neighbourhood of Haar range
coefficients and the three null coefficients at the centre cell.  All four
actual 2x2 partition origins are retained.  Consequently, when every coarse
cell is used, a one-pixel circular translation only permutes the returned
vectors.

The range neighbourhood is formed *after* a critically sampled 2x2 lift.  Its
neighbouring cells therefore do not overlap the target cell.  This is
important: an undecimated/sliding range neighbourhood can algebraically leak
the target null coefficient through overlapping pixel averages.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .lpics import haar_range_null, polyphase_lift_2x2


PARTITION_ORIGINS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
)
RANGE_CONTEXT_DIMENSION = 9
NULL_DIMENSION = 3
TOKEN_DIMENSION = RANGE_CONTEXT_DIMENSION + NULL_DIMENSION


def _validate_stride(stride: int) -> int:
    if isinstance(stride, bool) or int(stride) != stride or int(stride) < 1:
        raise ValueError("stride must be a positive integer")
    return int(stride)


def _validate_context_size(context_size: int) -> int:
    if (
        isinstance(context_size, bool)
        or int(context_size) != context_size
        or int(context_size) < 1
        or int(context_size) % 2 == 0
    ):
        raise ValueError("context_size must be a positive odd integer")
    return int(context_size)


def _range_neighbourhood(
    range_coefficient: np.ndarray,
    *,
    boundary: str,
    context_size: int,
) -> np.ndarray:
    values = np.asarray(range_coefficient, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("range_coefficient must be two-dimensional")
    size = _validate_context_size(context_size)
    if min(values.shape) < 2 and boundary == "reflect" and size > 1:
        raise ValueError("reflect boundary requires both dimensions >= 2")
    if boundary not in {"wrap", "reflect"}:
        raise ValueError("context boundary must be 'wrap' or 'reflect'")
    radius = size // 2
    padded = np.pad(values, ((radius, radius), (radius, radius)), mode=boundary)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.asarray(
        windows.reshape(*values.shape, size * size), dtype=np.float64
    )


def range_null_context_field(
    image: np.ndarray,
    *,
    origin: tuple[int, int] = (0, 0),
    lift_boundary: str = "wrap",
    context_boundary: str = "wrap",
    context_size: int = 3,
) -> np.ndarray:
    """Return a native range-context/null token field.

    The leading ``context_size**2`` coordinates are the row-major range
    neighbourhood; its middle coordinate is the range coefficient of the
    target cell.  The final three coordinates are the orthonormal Haar null
    coefficients of that same cell.
    """

    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("image must be a two-dimensional luma array")
    if not np.all(np.isfinite(values)):
        raise ValueError("image contains non-finite values")
    lifted = polyphase_lift_2x2(
        values,
        origin=origin,
        boundary=lift_boundary,  # type: ignore[arg-type]
    )
    range_coefficient, null_coefficients = haar_range_null(lifted)
    range_context = _range_neighbourhood(
        range_coefficient,
        boundary=context_boundary,
        context_size=context_size,
    )
    field = np.concatenate((range_context, null_coefficients), axis=-1)
    token_dimension = int(context_size) ** 2 + NULL_DIMENSION
    if field.shape[-1] != token_dimension or not np.all(np.isfinite(field)):
        raise RuntimeError("invalid range/null token field")
    return np.asarray(field, dtype=np.float64)


def all_origin_range_null_vectors(
    image: np.ndarray,
    *,
    stride: int = 1,
    origins: Iterable[tuple[int, int]] = PARTITION_ORIGINS,
    lift_boundary: str = "wrap",
    context_boundary: str = "wrap",
    context_size: int = 3,
) -> np.ndarray:
    """Pool fixed-grid tokens from every requested actual partition origin.

    The origin is intentionally not appended as a feature.  With the frozen
    four-origin set and ``stride=1``, circular image translation changes only
    row order, not the multiset of returned tokens.
    """

    spatial_stride = _validate_stride(stride)
    selected_origins = tuple(origins)
    if not selected_origins:
        raise ValueError("origins must contain at least one partition origin")
    vectors: list[np.ndarray] = []
    for origin in selected_origins:
        field = range_null_context_field(
            image,
            origin=origin,
            lift_boundary=lift_boundary,
            context_boundary=context_boundary,
            context_size=context_size,
        )
        sampled = field[::spatial_stride, ::spatial_stride]
        vectors.append(sampled.reshape(-1, sampled.shape[-1]))
    result = np.concatenate(vectors, axis=0)
    token_dimension = _validate_context_size(context_size) ** 2 + NULL_DIMENSION
    if result.ndim != 2 or result.shape[1] != token_dimension:
        raise RuntimeError("invalid pooled range/null vectors")
    return np.asarray(result, dtype=np.float64)


def multiscale_all_path_range_null_vectors(
    image: np.ndarray,
    *,
    levels: int = 3,
    stride: int = 1,
    origins: Iterable[tuple[int, int]] = PARTITION_ORIGINS,
    lift_boundary: str = "wrap",
    context_boundary: str = "wrap",
    context_size: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return all recursive phase paths at every Haar analysis level.

    At level ``ell`` there are ``4**ell`` actual partition paths.  Enumerating
    only four origins independently at every scale is insufficient: it omits
    offsets modulo ``2**ell`` and reintroduces phase sensitivity.  This
    routine recursively retains the range output from every parent path and
    applies every child origin.  Each returned level is pooled separately so
    a caller can give all levels equal weight rather than weighting them by
    their number of paths.

    For a square image divisible by ``2**levels`` and ``stride=1``, every
    level contains the same total number of vectors.  Dense all-path vectors
    are exactly invariant as a multiset to circular integer translations.
    """

    if isinstance(levels, bool) or int(levels) != levels or int(levels) < 1:
        raise ValueError("levels must be a positive integer")
    level_count = int(levels)
    spatial_stride = _validate_stride(stride)
    size = _validate_context_size(context_size)
    token_dimension = size * size + NULL_DIMENSION
    selected_origins = tuple(origins)
    if not selected_origins:
        raise ValueError("origins must contain at least one partition origin")
    initial = np.asarray(image, dtype=np.float64)
    if initial.ndim != 2:
        raise ValueError("image must be a two-dimensional luma array")
    if not np.all(np.isfinite(initial)):
        raise ValueError("image contains non-finite values")

    frontier = [initial]
    outputs: list[np.ndarray] = []
    for _level in range(level_count):
        next_frontier: list[np.ndarray] = []
        level_vectors: list[np.ndarray] = []
        for parent_range in frontier:
            for origin in selected_origins:
                lifted = polyphase_lift_2x2(
                    parent_range,
                    origin=origin,
                    boundary=lift_boundary,  # type: ignore[arg-type]
                )
                range_coefficient, null_coefficients = haar_range_null(lifted)
                range_context = _range_neighbourhood(
                    range_coefficient,
                    boundary=context_boundary,
                    context_size=size,
                )
                field = np.concatenate((range_context, null_coefficients), axis=-1)
                sampled = field[::spatial_stride, ::spatial_stride]
                level_vectors.append(sampled.reshape(-1, token_dimension))
                next_frontier.append(range_coefficient)
        pooled = np.concatenate(level_vectors, axis=0)
        if pooled.shape[1] != token_dimension or not np.all(np.isfinite(pooled)):
            raise RuntimeError("invalid multiscale range/null vectors")
        outputs.append(np.asarray(pooled, dtype=np.float64))
        frontier = next_frontier
    return tuple(outputs)


def split_range_and_null(
    vectors: np.ndarray,
    *,
    context_size: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Split pooled tokens into range context and three null targets."""

    values = np.asarray(vectors, dtype=np.float64)
    range_dimension = _validate_context_size(context_size) ** 2
    token_dimension = range_dimension + NULL_DIMENSION
    if values.ndim != 2 or values.shape[1] != token_dimension:
        raise ValueError(f"vectors must have shape [n,{token_dimension}]")
    if not np.all(np.isfinite(values)):
        raise ValueError("vectors contain non-finite values")
    return values[:, :range_dimension], values[:, range_dimension:]


__all__ = [
    "NULL_DIMENSION",
    "PARTITION_ORIGINS",
    "RANGE_CONTEXT_DIMENSION",
    "TOKEN_DIMENSION",
    "all_origin_range_null_vectors",
    "multiscale_all_path_range_null_vectors",
    "range_null_context_field",
    "split_range_and_null",
]
