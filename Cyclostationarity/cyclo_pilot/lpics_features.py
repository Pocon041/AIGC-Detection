"""Dense local polyphase innovation-covariance features.

LPICS treats every 2x2 partition origin symmetrically.  Each scalar subband is
lifted into four polyphase channels, projected onto the three-dimensional Haar
null space, and summarized by the spectrum of a local 3x3 covariance.  Pooling
the complete set of four actual partition origins makes the dense descriptor
invariant to a one-pixel circular translation up to floating-point roundoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cyclo_pilot.lpics import (
    PHASES_2X2,
    haar_range_null,
    local_covariance_3x3,
    polyphase_lift_2x2,
    trace_normalized_spectrum,
)
from cyclo_pilot.lpics_density import spectrum_shape_context


@dataclass(frozen=True)
class LPICSPatchField:
    """All-origin LPICS coordinates with layout ``[origin,band,y,x,...]``."""

    shape: np.ndarray
    logtrace: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class LPICSDescriptor:
    """Fixed-dimensional dense distribution summaries for one map stack."""

    shape: np.ndarray
    energy: np.ndarray
    combined: np.ndarray
    invalid_ratio_by_band: np.ndarray


def extract_lpics_patch_field(
    maps: np.ndarray,
    *,
    covariance_shrinkage: float,
    trace_minimum: float,
    spatial_stride: int = 1,
) -> LPICSPatchField:
    """Extract all four partition-origin local covariance spectra.

    ``maps`` has layout ``[bands,height,width]``.  The input is not cropped by
    this function; the caller owns that experimental boundary decision.
    ``spatial_stride`` is an explicit computational subsampling option.  Exact
    one-pixel shift invariance requires the protocol value ``1``.
    """

    values = np.asarray(maps, dtype=np.float64)
    if values.ndim != 3 or min(values.shape) < 1:
        raise ValueError("maps must have layout [bands,height,width]")
    if not np.all(np.isfinite(values)):
        raise ValueError("maps must contain only finite values")
    if not 0.0 < float(covariance_shrinkage) <= 1.0:
        raise ValueError("covariance_shrinkage must lie in (0,1]")
    if not np.isfinite(trace_minimum) or trace_minimum <= 0.0:
        raise ValueError("trace_minimum must be finite and positive")
    if isinstance(spatial_stride, (bool, np.bool_)) or not isinstance(
        spatial_stride, (int, np.integer)
    ):
        raise TypeError("spatial_stride must be an integer")
    stride = int(spatial_stride)
    if stride < 1:
        raise ValueError("spatial_stride must be positive")

    origin_shapes: list[np.ndarray] = []
    origin_contexts: list[np.ndarray] = []
    origin_validity: list[np.ndarray] = []
    for origin in PHASES_2X2:
        band_shapes: list[np.ndarray] = []
        band_contexts: list[np.ndarray] = []
        band_validity: list[np.ndarray] = []
        for band in values:
            lifted = polyphase_lift_2x2(
                band,
                origin=origin,
                boundary="wrap",
            )
            _, null = haar_range_null(lifted)
            covariance = local_covariance_3x3(
                null,
                boundary="wrap",
                shrinkage=float(covariance_shrinkage),
            )[::stride, ::stride]
            spectrum = trace_normalized_spectrum(
                covariance,
                epsilon=float(trace_minimum),
            )
            converted = spectrum_shape_context(
                spectrum.normalized_eigenvalues,
                spectrum.trace,
                valid=spectrum.valid,
            )
            band_shapes.append(converted.shape)
            band_contexts.append(converted.logtrace)
            band_validity.append(converted.valid)
        origin_shapes.append(np.stack(band_shapes, axis=0))
        origin_contexts.append(np.stack(band_contexts, axis=0))
        origin_validity.append(np.stack(band_validity, axis=0))
    return LPICSPatchField(
        shape=np.stack(origin_shapes, axis=0),
        logtrace=np.stack(origin_contexts, axis=0),
        valid=np.stack(origin_validity, axis=0),
    )


def summarize_lpics_patch_field(
    field: LPICSPatchField,
    *,
    quantiles: Sequence[float],
) -> LPICSDescriptor:
    """Summarize dense patch distributions with fixed per-band quantiles.

    Shape and log-trace entries are pooled over the complete origin/spatial
    set but never across subbands.  Invalid entries do not contribute to a
    quantile and their fraction is returned for a separate numerical gate.
    """

    shape = np.asarray(field.shape, dtype=np.float64)
    context = np.asarray(field.logtrace, dtype=np.float64)
    valid = np.asarray(field.valid)
    if shape.ndim != 5 or shape.shape[0] != 4 or shape.shape[-1] != 2:
        raise ValueError("shape must have layout [4,bands,height,width,2]")
    if context.shape != shape.shape[:-1] or valid.shape != context.shape:
        raise ValueError("logtrace/valid layout does not match shape")
    if valid.dtype.kind != "b":
        raise TypeError("valid must be boolean")

    probabilities = np.asarray(tuple(quantiles), dtype=np.float64)
    if (
        probabilities.ndim != 1
        or probabilities.size < 1
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
        or np.any(np.diff(probabilities) <= 0.0)
    ):
        raise ValueError("quantiles must be strictly increasing values in (0,1)")

    n_bands = shape.shape[1]
    shape_rows: list[np.ndarray] = []
    energy_rows: list[np.ndarray] = []
    invalid = np.empty(n_bands, dtype=np.float64)
    for band in range(n_bands):
        mask = valid[:, band].reshape(-1)
        invalid[band] = 1.0 - float(np.mean(mask))
        if not np.any(mask):
            raise ValueError(f"band {band} has no valid LPICS patches")
        band_shape = shape[:, band].reshape(-1, 2)[mask]
        band_context = context[:, band].reshape(-1)[mask]
        if not np.all(np.isfinite(band_shape)) or not np.all(
            np.isfinite(band_context)
        ):
            raise ValueError("valid LPICS entries must be finite")
        # Coordinate-major layout: all fixed quantiles of ALR-1, then ALR-2.
        shape_rows.append(
            np.concatenate(
                [
                    np.quantile(band_shape[:, coordinate], probabilities)
                    for coordinate in range(2)
                ]
            )
        )
        energy_rows.append(np.quantile(band_context, probabilities))

    shape_descriptor = np.concatenate(shape_rows).astype(np.float64)
    energy_descriptor = np.concatenate(energy_rows).astype(np.float64)
    return LPICSDescriptor(
        shape=shape_descriptor,
        energy=energy_descriptor,
        combined=np.concatenate((shape_descriptor, energy_descriptor)),
        invalid_ratio_by_band=invalid,
    )


def extract_lpics_descriptor(
    maps: np.ndarray,
    *,
    covariance_shrinkage: float,
    trace_minimum: float,
    quantiles: Sequence[float],
    spatial_stride: int = 1,
) -> LPICSDescriptor:
    """Convenience composition of extraction and fixed summary."""

    field = extract_lpics_patch_field(
        maps,
        covariance_shrinkage=covariance_shrinkage,
        trace_minimum=trace_minimum,
        spatial_stride=spatial_stride,
    )
    return summarize_lpics_patch_field(field, quantiles=quantiles)


__all__ = [
    "LPICSDescriptor",
    "LPICSPatchField",
    "extract_lpics_descriptor",
    "extract_lpics_patch_field",
    "summarize_lpics_patch_field",
]
