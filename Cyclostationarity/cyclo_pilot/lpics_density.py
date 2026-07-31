"""Reference-density and conformal scoring primitives for LPICS.

This module is deliberately independent of datasets, source labels, and split
roles.  It accepts NumPy arrays whose first axis is the frequency/subband axis
and keeps the three statistical stages separate:

1. fit context-bin boundaries and a Gaussian shape reference;
2. record calibration Mahalanobis distances in every band/context cell;
3. convert test distances to finite-sample conformal surprisals and aggregate
   the complete set of four partition origins with exact empirical CVaR.

No detector threshold or experimental protocol is selected here.  Quantities
such as the number of context bins, covariance shrinkage, minimum cell count,
quantile method, and CVaR level must be supplied explicitly by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cyclo_pilot.lpics import patch_cvar, trace_preserving_shrinkage


@dataclass(frozen=True)
class ShapeContext:
    """LPICS shape coordinates and log-trace context.

    Invalid entries contain ``NaN`` in both numerical outputs and are marked
    false in ``valid``.
    """

    shape: np.ndarray
    logtrace: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class ReferenceDensity:
    """Per-band, per-context-bin Gaussian reference in two dimensions."""

    context_edges: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    precisions: np.ndarray
    counts: np.ndarray
    shrinkage: float

    @property
    def n_bands(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_context_bins(self) -> int:
        return int(self.means.shape[1])


@dataclass(frozen=True)
class PatchCalibration:
    """Sorted calibration distances for every band/context cell.

    Distances are concatenated in band-major, context-bin-minor order.
    ``offsets`` has length ``n_bands * n_context_bins + 1`` and losslessly
    identifies the slice belonging to each cell.
    """

    sorted_distances: np.ndarray
    offsets: np.ndarray
    n_bands: int
    n_context_bins: int

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets).reshape(self.n_bands, self.n_context_bins)

    def distances_for(self, band: int, context_bin: int) -> np.ndarray:
        """Return the read-only sorted distances for one calibration cell."""

        if not 0 <= band < self.n_bands:
            raise IndexError("band is outside the calibration range")
        if not 0 <= context_bin < self.n_context_bins:
            raise IndexError("context_bin is outside the calibration range")
        flat_index = band * self.n_context_bins + context_bin
        return self.sorted_distances[
            self.offsets[flat_index] : self.offsets[flat_index + 1]
        ]


@dataclass(frozen=True)
class PatchScores:
    """Per-patch LPICS density and conformal quantities."""

    mahalanobis_squared: np.ndarray
    context_bins: np.ndarray
    p_values: np.ndarray
    surprisal: np.ndarray
    valid: np.ndarray


def _readonly(values: np.ndarray, *, dtype: np.dtype | type | None = None) -> np.ndarray:
    output = np.array(values, dtype=dtype, copy=True)
    output.setflags(write=False)
    return output


def _validate_positive_integer(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _prepare_feature_arrays(
    shape: np.ndarray,
    logtrace: np.ndarray,
    valid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    coordinates = np.asarray(shape, dtype=np.float64)
    context = np.asarray(logtrace, dtype=np.float64)
    if coordinates.ndim < 3 or coordinates.shape[-1] != 2:
        raise ValueError(
            "shape must have layout [bands,...,2] with at least one cell axis"
        )
    if context.shape != coordinates.shape[:-1]:
        raise ValueError("logtrace must match shape without its final coordinate axis")
    if coordinates.shape[0] < 1 or np.prod(coordinates.shape[1:-1], dtype=int) < 1:
        raise ValueError("shape must contain at least one band and one cell")

    if valid is None:
        mask = np.ones(context.shape, dtype=bool)
    else:
        raw_mask = np.asarray(valid)
        if raw_mask.dtype.kind != "b":
            raise TypeError("valid must be a boolean array")
        if raw_mask.shape != context.shape:
            raise ValueError("valid must have the same shape as logtrace")
        mask = raw_mask.astype(bool, copy=False)

    if np.any(mask & ~np.isfinite(context)):
        raise ValueError("valid logtrace entries must be finite")
    if np.any(mask[..., None] & ~np.isfinite(coordinates)):
        raise ValueError("valid shape-coordinate entries must be finite")

    original_shape = context.shape
    n_bands = coordinates.shape[0]
    return (
        coordinates.reshape(n_bands, -1, 2),
        context.reshape(n_bands, -1),
        mask.reshape(n_bands, -1),
        original_shape,
    )


def spectrum_shape_context(
    normalized_eigenvalues: np.ndarray,
    trace: np.ndarray,
    *,
    valid: np.ndarray | None = None,
) -> ShapeContext:
    r"""Convert a trace-normalized 3-D spectrum to LPICS coordinates.

    For ascending normalized eigenvalues ``lambda_min <= lambda_mid <=
    lambda_max``, the two additive-log-ratio coordinates are

    .. math::

        (\log(\lambda_{\max}/\lambda_{\min}),
         \log(\lambda_{\mathrm{mid}}/\lambda_{\min})).

    The scalar context is ``log(trace)``.  No numerical floor is introduced:
    a caller-provided valid entry must have strictly positive eigenvalues and
    trace.  This prevents an implementation constant from silently becoming a
    protocol hyperparameter.
    """

    spectrum = np.asarray(normalized_eigenvalues, dtype=np.float64)
    energy = np.asarray(trace, dtype=np.float64)
    if spectrum.ndim < 2 or spectrum.shape[-1] != 3:
        raise ValueError("normalized_eigenvalues must end in a length-3 axis")
    if energy.shape != spectrum.shape[:-1]:
        raise ValueError("trace must match the spectrum leading dimensions")

    if valid is None:
        mask = np.ones(energy.shape, dtype=bool)
    else:
        raw_mask = np.asarray(valid)
        if raw_mask.dtype.kind != "b":
            raise TypeError("valid must be a boolean array")
        if raw_mask.shape != energy.shape:
            raise ValueError("valid must have the same shape as trace")
        mask = raw_mask.astype(bool, copy=False)

    if np.any(mask & (~np.isfinite(energy) | (energy <= 0.0))):
        raise ValueError("valid trace entries must be finite and strictly positive")
    if np.any(mask[..., None] & (~np.isfinite(spectrum) | (spectrum <= 0.0))):
        raise ValueError(
            "valid normalized eigenvalues must be finite and strictly positive"
        )
    if np.any(mask):
        selected = spectrum[mask]
        if np.any(np.diff(selected, axis=-1) < -1e-12):
            raise ValueError("normalized eigenvalues must be in ascending order")
        if not np.allclose(np.sum(selected, axis=-1), 1.0):
            raise ValueError("normalized eigenvalues must sum to one")

    shape = np.full(energy.shape + (2,), np.nan, dtype=np.float64)
    logtrace = np.full(energy.shape, np.nan, dtype=np.float64)
    if np.any(mask):
        selected = spectrum[mask]
        shape[mask, 0] = np.log(selected[:, 2] / selected[:, 0])
        shape[mask, 1] = np.log(selected[:, 1] / selected[:, 0])
        logtrace[mask] = np.log(energy[mask])
    return ShapeContext(
        shape=_readonly(shape),
        logtrace=_readonly(logtrace),
        valid=_readonly(mask, dtype=bool),
    )


def assign_context_bins(logtrace: np.ndarray, context_edges: np.ndarray) -> np.ndarray:
    """Assign values to fixed context bins with an explicit edge convention.

    ``context_edges`` must have layout ``[bands, n_bins + 1]``, start at
    ``-inf``, end at ``+inf``, and be nondecreasing.  An interior edge belongs
    to the bin on its right (NumPy ``searchsorted(..., side='right')``).
    Input ``logtrace`` has layout ``[bands,...]`` and the integer output has
    the same shape.
    """

    context = np.asarray(logtrace, dtype=np.float64)
    edges = np.asarray(context_edges, dtype=np.float64)
    if context.ndim < 2:
        raise ValueError("logtrace must have layout [bands,...]")
    if edges.ndim != 2 or edges.shape[0] != context.shape[0] or edges.shape[1] < 2:
        raise ValueError(
            "context_edges must have shape [bands,n_context_bins+1]"
        )
    if not np.all(np.isneginf(edges[:, 0])) or not np.all(np.isposinf(edges[:, -1])):
        raise ValueError("context_edges must start at -inf and end at +inf")
    if np.any(np.isnan(edges)) or np.any(np.diff(edges, axis=1) < 0.0):
        raise ValueError("context_edges must be nondecreasing and contain no NaN")
    if not np.all(np.isfinite(context)):
        raise ValueError("logtrace must contain only finite values")

    flattened = context.reshape(context.shape[0], -1)
    result = np.empty(flattened.shape, dtype=np.int64)
    for band in range(context.shape[0]):
        result[band] = np.searchsorted(
            edges[band, 1:-1],
            flattened[band],
            side="right",
        )
    return result.reshape(context.shape)


def fit_reference_density(
    shape: np.ndarray,
    logtrace: np.ndarray,
    *,
    valid: np.ndarray | None,
    n_context_bins: int,
    shrinkage: float,
    minimum_count: int,
    quantile_method: str,
) -> ReferenceDensity:
    """Fit context bins and Gaussian shape references from reference cells."""

    n_bins = _validate_positive_integer(
        n_context_bins, "n_context_bins", minimum=1
    )
    min_count = _validate_positive_integer(minimum_count, "minimum_count", minimum=2)
    if not np.isscalar(shrinkage) or not np.isfinite(shrinkage):
        raise TypeError("shrinkage must be a finite scalar")
    rho = float(shrinkage)
    if not 0.0 < rho <= 1.0:
        raise ValueError("shrinkage must lie in (0, 1]")
    if not isinstance(quantile_method, str) or not quantile_method:
        raise TypeError("quantile_method must be a non-empty string")

    coordinates, context, mask, _ = _prepare_feature_arrays(shape, logtrace, valid)
    n_bands = coordinates.shape[0]
    edges = np.empty((n_bands, n_bins + 1), dtype=np.float64)
    edges[:, 0] = -np.inf
    edges[:, -1] = np.inf
    quantiles = np.arange(1, n_bins, dtype=np.float64) / n_bins
    for band in range(n_bands):
        band_context = context[band, mask[band]]
        if band_context.size < n_bins * min_count:
            raise ValueError(
                f"band {band} has too few valid reference cells for the requested bins"
            )
        if n_bins > 1:
            try:
                edges[band, 1:-1] = np.quantile(
                    band_context,
                    quantiles,
                    method=quantile_method,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid quantile_method: {quantile_method!r}") from error

    # Only valid context values are assigned.  Filling invalid entries with a
    # finite sentinel avoids weakening assign_context_bins' strict public API.
    assignable_context = np.where(mask, context, 0.0)
    bins = assign_context_bins(assignable_context, edges)
    means = np.empty((n_bands, n_bins, 2), dtype=np.float64)
    covariances = np.empty((n_bands, n_bins, 2, 2), dtype=np.float64)
    precisions = np.empty_like(covariances)
    counts = np.zeros((n_bands, n_bins), dtype=np.int64)

    for band in range(n_bands):
        for context_bin in range(n_bins):
            selected = mask[band] & (bins[band] == context_bin)
            cell = coordinates[band, selected]
            counts[band, context_bin] = cell.shape[0]
            if cell.shape[0] < min_count:
                raise ValueError(
                    f"reference cell ({band}, {context_bin}) contains "
                    f"{cell.shape[0]} entries, below minimum_count={min_count}"
                )
            cell_mean = np.mean(cell, axis=0)
            centered = cell - cell_mean
            empirical = centered.T @ centered / (cell.shape[0] - 1)
            covariance = trace_preserving_shrinkage(empirical, rho)
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"reference cell ({band}, {context_bin}) has degenerate "
                    "shape covariance after shrinkage"
                ) from error
            means[band, context_bin] = cell_mean
            covariances[band, context_bin] = covariance
            precisions[band, context_bin] = np.linalg.inv(covariance)

    return ReferenceDensity(
        context_edges=_readonly(edges),
        means=_readonly(means),
        covariances=_readonly(covariances),
        precisions=_readonly(precisions),
        counts=_readonly(counts, dtype=np.int64),
        shrinkage=rho,
    )


def mahalanobis_squared(
    reference: ReferenceDensity,
    shape: np.ndarray,
    logtrace: np.ndarray,
    *,
    valid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate squared Mahalanobis distance in fixed reference cells.

    Returns ``(distance, context_bin, valid)`` with the same leading layout as
    ``logtrace``.  Invalid distances are ``NaN`` and invalid bins are ``-1``.
    """

    _validate_reference(reference)
    coordinates, context, mask, original_shape = _prepare_feature_arrays(
        shape, logtrace, valid
    )
    if coordinates.shape[0] != reference.n_bands:
        raise ValueError("shape band count does not match the reference")
    assignable_context = np.where(mask, context, 0.0)
    bins = assign_context_bins(assignable_context, reference.context_edges)
    distances = np.full(context.shape, np.nan, dtype=np.float64)
    public_bins = np.where(mask, bins, -1).astype(np.int64)

    for band in range(reference.n_bands):
        for context_bin in range(reference.n_context_bins):
            selected = mask[band] & (bins[band] == context_bin)
            if not np.any(selected):
                continue
            delta = coordinates[band, selected] - reference.means[band, context_bin]
            distance = np.einsum(
                "ni,ij,nj->n",
                delta,
                reference.precisions[band, context_bin],
                delta,
                optimize=True,
            )
            if not np.all(np.isfinite(distance)):
                raise FloatingPointError(
                    f"non-finite Mahalanobis distance in cell "
                    f"({band}, {context_bin})"
                )
            # Exact arithmetic is nonnegative; clip only negative roundoff.
            distances[band, selected] = np.maximum(distance, 0.0)

    return (
        distances.reshape(original_shape),
        public_bins.reshape(original_shape),
        mask.reshape(original_shape),
    )


def fit_patch_calibration(
    reference: ReferenceDensity,
    shape: np.ndarray,
    logtrace: np.ndarray,
    *,
    valid: np.ndarray | None,
    minimum_count: int,
) -> PatchCalibration:
    """Store every valid calibration-cell distance in sorted form."""

    min_count = _validate_positive_integer(minimum_count, "minimum_count", minimum=1)
    distances, bins, mask = mahalanobis_squared(
        reference,
        shape,
        logtrace,
        valid=valid,
    )
    flattened_distance = distances.reshape(reference.n_bands, -1)
    flattened_bins = bins.reshape(reference.n_bands, -1)
    flattened_mask = mask.reshape(reference.n_bands, -1)
    pieces: list[np.ndarray] = []
    offsets = [0]
    for band in range(reference.n_bands):
        for context_bin in range(reference.n_context_bins):
            selected = flattened_mask[band] & (
                flattened_bins[band] == context_bin
            )
            cell = np.sort(flattened_distance[band, selected])
            if cell.size < min_count:
                raise ValueError(
                    f"calibration cell ({band}, {context_bin}) contains "
                    f"{cell.size} entries, below minimum_count={min_count}"
                )
            pieces.append(cell)
            offsets.append(offsets[-1] + cell.size)

    return PatchCalibration(
        sorted_distances=_readonly(np.concatenate(pieces)),
        offsets=_readonly(offsets, dtype=np.int64),
        n_bands=reference.n_bands,
        n_context_bins=reference.n_context_bins,
    )


def score_conformal_patches(
    reference: ReferenceDensity,
    calibration: PatchCalibration,
    shape: np.ndarray,
    logtrace: np.ndarray,
    *,
    valid: np.ndarray | None,
) -> PatchScores:
    r"""Score test patches using fixed calibration cells.

    For a test distance ``d`` and calibration-cell distances ``d_i``, the
    deterministic finite-sample p-value is

    .. math::

       p = \frac{1 + \#\{i:d_i \ge d\}}{n+1}.

    The ``>=`` comparison is implemented by a left-sided binary search in the
    sorted calibration distances, so exact ties are always included.
    """

    _validate_reference(reference)
    _validate_calibration(calibration)
    if (
        calibration.n_bands != reference.n_bands
        or calibration.n_context_bins != reference.n_context_bins
    ):
        raise ValueError("calibration dimensions do not match the reference")

    distances, bins, mask = mahalanobis_squared(
        reference,
        shape,
        logtrace,
        valid=valid,
    )
    flat_distance = distances.reshape(reference.n_bands, -1)
    flat_bins = bins.reshape(reference.n_bands, -1)
    flat_mask = mask.reshape(reference.n_bands, -1)
    p_values = np.full(flat_distance.shape, np.nan, dtype=np.float64)

    for band in range(reference.n_bands):
        for context_bin in range(reference.n_context_bins):
            selected = flat_mask[band] & (flat_bins[band] == context_bin)
            if not np.any(selected):
                continue
            calibration_cell = calibration.distances_for(band, context_bin)
            insertion = np.searchsorted(
                calibration_cell,
                flat_distance[band, selected],
                side="left",
            )
            count_greater_or_equal = calibration_cell.size - insertion
            p_values[band, selected] = (
                1.0 + count_greater_or_equal
            ) / (calibration_cell.size + 1.0)

    p_values = p_values.reshape(distances.shape)
    surprisal = np.full(distances.shape, np.nan, dtype=np.float64)
    surprisal[mask] = -np.log(p_values[mask])
    return PatchScores(
        mahalanobis_squared=_readonly(distances),
        context_bins=_readonly(bins, dtype=np.int64),
        p_values=_readonly(p_values),
        surprisal=_readonly(surprisal),
        valid=_readonly(mask, dtype=bool),
    )


def all_origin_patch_cvar(
    origin_patch_scores: np.ndarray,
    *,
    valid: np.ndarray | None,
    alpha: float,
) -> float:
    """Aggregate the complete four-origin patch-score set with exact CVaR.

    The first array axis must enumerate all four 2x2 partition origins.  All
    remaining axes (for example band and spatial axes) are pooled as a set.
    The result is invariant to permutations of origins and patches.  When a
    validity mask is supplied, every origin must still contribute at least one
    finite patch, preventing accidental omission of an origin.
    """

    scores = np.asarray(origin_patch_scores, dtype=np.float64)
    if scores.ndim < 2 or scores.shape[0] != 4:
        raise ValueError(
            "origin_patch_scores must have four origins on its first axis"
        )
    if valid is None:
        mask = np.ones(scores.shape, dtype=bool)
    else:
        raw_mask = np.asarray(valid)
        if raw_mask.dtype.kind != "b":
            raise TypeError("valid must be a boolean array")
        if raw_mask.shape != scores.shape:
            raise ValueError("valid must match origin_patch_scores")
        mask = raw_mask.astype(bool, copy=False)
    if np.any(mask & ~np.isfinite(scores)):
        raise ValueError("valid origin patch scores must be finite")
    if np.any(np.sum(mask.reshape(4, -1), axis=1) == 0):
        raise ValueError("each of the four origins must contribute a valid patch")
    return patch_cvar(scores[mask], alpha=alpha)


def _validate_reference(reference: ReferenceDensity) -> None:
    if not isinstance(reference, ReferenceDensity):
        raise TypeError("reference must be a ReferenceDensity")
    edges = np.asarray(reference.context_edges)
    means = np.asarray(reference.means)
    covariance = np.asarray(reference.covariances)
    precision = np.asarray(reference.precisions)
    counts = np.asarray(reference.counts)
    if means.ndim != 3 or means.shape[-1] != 2 or min(means.shape[:2]) < 1:
        raise ValueError("reference means have invalid shape")
    n_bands, n_bins = means.shape[:2]
    if edges.shape != (n_bands, n_bins + 1):
        raise ValueError("reference context edges have invalid shape")
    if covariance.shape != (n_bands, n_bins, 2, 2):
        raise ValueError("reference covariances have invalid shape")
    if precision.shape != covariance.shape or counts.shape != (n_bands, n_bins):
        raise ValueError("reference precision/count arrays have invalid shape")
    if not np.all(np.isneginf(edges[:, 0])) or not np.all(np.isposinf(edges[:, -1])):
        raise ValueError("reference context edges must span [-inf,+inf]")
    if np.any(np.isnan(edges)) or np.any(np.diff(edges, axis=1) < 0.0):
        raise ValueError("reference context edges must be nondecreasing")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)):
        raise ValueError("reference contains non-finite parameters")
    if not np.all(np.isfinite(precision)):
        raise ValueError("reference contains non-finite precision matrices")
    if counts.dtype.kind not in "iu" or np.any(counts < 2):
        raise ValueError("reference contains invalid precision or counts")
    if not np.isscalar(reference.shrinkage) or not np.isfinite(reference.shrinkage):
        raise ValueError("reference shrinkage must be a finite scalar")
    if not 0.0 < float(reference.shrinkage) <= 1.0:
        raise ValueError("reference shrinkage must lie in (0,1]")
    if not np.allclose(covariance, np.swapaxes(covariance, -1, -2)):
        raise ValueError("reference covariance matrices must be symmetric")
    if not np.allclose(precision, np.swapaxes(precision, -1, -2)):
        raise ValueError("reference precision matrices must be symmetric")
    if np.any(np.linalg.eigvalsh(covariance) <= 0.0):
        raise ValueError("reference covariance matrices must be positive definite")
    if np.any(np.linalg.eigvalsh(precision) <= 0.0):
        raise ValueError("reference precision matrices must be positive definite")
    identity = np.eye(2, dtype=np.float64)
    if not np.allclose(covariance @ precision, identity):
        raise ValueError("reference covariance and precision matrices must be inverses")


def _validate_calibration(calibration: PatchCalibration) -> None:
    if not isinstance(calibration, PatchCalibration):
        raise TypeError("calibration must be a PatchCalibration")
    n_bands = _validate_positive_integer(calibration.n_bands, "n_bands", minimum=1)
    n_bins = _validate_positive_integer(
        calibration.n_context_bins, "n_context_bins", minimum=1
    )
    distances = np.asarray(calibration.sorted_distances)
    offsets = np.asarray(calibration.offsets)
    if (
        distances.ndim != 1
        or not np.all(np.isfinite(distances))
        or np.any(distances < 0.0)
    ):
        raise ValueError("calibration distances must be a finite nonnegative vector")
    if offsets.shape != (n_bands * n_bins + 1,) or offsets.dtype.kind not in "iu":
        raise ValueError("calibration offsets have invalid shape or dtype")
    if offsets[0] != 0 or offsets[-1] != distances.size or np.any(np.diff(offsets) <= 0):
        raise ValueError("calibration offsets must define non-empty contiguous cells")
    for index in range(offsets.size - 1):
        cell = distances[offsets[index] : offsets[index + 1]]
        if np.any(np.diff(cell) < 0.0):
            raise ValueError("each calibration cell must be sorted ascending")


__all__ = [
    "PatchCalibration",
    "PatchScores",
    "ReferenceDensity",
    "ShapeContext",
    "all_origin_patch_cvar",
    "assign_context_bins",
    "fit_patch_calibration",
    "fit_reference_density",
    "mahalanobis_squared",
    "score_conformal_patches",
    "spectrum_shape_context",
]
