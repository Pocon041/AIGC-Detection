"""Alias-direction primitives for patch-level LPICS scoring.

The direction model is fitted only from paired direct-term and phase-
reconstruction patch fields.  For each fixed reference band/context cell it
estimates the mean shape displacement

``d = E[phi(reconstruction) - phi(direct)]``

and normalizes that displacement in the corresponding reference precision
metric.  Test patches are scored by their positive, precision-weighted
projection onto the fitted direction.  All four actual 2x2 partition origins
are mandatory and pooled symmetrically.

The fitting API accepts iterables and accumulates cell sums and counts one
field pair at a time.  It therefore does not require stacking dense patch
fields from all images in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import Iterable

import numpy as np

from cyclo_pilot.lpics import patch_cvar
from cyclo_pilot.lpics_density import ReferenceDensity, assign_context_bins
from cyclo_pilot.lpics_features import LPICSPatchField


@dataclass(frozen=True)
class AliasDirectionModel:
    """Per-reference-cell unit directions in the precision metric.

    ``directions`` has layout ``[band,context_bin,2]`` and satisfies
    ``direction.T @ precision @ direction == 1`` up to floating-point error.
    ``norms`` stores the precision norm of the unnormalized mean displacement,
    and ``counts`` records the exact number of paired valid patches used in
    each cell.
    """

    directions: np.ndarray
    norms: np.ndarray
    counts: np.ndarray
    minimum_count: int
    minimum_direction_norm: float
    raw_alias_norms: np.ndarray | None = None
    nuisance_norms: np.ndarray | None = None
    retained_norm_fraction: np.ndarray | None = None
    alias_nuisance_cosine: np.ndarray | None = None
    nuisance_projection_coefficients: np.ndarray | None = None
    orthogonality_error: np.ndarray | None = None

    @property
    def n_bands(self) -> int:
        return int(self.directions.shape[0])

    @property
    def n_context_bins(self) -> int:
        return int(self.directions.shape[1])


@dataclass(frozen=True)
class AliasDirectionScore:
    """Image score and its complete all-origin patch audit trail."""

    score: float
    invalid_ratio: float
    projections: np.ndarray
    context_bins: np.ndarray


@dataclass(frozen=True)
class NuisanceProjectionAudit:
    """Precision-metric Gram-Schmidt audit for direct-term removal."""

    alias_nuisance_cosine: np.ndarray
    retained_norm_fraction: np.ndarray


def _readonly(values: np.ndarray, *, dtype: np.dtype | type | None = None) -> np.ndarray:
    output = np.array(values, dtype=dtype, copy=True)
    output.setflags(write=False)
    return output


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _validate_reference(reference: ReferenceDensity) -> tuple[int, int]:
    if not isinstance(reference, ReferenceDensity):
        raise TypeError("reference must be a ReferenceDensity")
    means = np.asarray(reference.means, dtype=np.float64)
    precisions = np.asarray(reference.precisions, dtype=np.float64)
    edges = np.asarray(reference.context_edges, dtype=np.float64)
    if means.ndim != 3 or means.shape[-1] != 2 or min(means.shape[:2]) < 1:
        raise ValueError("reference means must have shape [bands,bins,2]")
    n_bands, n_bins = means.shape[:2]
    if precisions.shape != (n_bands, n_bins, 2, 2):
        raise ValueError("reference precisions have incompatible shape")
    if edges.shape != (n_bands, n_bins + 1):
        raise ValueError("reference context edges have incompatible shape")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(precisions)):
        raise ValueError("reference mean and precision entries must be finite")
    if not np.allclose(precisions, np.swapaxes(precisions, -1, -2)):
        raise ValueError("reference precisions must be symmetric")
    if np.any(np.linalg.eigvalsh(precisions) <= 0.0):
        raise ValueError("reference precisions must be positive definite")
    # Delegate the exact edge convention and its validation to the shared
    # implementation using one finite sentinel per band.
    assign_context_bins(np.zeros((n_bands, 1), dtype=np.float64), edges)
    return n_bands, n_bins


def _validate_field(
    field: LPICSPatchField,
    *,
    name: str,
    n_bands: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(field, LPICSPatchField):
        raise TypeError(f"{name} entries must be LPICSPatchField instances")
    shape = np.asarray(field.shape, dtype=np.float64)
    context = np.asarray(field.logtrace, dtype=np.float64)
    raw_valid = np.asarray(field.valid)
    if shape.ndim != 5 or shape.shape[0] != 4 or shape.shape[1] != n_bands:
        raise ValueError(
            f"{name}.shape must have layout [4,{n_bands},height,width,2]"
        )
    if shape.shape[-1] != 2 or min(shape.shape[2:4]) < 1:
        raise ValueError(f"{name}.shape has invalid spatial or coordinate axes")
    if context.shape != shape.shape[:-1] or raw_valid.shape != context.shape:
        raise ValueError(f"{name}.logtrace/valid layout does not match shape")
    if raw_valid.dtype.kind != "b":
        raise TypeError(f"{name}.valid must be boolean")
    valid = raw_valid.astype(bool, copy=False)
    if np.any(valid & ~np.isfinite(context)):
        raise ValueError(f"valid {name}.logtrace entries must be finite")
    if np.any(valid[..., None] & ~np.isfinite(shape)):
        raise ValueError(f"valid {name}.shape entries must be finite")
    return shape, context, valid


def _context_bins(
    context: np.ndarray,
    valid: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """Assign ``[origin,band,y,x]`` context while preserving that layout."""

    assignable = np.where(valid, context, 0.0)
    band_first = np.moveaxis(assignable, 1, 0)
    assigned = assign_context_bins(band_first, edges)
    return np.moveaxis(assigned, 0, 1)


def _field_iterator(
    fields: LPICSPatchField | Iterable[LPICSPatchField],
    *,
    name: str,
) -> Iterable[LPICSPatchField]:
    if isinstance(fields, LPICSPatchField):
        return iter((fields,))
    if isinstance(fields, (str, bytes)):
        raise TypeError(f"{name} must be a patch field or an iterable of fields")
    try:
        return iter(fields)
    except TypeError as error:
        raise TypeError(
            f"{name} must be a patch field or an iterable of fields"
        ) from error


def fit_alias_directions(
    reference: ReferenceDensity,
    direct_fields: LPICSPatchField | Iterable[LPICSPatchField],
    reconstructed_fields: LPICSPatchField | Iterable[LPICSPatchField],
    *,
    minimum_count: int,
    minimum_direction_norm: float,
    base_fields: LPICSPatchField | Iterable[LPICSPatchField] | None = None,
    nuisance_projection: bool = False,
    minimum_retained_fraction: float = 0.0,
) -> AliasDirectionModel:
    r"""Fit precision-normalized alias directions from paired fields.

    Every field has layout ``[4 origins,bands,height,width,...]``.  With the
    default ``base_fields=None`` behavior, the two iterables are consumed in
    lockstep and context assignment uses the direct-term field.

    When ``nuisance_projection=True``, a third untouched parent-real field is
    mandatory for every pair.  Context bins and the common validity set are
    then fixed by the triple ``base/direct/reconstruction``.  The function
    jointly estimates ``d_A=E[phi(R)-phi(B)]`` and
    ``d_L=E[phi(B)-phi(x)]`` on exactly the same patches, and removes ``d_L``
    from ``d_A`` in the frozen real-reference precision metric before final
    normalization.  This prevents an intervention from redefining its own
    nuisance context or from gaining a different missing-data weight.

    For cell ``(k,c)``, the returned direction is

    .. math::

       \bar d_{kc} / \sqrt{\bar d_{kc}^T P_{kc}\bar d_{kc}},

    where ``P`` is the fixed reference precision.  Any underpopulated or
    near-zero cell raises instead of inventing a direction.
    """

    n_bands, n_bins = _validate_reference(reference)
    min_count = _positive_integer(minimum_count, "minimum_count")
    if not np.isscalar(minimum_direction_norm) or not np.isfinite(
        minimum_direction_norm
    ):
        raise TypeError("minimum_direction_norm must be a finite scalar")
    min_norm = float(minimum_direction_norm)
    if min_norm <= 0.0:
        raise ValueError("minimum_direction_norm must be positive")
    if not isinstance(nuisance_projection, (bool, np.bool_)):
        raise TypeError("nuisance_projection must be boolean")
    if not np.isscalar(minimum_retained_fraction) or not np.isfinite(
        minimum_retained_fraction
    ):
        raise TypeError("minimum_retained_fraction must be a finite scalar")
    retained_minimum = float(minimum_retained_fraction)
    if not 0.0 <= retained_minimum <= 1.0:
        raise ValueError("minimum_retained_fraction must lie in [0,1]")
    if nuisance_projection and base_fields is None:
        raise ValueError("base_fields are required for nuisance_projection")
    if not nuisance_projection and base_fields is not None:
        raise ValueError("base_fields require nuisance_projection=True")

    sums = np.zeros((n_bands, n_bins, 2), dtype=np.float64)
    nuisance_sums = np.zeros_like(sums)
    counts = np.zeros((n_bands, n_bins), dtype=np.int64)
    sentinel = object()
    n_pairs = 0
    if nuisance_projection:
        paired = zip_longest(
            _field_iterator(base_fields, name="base_fields"),
            _field_iterator(direct_fields, name="direct_fields"),
            _field_iterator(reconstructed_fields, name="reconstructed_fields"),
            fillvalue=sentinel,
        )
    else:
        paired = (
            (None, direct_field, reconstructed_field)
            for direct_field, reconstructed_field in zip_longest(
                _field_iterator(direct_fields, name="direct_fields"),
                _field_iterator(reconstructed_fields, name="reconstructed_fields"),
                fillvalue=sentinel,
            )
        )
    for pair_index, (base_field, direct_field, reconstructed_field) in enumerate(paired):
        if (
            direct_field is sentinel
            or reconstructed_field is sentinel
            or base_field is sentinel
        ):
            raise ValueError("base/direct/reconstructed field iterables must have equal length")
        direct_shape, direct_context, direct_valid = _validate_field(
            direct_field,
            name=f"direct_fields[{pair_index}]",
            n_bands=n_bands,
        )
        reconstructed_shape, _, reconstructed_valid = _validate_field(
            reconstructed_field,
            name=f"reconstructed_fields[{pair_index}]",
            n_bands=n_bands,
        )
        if reconstructed_shape.shape != direct_shape.shape:
            raise ValueError(
                f"field pair {pair_index} must have identical dense patch layout"
            )
        if nuisance_projection:
            base_shape, base_context, base_valid = _validate_field(
                base_field,
                name=f"base_fields[{pair_index}]",
                n_bands=n_bands,
            )
            if base_shape.shape != direct_shape.shape:
                raise ValueError(
                    f"field triple {pair_index} must have identical dense patch layout"
                )
            valid_pair = base_valid & direct_valid & reconstructed_valid
            bin_context = base_context
            bin_valid = base_valid
        else:
            base_shape = None
            valid_pair = direct_valid & reconstructed_valid
            bin_context = direct_context
            bin_valid = direct_valid
        bins = _context_bins(
            bin_context,
            bin_valid,
            np.asarray(reference.context_edges, dtype=np.float64),
        )
        delta = reconstructed_shape - direct_shape
        nuisance_delta = (
            direct_shape - base_shape if nuisance_projection else None
        )
        for band in range(n_bands):
            for context_bin in range(n_bins):
                selected = valid_pair[:, band] & (
                    bins[:, band] == context_bin
                )
                if not np.any(selected):
                    continue
                cell_delta = delta[:, band][selected]
                sums[band, context_bin] += np.sum(cell_delta, axis=0)
                if nuisance_projection:
                    nuisance_sums[band, context_bin] += np.sum(
                        nuisance_delta[:, band][selected],
                        axis=0,
                    )
                counts[band, context_bin] += cell_delta.shape[0]
        n_pairs += 1

    if n_pairs == 0:
        raise ValueError("at least one paired patch field is required")
    deficient = np.argwhere(counts < min_count)
    if deficient.size:
        band, context_bin = deficient[0]
        raise ValueError(
            f"alias-direction cell ({band}, {context_bin}) contains "
            f"{counts[band, context_bin]} paired patches, below "
            f"minimum_count={min_count}"
        )

    mean_delta = sums / counts[..., None]
    precisions = np.asarray(reference.precisions, dtype=np.float64)
    raw_squared_norms = np.einsum(
        "...i,...ij,...j->...",
        mean_delta,
        precisions,
        mean_delta,
        optimize=True,
    )
    raw_norms = np.sqrt(np.maximum(raw_squared_norms, 0.0))
    raw_too_small = np.argwhere(raw_norms <= min_norm)
    if raw_too_small.size:
        band, context_bin = raw_too_small[0]
        raise ValueError(
            f"raw alias-direction cell ({band}, {context_bin}) has precision "
            f"norm {raw_norms[band, context_bin]:.6g}, not above "
            f"minimum_direction_norm={min_norm:.6g}"
        )

    nuisance_norms = None
    retained = None
    cosine = None
    coefficients = None
    orthogonality = None
    if nuisance_projection:
        mean_nuisance = nuisance_sums / counts[..., None]
        nuisance_squared_norms = np.einsum(
            "...i,...ij,...j->...",
            mean_nuisance,
            precisions,
            mean_nuisance,
            optimize=True,
        )
        nuisance_norms = np.sqrt(np.maximum(nuisance_squared_norms, 0.0))
        active = nuisance_norms > min_norm
        inner = np.einsum(
            "...i,...ij,...j->...",
            mean_nuisance,
            precisions,
            mean_delta,
            optimize=True,
        )
        coefficients = np.zeros_like(inner)
        coefficients[active] = inner[active] / nuisance_squared_norms[active]
        projected = mean_delta - coefficients[..., None] * mean_nuisance
        projected_squared_norms = np.einsum(
            "...i,...ij,...j->...",
            projected,
            precisions,
            projected,
            optimize=True,
        )
        norms = np.sqrt(np.maximum(projected_squared_norms, 0.0))
        retained = norms / raw_norms
        cosine = np.zeros_like(inner)
        cosine[active] = inner[active] / (
            nuisance_norms[active] * raw_norms[active]
        )
        orthogonality = np.zeros_like(inner)
        valid_orthogonal = active & (norms > 0.0)
        residual_inner = np.einsum(
            "...i,...ij,...j->...",
            mean_nuisance,
            precisions,
            projected,
            optimize=True,
        )
        orthogonality[valid_orthogonal] = np.abs(
            residual_inner[valid_orthogonal]
        ) / (
            nuisance_norms[valid_orthogonal] * norms[valid_orthogonal]
        )
        mean_delta = projected
        low_retention = np.argwhere(active & (retained < retained_minimum))
        if low_retention.size:
            band, context_bin = low_retention[0]
            raise ValueError(
                f"nuisance-orthogonal alias cell ({band}, {context_bin}) retains "
                f"only {retained[band, context_bin]:.6g} of its raw precision "
                f"norm, below minimum_retained_fraction={retained_minimum:.6g}"
            )
    else:
        norms = raw_norms

    too_small = np.argwhere(norms <= min_norm)
    if too_small.size:
        band, context_bin = too_small[0]
        raise ValueError(
            f"alias-direction cell ({band}, {context_bin}) has precision norm "
            f"{norms[band, context_bin]:.6g}, not above "
            f"minimum_direction_norm={min_norm:.6g}"
        )
    directions = mean_delta / norms[..., None]
    return AliasDirectionModel(
        directions=_readonly(directions),
        norms=_readonly(norms),
        counts=_readonly(counts, dtype=np.int64),
        minimum_count=min_count,
        minimum_direction_norm=min_norm,
        raw_alias_norms=_readonly(raw_norms),
        nuisance_norms=None if nuisance_norms is None else _readonly(nuisance_norms),
        retained_norm_fraction=None if retained is None else _readonly(retained),
        alias_nuisance_cosine=None if cosine is None else _readonly(cosine),
        nuisance_projection_coefficients=(
            None if coefficients is None else _readonly(coefficients)
        ),
        orthogonality_error=(
            None if orthogonality is None else _readonly(orthogonality)
        ),
    )


def _validate_model(
    reference: ReferenceDensity,
    model: AliasDirectionModel,
) -> tuple[int, int]:
    n_bands, n_bins = _validate_reference(reference)
    if not isinstance(model, AliasDirectionModel):
        raise TypeError("model must be an AliasDirectionModel")
    directions = np.asarray(model.directions, dtype=np.float64)
    norms = np.asarray(model.norms, dtype=np.float64)
    counts = np.asarray(model.counts)
    if directions.shape != (n_bands, n_bins, 2):
        raise ValueError("model directions do not match the reference")
    if norms.shape != (n_bands, n_bins) or counts.shape != norms.shape:
        raise ValueError("model norm/count arrays have incompatible shape")
    if counts.dtype.kind not in "iu" or np.any(counts < model.minimum_count):
        raise ValueError("model contains invalid cell counts")
    if not np.all(np.isfinite(directions)) or not np.all(np.isfinite(norms)):
        raise ValueError("model directions and norms must be finite")
    if np.any(norms <= model.minimum_direction_norm):
        raise ValueError("model contains a direction below its frozen norm threshold")
    precision_norm = np.einsum(
        "...i,...ij,...j->...",
        directions,
        np.asarray(reference.precisions, dtype=np.float64),
        directions,
        optimize=True,
    )
    if not np.allclose(precision_norm, 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("model directions are not normalized in reference precision")
    return n_bands, n_bins


def score_alias_direction(
    reference: ReferenceDensity,
    model: AliasDirectionModel,
    field: LPICSPatchField,
    *,
    alpha: float,
) -> AliasDirectionScore:
    r"""Score one all-origin field by its positive alias-direction projection.

    A valid patch in reference cell ``(k,c)`` receives

    .. math::

       \max\left(0,
       \frac{d_{kc}^T P_{kc}(\phi-m_{kc})}
            {\sqrt{d_{kc}^T P_{kc}d_{kc}}}\right).

    Invalid patches receive exactly zero and remain in the fixed CVaR pool.
    This prevents a numerically difficult image from gaining an artificial
    score increase merely because low-scoring patches were removed.
    """

    n_bands, n_bins = _validate_model(reference, model)
    shape, context, valid = _validate_field(
        field,
        name="field",
        n_bands=n_bands,
    )
    bins = _context_bins(
        context,
        valid,
        np.asarray(reference.context_edges, dtype=np.float64),
    )
    projections = np.zeros(context.shape, dtype=np.float64)
    means = np.asarray(reference.means, dtype=np.float64)
    precisions = np.asarray(reference.precisions, dtype=np.float64)
    directions = np.asarray(model.directions, dtype=np.float64)
    for band in range(n_bands):
        for context_bin in range(n_bins):
            selected = valid[:, band] & (bins[:, band] == context_bin)
            if not np.any(selected):
                continue
            centered = shape[:, band][selected] - means[band, context_bin]
            projection = np.einsum(
                "i,ij,nj->n",
                directions[band, context_bin],
                precisions[band, context_bin],
                centered,
                optimize=True,
            )
            if not np.all(np.isfinite(projection)):
                raise FloatingPointError(
                    f"non-finite alias projection in cell ({band}, {context_bin})"
                )
            projections[:, band][selected] = np.maximum(projection, 0.0)

    public_bins = np.where(valid, bins, -1).astype(np.int64)
    invalid_ratio = 1.0 - float(np.mean(valid))
    # Pool every patch, including explicit zeros at invalid locations.
    score = patch_cvar(projections, alpha=alpha)
    return AliasDirectionScore(
        score=float(score),
        invalid_ratio=invalid_ratio,
        projections=_readonly(projections),
        context_bins=_readonly(public_bins, dtype=np.int64),
    )


def orthogonalize_alias_against_nuisance(
    reference: ReferenceDensity,
    alias_model: AliasDirectionModel,
    nuisance_model: AliasDirectionModel,
    *,
    minimum_direction_norm: float,
) -> tuple[AliasDirectionModel, NuisanceProjectionAudit]:
    r"""Remove the matched-direct nuisance direction in the precision metric.

    For each band/context cell, let ``d`` be the raw alias displacement and
    let ``u`` be the unit-precision direct-term nuisance direction.  This
    performs the fixed Gram-Schmidt step

    .. math::

       d_\perp=d-u(u^T P d),

    then returns ``d_perp`` normalized under the same frozen real precision
    ``P``.  A collinear or numerically tiny remainder is an explicit failure.
    The operation uses only real paired surrogate effects and cannot introduce
    a fake-derived direction.
    """

    _validate_model(reference, alias_model)
    _validate_model(reference, nuisance_model)
    if not np.isscalar(minimum_direction_norm) or not np.isfinite(
        minimum_direction_norm
    ):
        raise TypeError("minimum_direction_norm must be a finite scalar")
    minimum = float(minimum_direction_norm)
    if minimum <= 0.0:
        raise ValueError("minimum_direction_norm must be positive")

    precision = np.asarray(reference.precisions, dtype=np.float64)
    raw_alias = (
        np.asarray(alias_model.directions, dtype=np.float64)
        * np.asarray(alias_model.norms, dtype=np.float64)[..., None]
    )
    nuisance_unit = np.asarray(nuisance_model.directions, dtype=np.float64)
    coefficient = np.einsum(
        "...i,...ij,...j->...",
        nuisance_unit,
        precision,
        raw_alias,
        optimize=True,
    )
    perpendicular = raw_alias - coefficient[..., None] * nuisance_unit
    squared_norm = np.einsum(
        "...i,...ij,...j->...",
        perpendicular,
        precision,
        perpendicular,
        optimize=True,
    )
    perpendicular_norm = np.sqrt(np.maximum(squared_norm, 0.0))
    too_small = np.argwhere(perpendicular_norm <= minimum)
    if too_small.size:
        band, context_bin = too_small[0]
        raise ValueError(
            f"nuisance-orthogonal alias cell ({band}, {context_bin}) has "
            f"precision norm {perpendicular_norm[band, context_bin]:.6g}, "
            f"not above minimum_direction_norm={minimum:.6g}"
        )
    normalized = perpendicular / perpendicular_norm[..., None]
    alias_norm = np.asarray(alias_model.norms, dtype=np.float64)
    cosine = coefficient / alias_norm
    retained = perpendicular_norm / alias_norm
    counts = np.minimum(
        np.asarray(alias_model.counts, dtype=np.int64),
        np.asarray(nuisance_model.counts, dtype=np.int64),
    )
    minimum_count = max(alias_model.minimum_count, nuisance_model.minimum_count)
    if np.any(counts < minimum_count):
        raise ValueError("joint alias/nuisance counts fall below the frozen minimum")
    model = AliasDirectionModel(
        directions=_readonly(normalized),
        norms=_readonly(perpendicular_norm),
        counts=_readonly(counts, dtype=np.int64),
        minimum_count=int(minimum_count),
        minimum_direction_norm=minimum,
    )
    audit = NuisanceProjectionAudit(
        alias_nuisance_cosine=_readonly(cosine),
        retained_norm_fraction=_readonly(retained),
    )
    return model, audit


__all__ = [
    "AliasDirectionModel",
    "AliasDirectionScore",
    "NuisanceProjectionAudit",
    "fit_alias_directions",
    "orthogonalize_alias_against_nuisance",
    "score_alias_direction",
]
