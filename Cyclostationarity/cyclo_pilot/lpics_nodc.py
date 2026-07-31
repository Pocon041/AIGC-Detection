"""Nuisance-orthogonal descriptor contrast primitives for LPICS.

This module is deliberately data agnostic.  It operates only on fixed-width
real-image descriptors and matched surrogate descriptors; it never loads an
image, reads a detector label, or evaluates a fake/test distribution.

The fitted geometry has three steps:

1. fit a symmetric descriptor whitener from original real descriptors only;
2. span the source-dependent direct-term loss effects ``mean(B - X)`` and
   remove that nuisance span from every source-by-phase alias effect
   ``mean(R_p - B)``;
3. unit-normalize every valid projected source-by-phase effect, average the
   resulting directional votes with a fixed source-by-phase denominator, and
   normalize that mean to obtain one passive descriptor-score direction.

All effects, bases, diagnostics, and numerical hyperparameters are stored in
an immutable model.  Binary AUC and other generic contrast utilities remain
in :mod:`cyclo_pilot.lpics_contrast` and are intentionally not duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class DegenerateNODCError(ValueError):
    """Raised when a nuisance-orthogonal common effect is not identifiable."""


def _readonly_float_array(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _readonly_int_array(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _validate_finite_descriptors(
    descriptors: np.ndarray,
    *,
    name: str,
    dimension: int | None = None,
) -> np.ndarray:
    values = np.asarray(descriptors, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] < 1:
        raise ValueError(f"{name} must have a non-empty final descriptor axis")
    if dimension is not None and values.shape[-1] != dimension:
        raise ValueError(f"{name} has the wrong descriptor dimension")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


@dataclass(frozen=True)
class DescriptorWhitener:
    """Immutable symmetric whitener fitted from original real descriptors.

    For a row descriptor ``x``, :meth:`transform` computes

    ``(x - center) @ whitening_matrix``.

    ``regularized_covariance`` is the raw descriptor covariance after the
    frozen trace-preserving shrinkage.  No coordinate standardization or
    additive ridge is used: both would change the geometry being audited.
    The stored symmetric matrix is its inverse square root.
    """

    center: np.ndarray
    empirical_covariance: np.ndarray
    regularized_covariance: np.ndarray
    whitening_matrix: np.ndarray
    n_fit: int
    covariance_shrinkage: float
    covariance_trace_minimum: float

    def __post_init__(self) -> None:
        center = _readonly_float_array(self.center)
        empirical = _readonly_float_array(self.empirical_covariance)
        covariance = _readonly_float_array(self.regularized_covariance)
        matrix = _readonly_float_array(self.whitening_matrix)
        if center.ndim != 1 or center.size < 1:
            raise ValueError("center must be a non-empty vector")
        dimension = center.size
        if empirical.shape != (dimension, dimension):
            raise ValueError("empirical_covariance has the wrong square shape")
        if covariance.shape != (dimension, dimension):
            raise ValueError("regularized_covariance has the wrong square shape")
        if matrix.shape != (dimension, dimension):
            raise ValueError("whitening_matrix has the wrong square shape")
        if not all(
            np.all(np.isfinite(values))
            for values in (center, empirical, covariance, matrix)
        ):
            raise ValueError("whitener arrays must be finite")
        if not np.allclose(empirical, empirical.T, atol=1e-12, rtol=1e-12):
            raise ValueError("empirical_covariance must be symmetric")
        if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-12):
            raise ValueError("regularized_covariance must be symmetric")
        if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
            raise ValueError("whitening_matrix must be symmetric")
        if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
            raise ValueError("regularized_covariance must be positive definite")
        if self.n_fit < 2:
            raise ValueError("n_fit must be at least two")
        if not 0.0 <= self.covariance_shrinkage <= 1.0:
            raise ValueError("covariance_shrinkage must lie in [0, 1]")
        if self.covariance_trace_minimum <= 0.0:
            raise ValueError("covariance_trace_minimum must be positive")
        if float(np.trace(empirical)) <= self.covariance_trace_minimum:
            raise ValueError("empirical covariance trace is below the frozen minimum")

        object.__setattr__(self, "center", center)
        object.__setattr__(self, "empirical_covariance", empirical)
        object.__setattr__(self, "regularized_covariance", covariance)
        object.__setattr__(self, "whitening_matrix", matrix)

    @property
    def descriptor_dimension(self) -> int:
        """Return the fixed descriptor width accepted by the whitener."""

        return int(self.center.size)

    def transform(self, descriptors: np.ndarray) -> np.ndarray:
        """Standardize and symmetrically whiten descriptor vectors."""

        values = _validate_finite_descriptors(
            descriptors,
            name="descriptors",
            dimension=self.descriptor_dimension,
        )
        return np.einsum(
            "...d,dk->...k",
            values - self.center,
            self.whitening_matrix,
            optimize=True,
        )


def fit_descriptor_whitener(
    original_descriptors: np.ndarray,
    *,
    covariance_shrinkage: float,
    covariance_trace_minimum: float,
) -> DescriptorWhitener:
    """Fit a symmetric whitener from original real descriptors only.

    The raw unbiased descriptor covariance ``C`` is regularized as

    ``(1-rho) C + rho trace(C)/d I``.

    No coordinate-wise rescaling and no additive ridge are permitted.  A
    near-zero trace is an explicit numerical failure rather than a tuning
    opportunity.
    """

    if not 0.0 <= covariance_shrinkage <= 1.0:
        raise ValueError("covariance_shrinkage must lie in [0, 1]")
    if covariance_trace_minimum <= 0.0:
        raise ValueError("covariance_trace_minimum must be positive")

    original = _validate_finite_descriptors(
        original_descriptors,
        name="original_descriptors",
    )
    if original.ndim != 2:
        raise ValueError("original_descriptors must have shape [n,dimension]")
    n_fit, dimension = original.shape
    if n_fit < 2:
        raise ValueError("at least two original descriptors are required")

    center = np.mean(original, axis=0)
    centered = original - center
    covariance = centered.T @ centered / float(n_fit - 1)
    covariance = 0.5 * (covariance + covariance.T)
    covariance_trace = float(np.trace(covariance))
    if not np.isfinite(covariance_trace) or covariance_trace <= covariance_trace_minimum:
        raise DegenerateNODCError(
            "empirical descriptor covariance trace is below the frozen minimum"
        )
    isotropic_variance = covariance_trace / dimension
    regularized = (
        (1.0 - covariance_shrinkage) * covariance
        + covariance_shrinkage
        * isotropic_variance
        * np.eye(dimension, dtype=np.float64)
    )
    regularized = 0.5 * (regularized + regularized.T)
    eigenvalues, eigenvectors = np.linalg.eigh(regularized)
    if np.min(eigenvalues) <= 0.0:
        raise DegenerateNODCError(
            "regularized descriptor covariance is not positive definite"
        )
    whitening_matrix = (
        eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
    ) @ eigenvectors.T
    whitening_matrix = 0.5 * (whitening_matrix + whitening_matrix.T)

    return DescriptorWhitener(
        center=center,
        empirical_covariance=covariance,
        regularized_covariance=regularized,
        whitening_matrix=whitening_matrix,
        n_fit=int(n_fit),
        covariance_shrinkage=float(covariance_shrinkage),
        covariance_trace_minimum=float(covariance_trace_minimum),
    )


def project_away_span(values: np.ndarray, orthonormal_basis: np.ndarray) -> np.ndarray:
    """Project row vectors away from a supplied orthonormal row basis."""

    vectors = _validate_finite_descriptors(values, name="values")
    basis = np.asarray(orthonormal_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[1] != vectors.shape[-1]:
        raise ValueError(
            "orthonormal_basis must have shape [rank,descriptor_dimension]"
        )
    if not np.all(np.isfinite(basis)):
        raise ValueError("orthonormal_basis must contain only finite values")
    if basis.shape[0] == 0:
        return np.array(vectors, dtype=np.float64, copy=True)
    gram = basis @ basis.T
    if not np.allclose(gram, np.eye(basis.shape[0]), atol=1e-10, rtol=1e-10):
        raise ValueError("orthonormal_basis rows must be orthonormal")
    coefficients = np.einsum("...d,kd->...k", vectors, basis, optimize=True)
    nuisance_component = np.einsum(
        "...k,kd->...d",
        coefficients,
        basis,
        optimize=True,
    )
    return vectors - nuisance_component


@dataclass(frozen=True)
class NuisanceOrthogonalContrast:
    """Immutable LPICS nuisance-orthogonal common-direction model.

    All effect arrays are in the white descriptor coordinates.  The first
    two axes of each alias audit array are ``[source, phase]``.  The direct
    loss effects are unit-normalized before their SVD so source magnitude
    cannot determine the nuisance span.  ``retention`` is
    ``||projected|| / ||raw||``.  ``leave_one_cell_out_cosine`` compares each
    source-phase vote to the consensus formed by the other 19 cells, avoiding
    self-inclusion.  Undefined diagnostics are zero and have explicit masks.
    """

    whitener: DescriptorWhitener
    source_order: tuple[Any, ...]
    source_counts: np.ndarray
    source_loss_effects: np.ndarray
    source_loss_norms: np.ndarray
    unit_source_loss_effects: np.ndarray
    nuisance_basis: np.ndarray
    nuisance_singular_values: np.ndarray
    nuisance_rank: int
    nuisance_rank_threshold: float
    raw_alias_effects: np.ndarray
    projected_alias_effects: np.ndarray
    unit_projected_alias_effects: np.ndarray
    magnitude_weighted_effect_mean: np.ndarray
    unit_effect_mean: np.ndarray
    raw_alias_norms: np.ndarray
    projected_alias_norms: np.ndarray
    retention: np.ndarray
    common_cosine: np.ndarray
    leave_one_cell_out_cosine: np.ndarray
    nuisance_orthogonality_error: np.ndarray
    raw_effect_valid: np.ndarray
    projected_effect_valid: np.ndarray
    leave_one_cell_out_valid: np.ndarray
    common_direction: np.ndarray
    common_effect_norm: float
    n_images: int
    n_phases: int
    expected_source_count: int
    effect_norm_tolerance: float

    def __post_init__(self) -> None:
        if not isinstance(self.whitener, DescriptorWhitener):
            raise TypeError("whitener must be a DescriptorWhitener")
        source_order = tuple(self.source_order)
        source_count = len(source_order)
        dimension = self.whitener.descriptor_dimension
        counts = _readonly_int_array(self.source_counts)
        source_effects = _readonly_float_array(self.source_loss_effects)
        source_norms = _readonly_float_array(self.source_loss_norms)
        unit_source_effects = _readonly_float_array(self.unit_source_loss_effects)
        basis = _readonly_float_array(self.nuisance_basis)
        singular_values = _readonly_float_array(self.nuisance_singular_values)
        raw_effects = _readonly_float_array(self.raw_alias_effects)
        projected_effects = _readonly_float_array(self.projected_alias_effects)
        unit_effects = _readonly_float_array(self.unit_projected_alias_effects)
        magnitude_mean = _readonly_float_array(self.magnitude_weighted_effect_mean)
        unit_mean = _readonly_float_array(self.unit_effect_mean)
        raw_norms = _readonly_float_array(self.raw_alias_norms)
        projected_norms = _readonly_float_array(self.projected_alias_norms)
        retention = _readonly_float_array(self.retention)
        common_cosine = _readonly_float_array(self.common_cosine)
        loo_cosine = _readonly_float_array(self.leave_one_cell_out_cosine)
        orthogonality = _readonly_float_array(self.nuisance_orthogonality_error)
        raw_valid = np.array(self.raw_effect_valid, dtype=bool, copy=True)
        projected_valid = np.array(
            self.projected_effect_valid,
            dtype=bool,
            copy=True,
        )
        loo_valid = np.array(
            self.leave_one_cell_out_valid,
            dtype=bool,
            copy=True,
        )
        common_direction = _readonly_float_array(self.common_direction)

        if source_count != self.expected_source_count:
            raise ValueError("source_order does not match expected_source_count")
        if counts.shape != (source_count,) or np.any(counts < 1):
            raise ValueError("source_counts must contain one positive count per source")
        if source_effects.shape != (source_count, dimension):
            raise ValueError("source_loss_effects has the wrong shape")
        if source_norms.shape != (source_count,):
            raise ValueError("source_loss_norms has the wrong shape")
        if unit_source_effects.shape != (source_count, dimension):
            raise ValueError("unit_source_loss_effects has the wrong shape")
        if basis.shape != (self.nuisance_rank, dimension):
            raise ValueError("nuisance_basis has the wrong shape")
        if singular_values.ndim != 1:
            raise ValueError("nuisance_singular_values must be one-dimensional")
        alias_shape = (source_count, self.n_phases, dimension)
        audit_shape = (source_count, self.n_phases)
        if (
            raw_effects.shape != alias_shape
            or projected_effects.shape != alias_shape
            or unit_effects.shape != alias_shape
        ):
            raise ValueError("alias effect arrays have the wrong shape")
        if magnitude_mean.shape != (dimension,) or unit_mean.shape != (dimension,):
            raise ValueError("common-effect audit means have the wrong shape")
        for name, values in (
            ("raw_alias_norms", raw_norms),
            ("projected_alias_norms", projected_norms),
            ("retention", retention),
            ("common_cosine", common_cosine),
            ("leave_one_cell_out_cosine", loo_cosine),
            ("nuisance_orthogonality_error", orthogonality),
        ):
            if values.shape != audit_shape:
                raise ValueError(f"{name} has the wrong source-by-phase shape")
        if (
            raw_valid.shape != audit_shape
            or projected_valid.shape != audit_shape
            or loo_valid.shape != audit_shape
        ):
            raise ValueError("effect validity masks have the wrong shape")
        if common_direction.shape != (dimension,):
            raise ValueError("common_direction has the wrong shape")
        arrays = (
            source_effects,
            source_norms,
            unit_source_effects,
            basis,
            singular_values,
            raw_effects,
            projected_effects,
            unit_effects,
            magnitude_mean,
            unit_mean,
            raw_norms,
            projected_norms,
            retention,
            common_cosine,
            loo_cosine,
            orthogonality,
            common_direction,
        )
        if not all(np.all(np.isfinite(values)) for values in arrays):
            raise ValueError("all NODC model arrays must be finite")
        if self.nuisance_rank < 0 or self.nuisance_rank > min(source_count, dimension):
            raise ValueError("nuisance_rank is outside its valid range")
        if self.nuisance_rank and not np.allclose(
            basis @ basis.T,
            np.eye(self.nuisance_rank),
            atol=1e-10,
            rtol=1e-10,
        ):
            raise ValueError("nuisance_basis rows must be orthonormal")
        if not np.isclose(np.linalg.norm(common_direction), 1.0, atol=1e-10):
            raise ValueError("common_direction must have unit norm")
        if self.n_images < 1 or self.n_phases != 4:
            raise ValueError("the fixed design requires n_images > 0 and four phases")
        if self.expected_source_count < 1:
            raise ValueError("expected_source_count must be positive")
        if self.nuisance_rank_threshold < 0.0:
            raise ValueError("nuisance_rank_threshold must be nonnegative")
        if self.effect_norm_tolerance <= 0.0:
            raise ValueError("effect_norm_tolerance must be positive")
        if not np.isfinite(self.common_effect_norm) or self.common_effect_norm <= 0.0:
            raise ValueError("common_effect_norm must be finite and positive")

        raw_valid.setflags(write=False)
        projected_valid.setflags(write=False)
        loo_valid.setflags(write=False)
        object.__setattr__(self, "source_order", source_order)
        object.__setattr__(self, "source_counts", counts)
        object.__setattr__(self, "source_loss_effects", source_effects)
        object.__setattr__(self, "source_loss_norms", source_norms)
        object.__setattr__(self, "unit_source_loss_effects", unit_source_effects)
        object.__setattr__(self, "nuisance_basis", basis)
        object.__setattr__(self, "nuisance_singular_values", singular_values)
        object.__setattr__(self, "raw_alias_effects", raw_effects)
        object.__setattr__(self, "projected_alias_effects", projected_effects)
        object.__setattr__(self, "unit_projected_alias_effects", unit_effects)
        object.__setattr__(self, "magnitude_weighted_effect_mean", magnitude_mean)
        object.__setattr__(self, "unit_effect_mean", unit_mean)
        object.__setattr__(self, "raw_alias_norms", raw_norms)
        object.__setattr__(self, "projected_alias_norms", projected_norms)
        object.__setattr__(self, "retention", retention)
        object.__setattr__(self, "common_cosine", common_cosine)
        object.__setattr__(self, "leave_one_cell_out_cosine", loo_cosine)
        object.__setattr__(self, "nuisance_orthogonality_error", orthogonality)
        object.__setattr__(self, "raw_effect_valid", raw_valid)
        object.__setattr__(self, "projected_effect_valid", projected_valid)
        object.__setattr__(self, "leave_one_cell_out_valid", loo_valid)
        object.__setattr__(self, "common_direction", common_direction)
        object.__setattr__(self, "common_effect_norm", float(self.common_effect_norm))

    @property
    def descriptor_dimension(self) -> int:
        """Return the fixed descriptor width accepted by the model."""

        return self.whitener.descriptor_dimension

    def project_whitened(self, whitened: np.ndarray) -> np.ndarray:
        """Remove the fitted source-dependent direct-loss nuisance span."""

        values = _validate_finite_descriptors(
            whitened,
            name="whitened",
            dimension=self.descriptor_dimension,
        )
        return project_away_span(values, self.nuisance_basis)

    def score_whitened(self, whitened: np.ndarray) -> np.ndarray:
        """Apply nuisance projection then the signed common-direction score."""

        values = _validate_finite_descriptors(
            whitened,
            name="whitened",
            dimension=self.descriptor_dimension,
        )
        projected = self.project_whitened(values)
        return np.einsum(
            "...d,d->...",
            projected,
            self.common_direction,
            optimize=True,
        )

    def score(self, passive_descriptors: np.ndarray) -> np.ndarray:
        """Score passive descriptors without applying any test-time transform.

        The score is linear after the fixed real-only white-coordinate map and
        therefore affine in the raw descriptor coordinates.
        """

        return self.score_whitened(self.whitener.transform(passive_descriptors))


def fit_nuisance_orthogonal_contrast(
    whitener: DescriptorWhitener,
    original_descriptors: np.ndarray,
    direct_descriptors: np.ndarray,
    reconstruction_descriptors: np.ndarray,
    source_labels: np.ndarray,
    *,
    expected_source_count: int,
    effect_norm_tolerance: float,
) -> NuisanceOrthogonalContrast:
    """Fit the fixed five-source, four-phase LPICS NODC construction.

    Parameters are matched by image: ``X`` and ``B`` have shape ``[n,d]``;
    ``R`` has shape ``[n,4,d]``.  ``whitener`` must already have been fitted
    on the disjoint ``scale_fit`` original-real role.
    Within each source, the direct-loss effect is ``mean(B-X)`` and every
    phase alias effect is ``mean(R_p-B)`` in the same white coordinates.

    Every source direct effect is unit-normalized before SVD.  The nuisance
    rank threshold is the standard floating-point matrix-rank threshold
    ``max(shape) * eps(float64) * largest_singular_value`` and is not a
    tunable experimental hyperparameter.

    Effects with singular value strictly greater than that threshold enter
    the nuisance span.  Each valid projected alias effect is unit-normalized,
    after which all source-by-phase cells are averaged with one fixed vote per
    cell, independent of source counts and effect magnitudes.  A zero effect
    contributes the zero vector without changing the denominator and remains
    visible in ``projected_effect_valid``.  The unnormalized projected mean is
    retained separately as ``magnitude_weighted_effect_mean`` for audit.  If
    the unit-direction mean is numerically zero, fitting fails instead of
    inventing an orientation.
    """

    if expected_source_count < 1:
        raise ValueError("expected_source_count must be positive")
    if effect_norm_tolerance <= 0.0:
        raise ValueError("effect_norm_tolerance must be positive")
    if not isinstance(whitener, DescriptorWhitener):
        raise TypeError("whitener must be a DescriptorWhitener")

    original = _validate_finite_descriptors(
        original_descriptors,
        name="original_descriptors",
    )
    direct = _validate_finite_descriptors(
        direct_descriptors,
        name="direct_descriptors",
        dimension=original.shape[-1],
    )
    reconstruction = _validate_finite_descriptors(
        reconstruction_descriptors,
        name="reconstruction_descriptors",
        dimension=original.shape[-1],
    )
    if original.ndim != 2 or direct.ndim != 2:
        raise ValueError("original and direct descriptors must have shape [n,d]")
    if reconstruction.ndim != 3 or reconstruction.shape[1] != 4:
        raise ValueError("reconstruction_descriptors must have shape [n,4,d]")
    if direct.shape != original.shape or reconstruction.shape[0] != original.shape[0]:
        raise ValueError("all descriptor arrays must contain the same images")
    n_images, dimension = original.shape
    if dimension != whitener.descriptor_dimension:
        raise ValueError("descriptor width does not match the frozen whitener")

    labels = np.asarray(source_labels)
    if labels.ndim != 1 or labels.shape[0] != n_images:
        raise ValueError("source_labels must have one label per image")
    source_order, inverse, source_counts = np.unique(
        labels,
        return_inverse=True,
        return_counts=True,
    )
    if source_order.size != expected_source_count:
        raise ValueError(
            "observed source count does not match expected_source_count"
        )

    white_original = whitener.transform(original)
    white_direct = whitener.transform(direct)
    white_reconstruction = whitener.transform(reconstruction)

    source_loss_effects = np.stack(
        [
            np.mean(white_direct[inverse == index] - white_original[inverse == index], axis=0)
            for index in range(source_order.size)
        ],
        axis=0,
    )
    source_loss_norms = np.linalg.norm(source_loss_effects, axis=-1)
    if np.any(source_loss_norms <= effect_norm_tolerance):
        raise DegenerateNODCError(
            "at least one source direct-loss effect is numerically undefined"
        )
    unit_source_loss_effects = source_loss_effects / source_loss_norms[:, None]
    _, singular_values, right_singular_vectors = np.linalg.svd(
        unit_source_loss_effects,
        full_matrices=False,
    )
    largest_singular_value = (
        float(singular_values[0]) if singular_values.size else 0.0
    )
    rank_threshold = (
        max(unit_source_loss_effects.shape)
        * np.finfo(np.float64).eps
        * largest_singular_value
    )
    nuisance_rank = int(np.sum(singular_values > rank_threshold))
    nuisance_basis = right_singular_vectors[:nuisance_rank]
    if nuisance_rank >= dimension:
        raise DegenerateNODCError(
            "source direct-loss nuisance span exhausts descriptor space"
        )

    raw_alias_effects = np.stack(
        [
            np.mean(
                white_reconstruction[inverse == index]
                - white_direct[inverse == index, None, :],
                axis=0,
            )
            for index in range(source_order.size)
        ],
        axis=0,
    )
    projected_alias_effects = project_away_span(
        raw_alias_effects,
        nuisance_basis,
    )
    raw_norms = np.linalg.norm(raw_alias_effects, axis=-1)
    projected_norms = np.linalg.norm(projected_alias_effects, axis=-1)
    if nuisance_rank:
        nuisance_dot = np.einsum(
            "spd,kd->spk",
            projected_alias_effects,
            nuisance_basis,
            optimize=True,
        )
        nuisance_orthogonality_error = np.max(
            np.abs(nuisance_dot),
            axis=-1,
        ) / np.maximum(projected_norms, effect_norm_tolerance)
    else:
        nuisance_orthogonality_error = np.zeros_like(projected_norms)
    raw_valid = raw_norms > effect_norm_tolerance
    projected_valid = projected_norms > effect_norm_tolerance
    retention = np.zeros_like(raw_norms)
    np.divide(
        projected_norms,
        raw_norms,
        out=retention,
        where=raw_valid,
    )

    unit_projected_alias_effects = np.zeros_like(projected_alias_effects)
    np.divide(
        projected_alias_effects,
        projected_norms[..., None],
        out=unit_projected_alias_effects,
        where=projected_valid[..., None],
    )
    magnitude_weighted_effect_mean = np.mean(
        projected_alias_effects,
        axis=(0, 1),
    )
    common_effect = np.mean(unit_projected_alias_effects, axis=(0, 1))
    common_effect_norm = float(np.linalg.norm(common_effect))
    if not np.isfinite(common_effect_norm) or common_effect_norm <= effect_norm_tolerance:
        raise DegenerateNODCError(
            "projected source-phase alias effects have no identifiable common mean"
        )
    common_direction = common_effect / common_effect_norm
    common_cosine = np.zeros_like(projected_norms)
    cosine_numerator = np.einsum(
        "spd,d->sp",
        projected_alias_effects,
        common_direction,
        optimize=True,
    )
    np.divide(
        cosine_numerator,
        projected_norms,
        out=common_cosine,
        where=projected_valid,
    )
    common_cosine = np.clip(common_cosine, -1.0, 1.0)

    flat_unit = unit_projected_alias_effects.reshape(-1, dimension)
    total_unit = np.sum(flat_unit, axis=0)
    loo_vectors = total_unit[None, :] - flat_unit
    loo_norms = np.linalg.norm(loo_vectors, axis=-1)
    loo_valid_flat = projected_valid.reshape(-1) & (
        loo_norms > effect_norm_tolerance
    )
    loo_cosine_flat = np.zeros(flat_unit.shape[0], dtype=np.float64)
    np.divide(
        np.einsum("nd,nd->n", flat_unit, loo_vectors, optimize=True),
        loo_norms,
        out=loo_cosine_flat,
        where=loo_valid_flat,
    )
    leave_one_cell_out_cosine = np.clip(
        loo_cosine_flat.reshape(projected_norms.shape),
        -1.0,
        1.0,
    )
    leave_one_cell_out_valid = loo_valid_flat.reshape(projected_norms.shape)

    return NuisanceOrthogonalContrast(
        whitener=whitener,
        source_order=tuple(source_order.tolist()),
        source_counts=source_counts,
        source_loss_effects=source_loss_effects,
        source_loss_norms=source_loss_norms,
        unit_source_loss_effects=unit_source_loss_effects,
        nuisance_basis=nuisance_basis,
        nuisance_singular_values=singular_values,
        nuisance_rank=nuisance_rank,
        nuisance_rank_threshold=rank_threshold,
        raw_alias_effects=raw_alias_effects,
        projected_alias_effects=projected_alias_effects,
        unit_projected_alias_effects=unit_projected_alias_effects,
        magnitude_weighted_effect_mean=magnitude_weighted_effect_mean,
        unit_effect_mean=common_effect,
        raw_alias_norms=raw_norms,
        projected_alias_norms=projected_norms,
        retention=retention,
        common_cosine=common_cosine,
        leave_one_cell_out_cosine=leave_one_cell_out_cosine,
        nuisance_orthogonality_error=nuisance_orthogonality_error,
        raw_effect_valid=raw_valid,
        projected_effect_valid=projected_valid,
        leave_one_cell_out_valid=leave_one_cell_out_valid,
        common_direction=common_direction,
        common_effect_norm=common_effect_norm,
        n_images=n_images,
        n_phases=4,
        expected_source_count=expected_source_count,
        effect_norm_tolerance=float(effect_norm_tolerance),
    )


def score_passive_descriptors(
    model: NuisanceOrthogonalContrast,
    passive_descriptors: np.ndarray,
) -> np.ndarray:
    """Functional wrapper around :meth:`NuisanceOrthogonalContrast.score`."""

    if not isinstance(model, NuisanceOrthogonalContrast):
        raise TypeError("model must be a NuisanceOrthogonalContrast")
    return model.score(passive_descriptors)


__all__ = [
    "DegenerateNODCError",
    "DescriptorWhitener",
    "NuisanceOrthogonalContrast",
    "fit_descriptor_whitener",
    "fit_nuisance_orthogonal_contrast",
    "project_away_span",
    "score_passive_descriptors",
]
