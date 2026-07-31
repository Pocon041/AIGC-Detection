"""Paired linear contrast primitives for LPICS matched-alias surrogates.

This module is deliberately data agnostic.  It operates only on fixed-width
image descriptors and never loads images, datasets, labels, or detector
outputs.  The fitting convention is explicit: every ``image x phase`` cell
contributes exactly one matched-direct-term (``B``) negative and one
phase-specific reconstruction (``R_p``) positive.  Repeating ``B`` happens
only through :func:`expand_image_phase_pairs`, so the class weights cannot
silently depend on how a caller happened to stack its arrays.

The fitted direction is an equal-prior, pooled-covariance Fisher/LDA
direction.  Descriptor centering and scaling are part of the immutable model;
all numerical regularization constants must be supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class DegenerateContrastError(ValueError):
    """Raised when the requested paired Fisher contrast is not identifiable."""


def _readonly_float_array(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def expand_image_phase_pairs(
    baseline_descriptors: np.ndarray,
    phase_descriptors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand descriptors into equally weighted negative/positive pairs.

    Parameters
    ----------
    baseline_descriptors:
        Array of shape ``[n_images, n_descriptors]`` containing one direct
        control descriptor ``B`` per image.
    phase_descriptors:
        Array of shape ``[n_images, n_phases, n_descriptors]`` containing the
        matched phase reconstructions ``R_p``.

    Returns
    -------
    negative, positive:
        Read-only arrays of shape ``[n_images * n_phases, n_descriptors]`` in
        image-major, phase-minor order.  There is exactly one repeated ``B``
        row for every corresponding ``R_p`` row.

    Notes
    -----
    A pre-repeated three-dimensional baseline is intentionally rejected.  The
    restricted interface makes the repeated-baseline weighting auditable.
    """

    baseline = np.asarray(baseline_descriptors, dtype=np.float64)
    phases = np.asarray(phase_descriptors, dtype=np.float64)
    if baseline.ndim != 2:
        raise ValueError(
            "baseline_descriptors must have shape [n_images,n_descriptors]"
        )
    if phases.ndim != 3:
        raise ValueError(
            "phase_descriptors must have shape "
            "[n_images,n_phases,n_descriptors]"
        )
    n_images, n_descriptors = baseline.shape
    phase_images, n_phases, phase_descriptors_count = phases.shape
    if n_images < 1 or n_descriptors < 1 or n_phases < 1:
        raise ValueError("descriptor axes must all be non-empty")
    if phase_images != n_images:
        raise ValueError("baseline and phase descriptors must have the same images")
    if phase_descriptors_count != n_descriptors:
        raise ValueError(
            "baseline and phase descriptors must have the same fixed dimension"
        )
    if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(phases)):
        raise ValueError("all descriptors must be finite")

    negative = np.broadcast_to(
        baseline[:, None, :],
        (n_images, n_phases, n_descriptors),
    ).reshape(n_images * n_phases, n_descriptors)
    positive = phases.reshape(n_images * n_phases, n_descriptors)
    return _readonly_float_array(negative), _readonly_float_array(positive)


@dataclass(frozen=True)
class PairedFisherModel:
    """Immutable equal-prior Fisher model in standardized descriptor space.

    ``pooled_covariance`` is the regularized covariance actually inverted by
    the fit.  ``negative_mean`` and ``positive_mean`` are expressed after
    applying ``(x - center) / scale``.  The unit-norm ``direction`` and
    ``intercept`` define the affine score

    ``((x - center) / scale) @ direction + intercept``.
    """

    center: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    intercept: float
    pooled_covariance: np.ndarray
    negative_mean: np.ndarray
    positive_mean: np.ndarray
    n_images: int
    n_phases: int
    shrinkage: float
    ridge: float
    scale_floor: float
    degeneracy_tolerance: float

    def __post_init__(self) -> None:
        center = _readonly_float_array(self.center)
        scale = _readonly_float_array(self.scale)
        direction = _readonly_float_array(self.direction)
        covariance = _readonly_float_array(self.pooled_covariance)
        negative_mean = _readonly_float_array(self.negative_mean)
        positive_mean = _readonly_float_array(self.positive_mean)
        if center.ndim != 1 or center.size < 1:
            raise ValueError("center must be a non-empty vector")
        dimension = center.size
        for name, vector in (
            ("scale", scale),
            ("direction", direction),
            ("negative_mean", negative_mean),
            ("positive_mean", positive_mean),
        ):
            if vector.shape != (dimension,):
                raise ValueError(f"{name} must have the same dimension as center")
            if not np.all(np.isfinite(vector)):
                raise ValueError(f"{name} must be finite")
        if covariance.shape != (dimension, dimension):
            raise ValueError("pooled_covariance has the wrong square shape")
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(covariance)):
            raise ValueError("model arrays must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("scale must be strictly positive")
        if not np.isfinite(self.intercept):
            raise ValueError("intercept must be finite")
        if self.n_images < 1 or self.n_phases < 1:
            raise ValueError("n_images and n_phases must be positive")
        if not 0.0 <= self.shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        if self.ridge < 0.0 or self.scale_floor <= 0.0:
            raise ValueError("ridge must be nonnegative and scale_floor positive")
        if self.degeneracy_tolerance < 0.0:
            raise ValueError("degeneracy_tolerance must be nonnegative")
        if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-12):
            raise ValueError("pooled_covariance must be symmetric")
        if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
            raise ValueError("pooled_covariance must be positive definite")

        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "pooled_covariance", covariance)
        object.__setattr__(self, "negative_mean", negative_mean)
        object.__setattr__(self, "positive_mean", positive_mean)
        object.__setattr__(self, "intercept", float(self.intercept))

    @property
    def descriptor_dimension(self) -> int:
        """Return the fixed descriptor width accepted by this model."""

        return int(self.center.size)

    @property
    def n_pairs(self) -> int:
        """Return the explicit number of equally weighted image-phase pairs."""

        return int(self.n_images * self.n_phases)

    def score(self, descriptors: np.ndarray) -> np.ndarray:
        """Score descriptor vectors, with phase-like descriptors scoring high."""

        values = np.asarray(descriptors, dtype=np.float64)
        if values.ndim < 1 or values.shape[-1] != self.descriptor_dimension:
            raise ValueError(
                "descriptors must end in the model's fixed descriptor dimension"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("descriptors must be finite")
        standardized = (values - self.center) / self.scale
        return np.einsum(
            "...d,d->...",
            standardized,
            self.direction,
            optimize=True,
        ) + self.intercept


def fit_paired_fisher(
    baseline_descriptors: np.ndarray,
    phase_descriptors: np.ndarray,
    *,
    shrinkage: float,
    ridge: float,
    scale_floor: float,
    degeneracy_tolerance: float,
) -> PairedFisherModel:
    """Fit an equal-prior pooled-covariance direction from paired real data.

    All numerical choices are required keyword arguments.  The empirical
    pooled within-class covariance ``C`` is regularized as

    ``(1-rho) C + rho trace(C)/d I + ridge I``.

    The result is oriented so that the phase-specific class has the greater
    mean score.  Identical class centers or a non-positive-definite requested
    covariance are explicit failures rather than silently invented signals.
    """

    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must lie in [0, 1]")
    if ridge < 0.0:
        raise ValueError("ridge must be nonnegative")
    if scale_floor <= 0.0:
        raise ValueError("scale_floor must be positive")
    if degeneracy_tolerance < 0.0:
        raise ValueError("degeneracy_tolerance must be nonnegative")

    baseline = np.asarray(baseline_descriptors, dtype=np.float64)
    phases = np.asarray(phase_descriptors, dtype=np.float64)
    negative, positive = expand_image_phase_pairs(baseline, phases)
    n_pairs, dimension = negative.shape
    if n_pairs < 2:
        raise ValueError("at least two image-phase pairs are required")

    # Equal class mass follows directly from the explicit one-to-one rows.
    center = 0.5 * (
        np.mean(negative, axis=0) + np.mean(positive, axis=0)
    )
    combined_centered = np.concatenate(
        (negative - center, positive - center),
        axis=0,
    )
    empirical_scale = np.sqrt(np.mean(combined_centered**2, axis=0))
    scale = np.maximum(empirical_scale, scale_floor)
    standardized_negative = (negative - center) / scale
    standardized_positive = (positive - center) / scale
    negative_mean = np.mean(standardized_negative, axis=0)
    positive_mean = np.mean(standardized_positive, axis=0)
    mean_contrast = positive_mean - negative_mean
    if np.linalg.norm(mean_contrast) <= degeneracy_tolerance:
        raise DegenerateContrastError(
            "paired classes have indistinguishable standardized centers"
        )

    negative_residual = standardized_negative - negative_mean
    positive_residual = standardized_positive - positive_mean
    covariance = (
        negative_residual.T @ negative_residual
        + positive_residual.T @ positive_residual
    ) / float(2 * (n_pairs - 1))
    covariance = 0.5 * (covariance + covariance.T)
    isotropic_variance = float(np.trace(covariance)) / dimension
    regularized_covariance = (
        (1.0 - shrinkage) * covariance
        + shrinkage * isotropic_variance * np.eye(dimension, dtype=np.float64)
        + ridge * np.eye(dimension, dtype=np.float64)
    )
    regularized_covariance = 0.5 * (
        regularized_covariance + regularized_covariance.T
    )
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(regularized_covariance)))
    if minimum_eigenvalue <= 0.0:
        raise DegenerateContrastError(
            "regularized pooled covariance is not positive definite; "
            "the caller must choose non-degenerate shrinkage/ridge values"
        )

    raw_direction = np.linalg.solve(regularized_covariance, mean_contrast)
    direction_norm = float(np.linalg.norm(raw_direction))
    if not np.isfinite(direction_norm) or direction_norm <= degeneracy_tolerance:
        raise DegenerateContrastError("the Fisher direction is numerically degenerate")
    direction = raw_direction / direction_norm
    intercept = -0.5 * float((positive_mean + negative_mean) @ direction)

    return PairedFisherModel(
        center=center,
        scale=scale,
        direction=direction,
        intercept=intercept,
        pooled_covariance=regularized_covariance,
        negative_mean=negative_mean,
        positive_mean=positive_mean,
        n_images=int(baseline.shape[0]),
        n_phases=int(phases.shape[1]),
        shrinkage=float(shrinkage),
        ridge=float(ridge),
        scale_floor=float(scale_floor),
        degeneracy_tolerance=float(degeneracy_tolerance),
    )


def score_descriptors(
    model: PairedFisherModel,
    descriptors: np.ndarray,
) -> np.ndarray:
    """Functional wrapper around :meth:`PairedFisherModel.score`."""

    if not isinstance(model, PairedFisherModel):
        raise TypeError("model must be a PairedFisherModel")
    return model.score(descriptors)


def binary_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    positive_label: Any,
) -> float:
    """Compute binary ROC AUC by average ranks, assigning ties weight 0.5."""

    observed_labels = np.asarray(labels)
    observed_scores = np.asarray(scores, dtype=np.float64)
    if observed_labels.ndim != 1 or observed_scores.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if observed_labels.size < 1 or observed_labels.size != observed_scores.size:
        raise ValueError("labels and scores must have the same non-zero length")
    if not np.all(np.isfinite(observed_scores)):
        raise ValueError("scores must be finite")
    unique_labels = np.unique(observed_labels)
    if unique_labels.size != 2:
        raise ValueError("binary_auc requires exactly two observed classes")
    positive = observed_labels == positive_label
    n_positive = int(np.sum(positive))
    n_negative = int(observed_labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        raise ValueError("positive_label must identify one of the two classes")

    order = np.argsort(observed_scores, kind="mergesort")
    sorted_scores = observed_scores[order]
    ranks = np.empty(observed_scores.size, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        stop = start + 1
        while stop < sorted_scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        # Ranks are one-based; [start, stop) has mean rank
        # ((start + 1) + stop) / 2.
        ranks[order[start:stop]] = 0.5 * (start + stop + 1)
        start = stop

    rank_sum_positive = float(np.sum(ranks[positive]))
    mann_whitney = rank_sum_positive - n_positive * (n_positive + 1) / 2.0
    return float(mann_whitney / (n_positive * n_negative))


def paired_win_rate(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
) -> float:
    """Return the paired positive win fraction, with exact ties worth 0.5."""

    positive = np.asarray(positive_scores, dtype=np.float64)
    negative = np.asarray(negative_scores, dtype=np.float64)
    if positive.shape != negative.shape or positive.size < 1:
        raise ValueError("paired scores must have the same non-empty shape")
    if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
        raise ValueError("paired scores must be finite")
    wins = positive > negative
    ties = positive == negative
    return float(np.mean(wins.astype(np.float64) + 0.5 * ties.astype(np.float64)))


def fixed_higher_quantile(values: np.ndarray, *, quantile: float) -> float:
    """Return NumPy's deterministic scalar ``method='higher'`` quantile.

    For ``n`` sorted observations, this selects zero-based index
    ``ceil(quantile * (n - 1))``.  No interpolation or random tie breaking is
    performed.
    """

    observations = np.asarray(values, dtype=np.float64)
    if observations.ndim != 1 or observations.size < 1:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(observations)):
        raise ValueError("values must be finite")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    ordered = np.sort(observations)
    index = int(np.ceil(quantile * (ordered.size - 1)))
    return float(ordered[index])


__all__ = [
    "DegenerateContrastError",
    "PairedFisherModel",
    "binary_auc",
    "expand_image_phase_pairs",
    "fit_paired_fisher",
    "fixed_higher_quantile",
    "paired_win_rate",
    "score_descriptors",
]
