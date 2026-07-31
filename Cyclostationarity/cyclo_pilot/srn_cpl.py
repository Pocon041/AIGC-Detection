"""Data-agnostic Student-t range/null conditional primitives.

This module contains only the mathematical core needed to study conditional
range/null structure.  It does not load images, choose detector scores, or
touch an experimental split.  A 2x2 polyphase cell is represented in the
orthonormal Haar basis as

``z = (range, null_1, null_2, null_3)``.

The joint reference is a fixed-degrees-of-freedom multivariate Student-t
distribution.  Its location and scatter are estimated by the deterministic
Gaussian-scale-mixture EM updates.  Every scatter M-step is followed by
trace-preserving isotropic shrinkage and an explicitly audited numerical
eigenvalue floor.

Conditional evaluation is deliberately generic: the target coordinate and
the conditioning coordinates are explicit arguments.  In particular, the
three null baselines

``p(n_j)``, ``p(n_j | n_-j)``, and ``p(n_j | range, n_-j)``

remain distinct.  This prevents null/null dependence from being mistaken for
additional information supplied by the Haar range coordinate.  Conditional
parameters never read the target coordinate; the target is used only by the
separate NLL/PIT evaluation step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import gammaln, stdtr

from cyclo_pilot.lpics import haar_range_null, trace_preserving_shrinkage


RANGE_INDEX = 0
NULL_INDICES: tuple[int, int, int] = (1, 2, 3)
JOINT_DIMENSION = 4


@dataclass(frozen=True)
class StudentTEMAudit:
    """Numerical and convergence audit for a fixed-df Student-t EM fit."""

    converged: bool
    iterations: int
    sample_count: int
    log_likelihood_history: np.ndarray
    relative_change_history: np.ndarray
    monotonicity_violation_count: int
    scatter_eigenvalue_floor_count: int
    maximum_trace_shrinkage_relative_error: float
    total_eigenvalue_floor_trace_inflation: float
    maximum_eigenvalue_floor_relative_trace_inflation: float
    minimum_latent_weight: float
    maximum_latent_weight: float
    minimum_scatter_eigenvalue: float
    maximum_scatter_eigenvalue: float
    scatter_condition_number: float


@dataclass(frozen=True)
class FixedDfStudentTModel:
    """Four-dimensional Student-t location/scatter model.

    ``scatter`` is the Student-t *scale/scatter* matrix, not its covariance.
    For degrees of freedom greater than two the covariance is
    ``df / (df - 2) * scatter``.
    """

    location: np.ndarray
    scatter: np.ndarray
    degrees_of_freedom: float
    shrinkage: float
    scale_floor: float
    fit_audit: StudentTEMAudit | None = None


@dataclass(frozen=True)
class ScaleAudit:
    """Audit of an explicitly floored conditional/marginal scale field.

    No upper clipping is applied.  The recorded maxima therefore expose a
    runaway analytical scale instead of silently saturating it at a ceiling.
    """

    valid_count: int
    floor_count: int
    minimum_raw_scale: float
    maximum_raw_scale: float
    minimum_output_scale: float
    maximum_output_scale: float


@dataclass(frozen=True)
class PITAudit:
    """Audit of numerical CDF saturation without modifying the PIT values."""

    exact_zero_count: int
    exact_one_count: int
    near_zero_count: int
    near_one_count: int
    boundary_tolerance: float


@dataclass(frozen=True)
class UnivariateStudentTParameters:
    """Vectorized univariate Student-t parameters for one target coordinate."""

    location: np.ndarray
    raw_scale: np.ndarray
    scale: np.ndarray
    degrees_of_freedom: float
    valid: np.ndarray
    target_index: int
    conditioning_indices: tuple[int, ...]
    scale_audit: ScaleAudit


@dataclass(frozen=True)
class UnivariateStudentTStatistics:
    """Per-observation NLL and probability-integral-transform values."""

    parameters: UnivariateStudentTParameters
    nll: np.ndarray
    pit: np.ndarray
    pit_audit: PITAudit


@dataclass(frozen=True)
class NullStudentTField:
    """Three null-coordinate statistics stacked on the final array axis."""

    location: np.ndarray
    raw_scale: np.ndarray
    scale: np.ndarray
    degrees_of_freedom: np.ndarray
    nll: np.ndarray
    pit: np.ndarray
    valid: np.ndarray
    scale_floor_count_by_null: np.ndarray
    pit_exact_zero_count_by_null: np.ndarray
    pit_exact_one_count_by_null: np.ndarray
    pit_near_zero_count_by_null: np.ndarray
    pit_near_one_count_by_null: np.ndarray


@dataclass(frozen=True)
class NullBaselineStatistics:
    """Marginal, null-only, and full range/null conditional baselines."""

    marginal: NullStudentTField
    null_only: NullStudentTField
    full: NullStudentTField


def _readonly(
    values: np.ndarray | Sequence[float],
    *,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    output = np.array(values, dtype=dtype, copy=True)
    output.setflags(write=False)
    return output


def _validate_positive_integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _validate_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise TypeError(f"{name} must be a scalar")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_scale_floor(value: float, name: str) -> float:
    """Validate that a scale and its FP64 variance are representable."""

    floor = _validate_finite_scalar(value, name)
    if floor <= 0.0:
        raise ValueError(f"{name} must be positive")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        floor_variance = floor * floor
    if not np.isfinite(floor_variance) or floor_variance <= 0.0:
        raise ValueError(
            f"{name} squared must be finite and strictly positive in FP64"
        )
    return floor


def haar_range_null_joint(lifted: np.ndarray) -> np.ndarray:
    """Return ``[...,4]`` Haar coordinates in range-then-null order.

    The implementation intentionally reuses :func:`cyclo_pilot.lpics.
    haar_range_null`, which owns the project's orthonormal 2x2 Haar
    convention.  No second transform convention is introduced here.
    """

    range_coefficient, null_coefficients = haar_range_null(lifted)
    joint = np.concatenate(
        (range_coefficient[..., None], null_coefficients), axis=-1
    )
    if joint.shape[-1] != JOINT_DIMENSION:
        raise RuntimeError("unexpected Haar range/null joint dimension")
    return joint.astype(np.float64, copy=False)


def _regularize_scatter(
    raw_scatter: np.ndarray,
    *,
    shrinkage: float,
    scale_floor: float,
) -> tuple[np.ndarray, int, float, float, float]:
    """Apply trace shrinkage, then an audited eigenvalue floor."""

    raw = np.asarray(raw_scatter, dtype=np.float64)
    if raw.shape != (JOINT_DIMENSION, JOINT_DIMENSION):
        raise ValueError("raw_scatter must have shape [4,4]")
    raw = 0.5 * (raw + raw.T)
    if not np.all(np.isfinite(raw)):
        raise FloatingPointError("raw scatter contains non-finite values")
    shrunk = trace_preserving_shrinkage(raw, shrinkage)
    raw_trace = float(np.trace(raw))
    shrunk_trace = float(np.trace(shrunk))
    trace_relative_error = abs(shrunk_trace - raw_trace) / max(
        abs(raw_trace), np.finfo(np.float64).tiny
    )

    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    floor_variance = _validate_scale_floor(
        scale_floor, "scale_floor"
    ) ** 2
    floored = np.maximum(eigenvalues, floor_variance)
    floor_count = int(np.count_nonzero(eigenvalues < floor_variance))
    regularized = (eigenvectors * floored) @ eigenvectors.T
    regularized = 0.5 * (regularized + regularized.T)
    # Compute inflation in the eigenvalue domain.  Taking a trace after
    # reconstructing the matrix would contaminate a theoretically
    # nonnegative audit quantity with eigendecomposition roundoff.
    floor_trace_inflation = max(
        float(np.sum(floored - eigenvalues, dtype=np.float64)),
        0.0,
    )
    floor_relative_trace_inflation = floor_trace_inflation / max(
        abs(shrunk_trace), JOINT_DIMENSION * floor_variance
    )
    if not np.all(np.isfinite(regularized)):
        raise FloatingPointError("regularized scatter contains non-finite values")
    try:
        np.linalg.cholesky(regularized)
    except np.linalg.LinAlgError as error:
        raise FloatingPointError(
            "scatter is not positive definite after shrinkage and flooring"
        ) from error
    return (
        regularized,
        floor_count,
        trace_relative_error,
        floor_trace_inflation,
        floor_relative_trace_inflation,
    )


def _mahalanobis_squared(
    samples: np.ndarray,
    location: np.ndarray,
    scatter: np.ndarray,
) -> np.ndarray:
    centered = samples - location
    try:
        solved = np.linalg.solve(scatter, centered.T).T
    except np.linalg.LinAlgError as error:
        raise FloatingPointError("scatter solve failed") from error
    with np.errstate(over="raise", invalid="raise"):
        distance = np.einsum(
            "ni,ni->n", centered, solved, optimize=True
        )
    if not np.all(np.isfinite(distance)):
        raise FloatingPointError("Mahalanobis distance is non-finite")
    # A positive-definite quadratic form is nonnegative.  Only negative
    # floating-point roundoff is removed.
    return np.maximum(distance, 0.0)


def multivariate_student_t_log_likelihood(
    samples: np.ndarray,
    model: FixedDfStudentTModel,
) -> float:
    """Return the exact joint fixed-df Student-t log likelihood."""

    values = _validate_sample_matrix(samples, minimum_count=1)
    _validate_model(model)
    dimension = values.shape[1]
    degrees = float(model.degrees_of_freedom)
    sign, logdet = np.linalg.slogdet(model.scatter)
    if sign <= 0.0 or not np.isfinite(logdet):
        raise FloatingPointError("model scatter has invalid log determinant")
    distance = _mahalanobis_squared(values, model.location, model.scatter)
    constant = (
        gammaln((degrees + dimension) / 2.0)
        - gammaln(degrees / 2.0)
        - 0.5 * dimension * np.log(degrees * np.pi)
        - 0.5 * logdet
    )
    terms = constant - 0.5 * (degrees + dimension) * np.log1p(
        distance / degrees
    )
    result = float(np.sum(terms, dtype=np.float64))
    if not np.isfinite(result):
        raise FloatingPointError("Student-t log likelihood is non-finite")
    return result


def _validate_sample_matrix(
    samples: np.ndarray,
    *,
    minimum_count: int,
) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != JOINT_DIMENSION:
        raise ValueError("samples must have shape [n,4]")
    if values.shape[0] < minimum_count:
        raise ValueError(f"at least {minimum_count} joint samples are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must contain only finite values")
    return values


def _validate_fit_samples(samples: np.ndarray) -> np.ndarray:
    return _validate_sample_matrix(
        samples,
        minimum_count=JOINT_DIMENSION + 1,
    )


def fit_fixed_df_student_t(
    samples: np.ndarray,
    *,
    degrees_of_freedom: float,
    shrinkage: float,
    scale_floor: float,
    maximum_iterations: int,
    relative_tolerance: float,
    raise_on_nonconvergence: bool = True,
) -> FixedDfStudentTModel:
    r"""Fit a 4-D Student-t model by deterministic robust EM.

    With latent precision ``w_i``, the fixed-df Gaussian-scale-mixture
    updates are

    .. math::

       w_i = \frac{\nu + d}{\nu + \delta_i},\qquad
       \mu = \frac{\sum_i w_i z_i}{\sum_i w_i},\qquad
       \Sigma = \frac{1}{n}\sum_i w_i(z_i-\mu)(z_i-\mu)^T.

    Trace-preserving shrinkage and the explicit eigenvalue floor are applied
    to every scatter update.  Consequently the routine is a regularized EM
    procedure; raw likelihood monotonicity is audited rather than assumed.
    """

    values = _validate_fit_samples(samples)
    degrees = _validate_finite_scalar(degrees_of_freedom, "degrees_of_freedom")
    if degrees <= 0.0:
        raise ValueError("degrees_of_freedom must be positive")
    rho = _validate_finite_scalar(shrinkage, "shrinkage")
    if not 0.0 < rho <= 1.0:
        raise ValueError("shrinkage must lie in (0,1]")
    floor = _validate_scale_floor(scale_floor, "scale_floor")
    max_iterations = _validate_positive_integer(
        maximum_iterations, "maximum_iterations", 1
    )
    tolerance = _validate_finite_scalar(relative_tolerance, "relative_tolerance")
    if tolerance <= 0.0:
        raise ValueError("relative_tolerance must be positive")
    if not isinstance(raise_on_nonconvergence, (bool, np.bool_)):
        raise TypeError("raise_on_nonconvergence must be boolean")

    sample_count, dimension = values.shape
    location = np.median(values, axis=0).astype(np.float64)
    centered = values - location
    raw_scatter = centered.T @ centered / sample_count
    (
        scatter,
        floor_count,
        trace_error,
        floor_trace_inflation,
        floor_relative_trace_inflation,
    ) = _regularize_scatter(raw_scatter, shrinkage=rho, scale_floor=floor)
    total_floor_count = floor_count
    maximum_trace_error = trace_error
    total_floor_trace_inflation = floor_trace_inflation
    maximum_floor_relative_trace_inflation = floor_relative_trace_inflation

    initial_model = FixedDfStudentTModel(
        location=_readonly(location),
        scatter=_readonly(scatter),
        degrees_of_freedom=degrees,
        shrinkage=rho,
        scale_floor=floor,
    )
    log_likelihood_history = [
        multivariate_student_t_log_likelihood(values, initial_model)
    ]
    relative_change_history: list[float] = []
    minimum_weight = np.inf
    maximum_weight = -np.inf
    converged = False

    for _ in range(max_iterations):
        distance = _mahalanobis_squared(values, location, scatter)
        weights = (degrees + dimension) / (degrees + distance)
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise FloatingPointError("latent Student-t weights are invalid")
        minimum_weight = min(minimum_weight, float(np.min(weights)))
        maximum_weight = max(maximum_weight, float(np.max(weights)))

        weight_sum = float(np.sum(weights, dtype=np.float64))
        new_location = np.sum(
            weights[:, None] * values, axis=0, dtype=np.float64
        ) / weight_sum
        new_centered = values - new_location
        with np.errstate(over="raise", invalid="raise"):
            new_raw_scatter = (
                np.einsum(
                    "n,ni,nj->ij",
                    weights,
                    new_centered,
                    new_centered,
                    optimize=True,
                )
                / sample_count
            )
        (
            new_scatter,
            iteration_floor_count,
            iteration_trace_error,
            iteration_floor_trace_inflation,
            iteration_floor_relative_trace_inflation,
        ) = _regularize_scatter(
            new_raw_scatter,
            shrinkage=rho,
            scale_floor=floor,
        )
        total_floor_count += iteration_floor_count
        maximum_trace_error = max(maximum_trace_error, iteration_trace_error)
        total_floor_trace_inflation += iteration_floor_trace_inflation
        maximum_floor_relative_trace_inflation = max(
            maximum_floor_relative_trace_inflation,
            iteration_floor_relative_trace_inflation,
        )

        location_reference_scale = np.sqrt(
            max(float(np.trace(scatter)) / dimension, floor**2)
        )
        location_change = np.linalg.norm(new_location - location) / max(
            np.linalg.norm(location), location_reference_scale, floor
        )
        scatter_change = np.linalg.norm(new_scatter - scatter, ord="fro") / max(
            np.linalg.norm(scatter, ord="fro"), floor**2
        )
        relative_change = float(max(location_change, scatter_change))
        if not np.isfinite(relative_change):
            raise FloatingPointError("EM relative change is non-finite")
        relative_change_history.append(relative_change)
        location = new_location
        scatter = new_scatter

        iteration_model = FixedDfStudentTModel(
            location=_readonly(location),
            scatter=_readonly(scatter),
            degrees_of_freedom=degrees,
            shrinkage=rho,
            scale_floor=floor,
        )
        log_likelihood_history.append(
            multivariate_student_t_log_likelihood(values, iteration_model)
        )
        if relative_change <= tolerance:
            converged = True
            break

    likelihood_array = np.asarray(log_likelihood_history, dtype=np.float64)
    decreases = np.diff(likelihood_array)
    decrease_tolerance = 64.0 * np.finfo(np.float64).eps * np.maximum(
        1.0, np.abs(likelihood_array[:-1])
    )
    monotonicity_violations = int(
        np.count_nonzero(decreases < -decrease_tolerance)
    )
    eigenvalues = np.linalg.eigvalsh(scatter)
    audit = StudentTEMAudit(
        converged=converged,
        iterations=len(relative_change_history),
        sample_count=sample_count,
        log_likelihood_history=_readonly(likelihood_array),
        relative_change_history=_readonly(relative_change_history),
        monotonicity_violation_count=monotonicity_violations,
        scatter_eigenvalue_floor_count=total_floor_count,
        maximum_trace_shrinkage_relative_error=float(maximum_trace_error),
        total_eigenvalue_floor_trace_inflation=float(
            total_floor_trace_inflation
        ),
        maximum_eigenvalue_floor_relative_trace_inflation=float(
            maximum_floor_relative_trace_inflation
        ),
        minimum_latent_weight=float(minimum_weight),
        maximum_latent_weight=float(maximum_weight),
        minimum_scatter_eigenvalue=float(eigenvalues[0]),
        maximum_scatter_eigenvalue=float(eigenvalues[-1]),
        scatter_condition_number=float(eigenvalues[-1] / eigenvalues[0]),
    )
    model = FixedDfStudentTModel(
        location=_readonly(location),
        scatter=_readonly(scatter),
        degrees_of_freedom=degrees,
        shrinkage=rho,
        scale_floor=floor,
        fit_audit=audit,
    )
    _validate_model(model)
    if not converged and bool(raise_on_nonconvergence):
        raise RuntimeError(
            "fixed-df Student-t EM did not converge within maximum_iterations"
        )
    return model


def _validate_model(model: FixedDfStudentTModel) -> None:
    if not isinstance(model, FixedDfStudentTModel):
        raise TypeError("model must be a FixedDfStudentTModel")
    location = np.asarray(model.location)
    scatter = np.asarray(model.scatter)
    if location.shape != (JOINT_DIMENSION,):
        raise ValueError("model location must have shape [4]")
    if scatter.shape != (JOINT_DIMENSION, JOINT_DIMENSION):
        raise ValueError("model scatter must have shape [4,4]")
    if not np.all(np.isfinite(location)) or not np.all(np.isfinite(scatter)):
        raise ValueError("model parameters must be finite")
    if not np.allclose(scatter, scatter.T, rtol=1e-12, atol=1e-14):
        raise ValueError("model scatter must be symmetric")
    if np.any(np.linalg.eigvalsh(scatter) <= 0.0):
        raise ValueError("model scatter must be positive definite")
    degrees = _validate_finite_scalar(
        model.degrees_of_freedom, "model degrees_of_freedom"
    )
    if degrees <= 0.0:
        raise ValueError("model degrees_of_freedom must be positive")
    rho = _validate_finite_scalar(model.shrinkage, "model shrinkage")
    if not 0.0 < rho <= 1.0:
        raise ValueError("model shrinkage must lie in (0,1]")
    _validate_scale_floor(model.scale_floor, "model scale_floor")


def _validate_joint_field(
    joint: np.ndarray,
    valid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(joint, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != JOINT_DIMENSION:
        raise ValueError("joint must have a final range/null axis of length four")
    if np.prod(values.shape[:-1], dtype=np.int64) < 1:
        raise ValueError("joint must contain at least one observation")
    leading_shape = values.shape[:-1]
    if valid is None:
        mask = np.ones(leading_shape, dtype=bool)
    else:
        raw_mask = np.asarray(valid)
        if raw_mask.dtype.kind != "b":
            raise TypeError("valid must be a boolean array")
        if raw_mask.shape != leading_shape:
            raise ValueError("valid must match the joint leading dimensions")
        mask = raw_mask.astype(bool, copy=False)
    return values, mask


def _validate_coordinate_indices(
    target_index: int,
    conditioning_indices: Sequence[int],
) -> tuple[int, tuple[int, ...]]:
    target = _validate_positive_integer(target_index, "target_index", 0)
    if target >= JOINT_DIMENSION:
        raise ValueError("target_index must lie in [0,3]")
    if isinstance(conditioning_indices, (str, bytes)):
        raise TypeError("conditioning_indices must be an integer sequence")
    try:
        raw_indices = tuple(conditioning_indices)
    except TypeError as error:
        raise TypeError("conditioning_indices must be an integer sequence") from error
    indices: list[int] = []
    for raw in raw_indices:
        index = _validate_positive_integer(raw, "conditioning index", 0)
        if index >= JOINT_DIMENSION:
            raise ValueError("conditioning indices must lie in [0,3]")
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("conditioning_indices must be unique")
    if target in indices:
        raise ValueError("target_index cannot appear in conditioning_indices")
    return target, tuple(indices)


def conditional_univariate_parameters(
    model: FixedDfStudentTModel,
    joint: np.ndarray,
    *,
    target_index: int,
    conditioning_indices: Sequence[int],
    valid: np.ndarray | None = None,
) -> UnivariateStudentTParameters:
    r"""Return a univariate Student-t conditional without reading its target.

    If ``x`` contains ``p`` explicitly selected conditioning coordinates and
    ``y`` is the target, the conditional distribution is

    .. math::

       y\mid x \sim t_{\nu+p}\left(
       \mu_y+\Sigma_{yx}\Sigma_{xx}^{-1}(x-\mu_x),
       \sqrt{\frac{\nu+\delta_x}{\nu+p}
       (\Sigma_{yy}-\Sigma_{yx}\Sigma_{xx}^{-1}\Sigma_{xy})}
       \right).

    An empty ``conditioning_indices`` sequence gives the exact marginal.
    Non-finite target entries are allowed here because this function never
    reads them.  Valid conditioning entries must be finite.
    """

    _validate_model(model)
    values, mask = _validate_joint_field(joint, valid)
    target, conditioning = _validate_coordinate_indices(
        target_index, conditioning_indices
    )
    output_location = np.full(mask.shape, np.nan, dtype=np.float64)
    raw_scale = np.full(mask.shape, np.nan, dtype=np.float64)
    conditional_degrees = float(model.degrees_of_freedom + len(conditioning))

    if len(conditioning) == 0:
        output_location[mask] = float(model.location[target])
        marginal_variance = float(model.scatter[target, target])
        if marginal_variance <= 0.0 or not np.isfinite(marginal_variance):
            raise FloatingPointError("marginal Student-t scale is invalid")
        raw_scale[mask] = np.sqrt(marginal_variance)
    elif np.any(mask):
        conditioning_array = np.asarray(conditioning, dtype=np.int64)
        selected_context = values[..., conditioning_array][mask]
        if not np.all(np.isfinite(selected_context)):
            raise ValueError("valid conditioning coordinates must be finite")
        context_location = model.location[conditioning_array]
        context_scatter = model.scatter[
            np.ix_(conditioning_array, conditioning_array)
        ]
        cross_scatter = model.scatter[conditioning_array, target]
        try:
            regression = np.linalg.solve(context_scatter, cross_scatter)
        except np.linalg.LinAlgError as error:
            raise FloatingPointError("conditional context solve failed") from error
        schur = float(
            model.scatter[target, target] - cross_scatter @ regression
        )
        if not np.isfinite(schur) or schur <= 0.0:
            raise FloatingPointError(
                "conditional Schur complement is not strictly positive"
            )
        centered_context = selected_context - context_location
        output_location[mask] = (
            model.location[target] + centered_context @ regression
        )
        try:
            solved_context = np.linalg.solve(
                context_scatter, centered_context.T
            ).T
        except np.linalg.LinAlgError as error:
            raise FloatingPointError("conditional Mahalanobis solve failed") from error
        with np.errstate(over="raise", invalid="raise"):
            context_distance = np.einsum(
                "ni,ni->n",
                centered_context,
                solved_context,
                optimize=True,
            )
            distance_tolerance = 128.0 * np.finfo(np.float64).eps * max(
                1.0, float(np.max(np.abs(context_distance)))
            )
            if np.any(context_distance < -distance_tolerance):
                raise FloatingPointError(
                    "conditional context Mahalanobis distance is negative"
                )
            conditional_variance = (
                (model.degrees_of_freedom + np.maximum(context_distance, 0.0))
                / conditional_degrees
                * schur
            )
        if not np.all(np.isfinite(conditional_variance)) or np.any(
            conditional_variance < 0.0
        ):
            raise FloatingPointError("conditional Student-t variance is invalid")
        raw_scale[mask] = np.sqrt(conditional_variance)

    floored_scale = np.full(mask.shape, np.nan, dtype=np.float64)
    floored_scale[mask] = np.maximum(raw_scale[mask], model.scale_floor)
    if np.any(mask):
        selected_raw = raw_scale[mask]
        selected_output = floored_scale[mask]
        if not np.all(np.isfinite(selected_raw)) or not np.all(
            np.isfinite(selected_output)
        ):
            raise FloatingPointError("conditional scale is non-finite")
        scale_audit = ScaleAudit(
            valid_count=int(np.count_nonzero(mask)),
            floor_count=int(np.count_nonzero(selected_raw < model.scale_floor)),
            minimum_raw_scale=float(np.min(selected_raw)),
            maximum_raw_scale=float(np.max(selected_raw)),
            minimum_output_scale=float(np.min(selected_output)),
            maximum_output_scale=float(np.max(selected_output)),
        )
    else:
        scale_audit = ScaleAudit(
            valid_count=0,
            floor_count=0,
            minimum_raw_scale=np.nan,
            maximum_raw_scale=np.nan,
            minimum_output_scale=np.nan,
            maximum_output_scale=np.nan,
        )
    return UnivariateStudentTParameters(
        location=_readonly(output_location),
        raw_scale=_readonly(raw_scale),
        scale=_readonly(floored_scale),
        degrees_of_freedom=conditional_degrees,
        valid=_readonly(mask, dtype=bool),
        target_index=target,
        conditioning_indices=conditioning,
        scale_audit=scale_audit,
    )


def evaluate_univariate_student_t(
    target: np.ndarray,
    parameters: UnivariateStudentTParameters,
    *,
    pit_boundary_tolerance: float,
) -> UnivariateStudentTStatistics:
    """Evaluate vectorized Student-t NLL and CDF/PIT for fixed parameters.

    PIT values are never clipped.  Exact and near-boundary CDF saturation is
    counted in :class:`PITAudit` so numerical tail loss remains visible.
    """

    _validate_univariate_parameters(parameters)
    observations = np.asarray(target, dtype=np.float64)
    if observations.shape != parameters.location.shape:
        raise ValueError("target must match the conditional parameter shape")
    tolerance = _validate_finite_scalar(
        pit_boundary_tolerance, "pit_boundary_tolerance"
    )
    if not 0.0 < tolerance < 0.5:
        raise ValueError("pit_boundary_tolerance must lie in (0,0.5)")
    mask = np.asarray(parameters.valid, dtype=bool)
    if np.any(mask & ~np.isfinite(observations)):
        raise ValueError("valid target observations must be finite")
    nll = np.full(mask.shape, np.nan, dtype=np.float64)
    pit = np.full(mask.shape, np.nan, dtype=np.float64)
    if np.any(mask):
        degrees = float(parameters.degrees_of_freedom)
        scale = parameters.scale[mask]
        residual = observations[mask] - parameters.location[mask]
        # Evaluate log(1 + z^2 / df) in the log domain.  Directly squaring a
        # large but finite standardized residual would overflow long before
        # the Student-t NLL itself becomes unrepresentable.
        with np.errstate(divide="ignore", over="ignore", invalid="raise"):
            log_squared_ratio = (
                2.0 * (np.log(np.abs(residual)) - np.log(scale))
                - np.log(degrees)
            )
            log_tail = np.logaddexp(0.0, log_squared_ratio)
            standardized = residual / scale
            nll_values = (
                np.log(scale)
                + 0.5 * np.log(degrees * np.pi)
                + gammaln(degrees / 2.0)
                - gammaln((degrees + 1.0) / 2.0)
                + 0.5 * (degrees + 1.0) * log_tail
            )
        pit_values = stdtr(degrees, standardized)
        if not np.all(np.isfinite(nll_values)) or not np.all(
            np.isfinite(pit_values)
        ):
            raise FloatingPointError("Student-t NLL or PIT is non-finite")
        if np.any((pit_values < 0.0) | (pit_values > 1.0)):
            raise FloatingPointError("Student-t PIT lies outside [0,1]")
        nll[mask] = nll_values
        pit[mask] = pit_values
        pit_audit = PITAudit(
            exact_zero_count=int(np.count_nonzero(pit_values == 0.0)),
            exact_one_count=int(np.count_nonzero(pit_values == 1.0)),
            near_zero_count=int(np.count_nonzero(pit_values <= tolerance)),
            near_one_count=int(
                np.count_nonzero(pit_values >= 1.0 - tolerance)
            ),
            boundary_tolerance=tolerance,
        )
    else:
        pit_audit = PITAudit(
            exact_zero_count=0,
            exact_one_count=0,
            near_zero_count=0,
            near_one_count=0,
            boundary_tolerance=tolerance,
        )
    return UnivariateStudentTStatistics(
        parameters=parameters,
        nll=_readonly(nll),
        pit=_readonly(pit),
        pit_audit=pit_audit,
    )


def _validate_univariate_parameters(
    parameters: UnivariateStudentTParameters,
) -> None:
    """Fail closed on manually constructed univariate parameter objects."""

    if not isinstance(parameters, UnivariateStudentTParameters):
        raise TypeError("parameters must be UnivariateStudentTParameters")
    location = np.asarray(parameters.location)
    raw_scale = np.asarray(parameters.raw_scale)
    scale = np.asarray(parameters.scale)
    valid = np.asarray(parameters.valid)
    if location.shape != raw_scale.shape or location.shape != scale.shape:
        raise ValueError("univariate parameter arrays must have matching shapes")
    if valid.shape != location.shape or valid.dtype.kind != "b":
        raise ValueError("univariate valid mask has invalid shape or dtype")
    if np.any(valid & ~np.isfinite(location)):
        raise ValueError("valid univariate locations must be finite")
    if np.any(valid & (~np.isfinite(raw_scale) | (raw_scale < 0.0))):
        raise ValueError("valid raw scales must be finite and nonnegative")
    if np.any(valid & (~np.isfinite(scale) | (scale <= 0.0))):
        raise ValueError("valid output scales must be finite and positive")
    if np.any(valid & (scale < raw_scale)):
        raise ValueError("output scale cannot be below its raw scale")
    degrees = _validate_finite_scalar(
        parameters.degrees_of_freedom,
        "conditional degrees_of_freedom",
    )
    if degrees <= 0.0:
        raise ValueError("conditional degrees_of_freedom must be positive")
    target, conditioning = _validate_coordinate_indices(
        parameters.target_index,
        parameters.conditioning_indices,
    )
    if target != parameters.target_index or conditioning != tuple(
        parameters.conditioning_indices
    ):
        raise ValueError("univariate coordinate metadata are invalid")
    if not isinstance(parameters.scale_audit, ScaleAudit):
        raise TypeError("scale_audit must be a ScaleAudit")


def conditional_univariate_statistics(
    model: FixedDfStudentTModel,
    joint: np.ndarray,
    *,
    target_index: int,
    conditioning_indices: Sequence[int],
    valid: np.ndarray | None = None,
    pit_boundary_tolerance: float,
) -> UnivariateStudentTStatistics:
    """Compose leak-free conditional parameters with target NLL/PIT."""

    values, mask = _validate_joint_field(joint, valid)
    parameters = conditional_univariate_parameters(
        model,
        values,
        target_index=target_index,
        conditioning_indices=conditioning_indices,
        valid=mask,
    )
    return evaluate_univariate_student_t(
        values[..., parameters.target_index],
        parameters,
        pit_boundary_tolerance=pit_boundary_tolerance,
    )


def marginal_univariate_statistics(
    model: FixedDfStudentTModel,
    joint: np.ndarray,
    *,
    target_index: int,
    valid: np.ndarray | None = None,
    pit_boundary_tolerance: float,
) -> UnivariateStudentTStatistics:
    """Evaluate an unconditional univariate Student-t marginal baseline."""

    return conditional_univariate_statistics(
        model,
        joint,
        target_index=target_index,
        conditioning_indices=(),
        valid=valid,
        pit_boundary_tolerance=pit_boundary_tolerance,
    )


def _stack_null_statistics(
    statistics: Sequence[UnivariateStudentTStatistics],
) -> NullStudentTField:
    if len(statistics) != len(NULL_INDICES):
        raise ValueError("exactly three null statistics are required")
    return NullStudentTField(
        location=_readonly(
            np.stack([item.parameters.location for item in statistics], axis=-1)
        ),
        raw_scale=_readonly(
            np.stack([item.parameters.raw_scale for item in statistics], axis=-1)
        ),
        scale=_readonly(
            np.stack([item.parameters.scale for item in statistics], axis=-1)
        ),
        degrees_of_freedom=_readonly(
            [item.parameters.degrees_of_freedom for item in statistics]
        ),
        nll=_readonly(np.stack([item.nll for item in statistics], axis=-1)),
        pit=_readonly(np.stack([item.pit for item in statistics], axis=-1)),
        valid=_readonly(
            np.stack([item.parameters.valid for item in statistics], axis=-1),
            dtype=bool,
        ),
        scale_floor_count_by_null=_readonly(
            [item.parameters.scale_audit.floor_count for item in statistics],
            dtype=np.int64,
        ),
        pit_exact_zero_count_by_null=_readonly(
            [item.pit_audit.exact_zero_count for item in statistics],
            dtype=np.int64,
        ),
        pit_exact_one_count_by_null=_readonly(
            [item.pit_audit.exact_one_count for item in statistics],
            dtype=np.int64,
        ),
        pit_near_zero_count_by_null=_readonly(
            [item.pit_audit.near_zero_count for item in statistics],
            dtype=np.int64,
        ),
        pit_near_one_count_by_null=_readonly(
            [item.pit_audit.near_one_count for item in statistics],
            dtype=np.int64,
        ),
    )


def evaluate_null_baselines(
    model: FixedDfStudentTModel,
    joint: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    pit_boundary_tolerance: float,
) -> NullBaselineStatistics:
    """Evaluate all three pre-aggregation null likelihood baselines.

    No NLLs are summed and no detector score is produced.  For each null
    target, ``null_only`` conditions on the other two nulls, while ``full``
    additionally conditions on the range coordinate.

    All three factors are marginals/conditionals of the *same fitted 4-D
    model*.  Thus the null-only inference formula does not read the range
    observation being scored, but its fitted scatter may still reflect range
    values that participated in the joint EM weights.  An experiment seeking
    a separately optimized null-only capacity control must fit that control
    independently; this convenience function must not be presented as such a
    training-level ablation.
    """

    marginal_rows: list[UnivariateStudentTStatistics] = []
    null_only_rows: list[UnivariateStudentTStatistics] = []
    full_rows: list[UnivariateStudentTStatistics] = []
    for target in NULL_INDICES:
        other_nulls = tuple(index for index in NULL_INDICES if index != target)
        marginal_rows.append(
            marginal_univariate_statistics(
                model,
                joint,
                target_index=target,
                valid=valid,
                pit_boundary_tolerance=pit_boundary_tolerance,
            )
        )
        null_only_rows.append(
            conditional_univariate_statistics(
                model,
                joint,
                target_index=target,
                conditioning_indices=other_nulls,
                valid=valid,
                pit_boundary_tolerance=pit_boundary_tolerance,
            )
        )
        full_rows.append(
            conditional_univariate_statistics(
                model,
                joint,
                target_index=target,
                conditioning_indices=(RANGE_INDEX,) + other_nulls,
                valid=valid,
                pit_boundary_tolerance=pit_boundary_tolerance,
            )
        )
    return NullBaselineStatistics(
        marginal=_stack_null_statistics(marginal_rows),
        null_only=_stack_null_statistics(null_only_rows),
        full=_stack_null_statistics(full_rows),
    )


__all__ = [
    "FixedDfStudentTModel",
    "JOINT_DIMENSION",
    "NULL_INDICES",
    "NullBaselineStatistics",
    "NullStudentTField",
    "PITAudit",
    "RANGE_INDEX",
    "ScaleAudit",
    "StudentTEMAudit",
    "UnivariateStudentTParameters",
    "UnivariateStudentTStatistics",
    "conditional_univariate_parameters",
    "conditional_univariate_statistics",
    "evaluate_null_baselines",
    "evaluate_univariate_student_t",
    "fit_fixed_df_student_t",
    "haar_range_null_joint",
    "marginal_univariate_statistics",
    "multivariate_student_t_log_likelihood",
]
