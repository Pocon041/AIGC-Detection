"""Pure numerical core for the CIMC-D0-v1.1 real-only pilot.

The module contains no path, image, fake-data, or Chameleon access.  It
implements the affine innovation calibration, frozen 19-dimensional feature,
within-source-whitened nuisance geometry, paired-delta mechanism rays,
real-only ray admission, cone GLRT, and full-refit LOSO orchestration required
by ``CIMC_D0_PROTOCOL_V1_1.md``.

Nine-band arrays use the frozen order
``j1_D, j1_H, j1_V, j2_D, ..., j3_V`` and all calculations use FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls
from sklearn.covariance import LedoitWolf


FloatArray = NDArray[np.float64]

BAND_NAMES: tuple[str, ...] = (
    "j1_D",
    "j1_H",
    "j1_V",
    "j2_D",
    "j2_H",
    "j2_V",
    "j3_D",
    "j3_H",
    "j3_V",
)
LEVEL_NAMES: tuple[str, ...] = ("j1", "j2", "j3")
ORIENTATION_NAMES: tuple[str, ...] = ("D", "H", "V")

SQUARE_CLIP = 16.0
CALIBRATION_FLOOR = 1e-8
MAD_CONSISTENCY = 1.4826
REFERENCE_CLIP = (-8.0, 8.0)
WHITENING_EIGENVALUE_FLOOR = 1e-8
LOCAL_MEAN_WINDOW = 16
LOCAL_QUANTILE = 0.90
LOCAL_LOG_FLOOR = 1e-8
TAIL_THRESHOLD = 2.5
CONTROL_SHIFTS_YX: tuple[tuple[int, int], ...] = (
    (-24, 0),
    (24, 0),
    (0, -24),
    (0, 24),
    (-24, -24),
    (-24, 24),
    (24, -24),
    (24, 24),
)

# Residual-space transforms are positive controls only.  These constants do
# not identify a deployable mechanism ray.
RESIDUAL_FIT_LOSS_STRENGTH = 0.35
RESIDUAL_GATE_LOSS_STRENGTH = 0.20

ROBUST_ENERGY_FEATURE_NAMES = tuple(f"R_{band}" for band in BAND_NAMES)
TAIL_FEATURE_NAMES = tuple(f"U_{level}" for level in LEVEL_NAMES)
LOCAL_FEATURE_NAMES = tuple(f"C_{level}" for level in LEVEL_NAMES)
COLOCATION_FEATURE_NAMES = ("K_j1_j2", "K_j2_j3")
ENTROPY_FEATURE_NAMES = ("H_slope", "H_curve")
FEATURE_NAMES: tuple[str, ...] = (
    ROBUST_ENERGY_FEATURE_NAMES
    + TAIL_FEATURE_NAMES
    + LOCAL_FEATURE_NAMES
    + COLOCATION_FEATURE_NAMES
    + ENTROPY_FEATURE_NAMES
)
FEATURE_DIMENSION = 19
ALLOWED_CANDIDATE_RAY_NAMES = frozenset(
    {"fine_detail_loss", "cross_scale_rotation"}
)

REQUIRED_LOSO_REFIT_COMPONENTS = frozenset(
    {
        "affine innovation calibration",
        "robust feature statistics",
        "within-source covariance",
        "source and benign nuisance span",
        "mechanism rays",
        "threshold",
    }
)


class InvalidFeatureError(ValueError):
    """Raised when a frozen feature is mathematically undefined."""


def _finite_float64(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _innovation_maps(values: ArrayLike, name: str) -> FloatArray:
    maps = _finite_float64(values, name)
    if maps.ndim < 3 or maps.shape[-3] != len(BAND_NAMES):
        raise ValueError(
            f"{name} must have shape (..., 9, height, width); got {maps.shape}"
        )
    if min(maps.shape[-2:]) < 1:
        raise ValueError(f"{name} must have non-empty spatial dimensions")
    return maps


def _single_innovation_image(values: ArrayLike, name: str) -> FloatArray:
    maps = _innovation_maps(values, name)
    if maps.ndim != 3:
        raise ValueError(f"{name} must have shape (9, height, width)")
    return maps


def _positive_scale_maps(values: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    scales = _innovation_maps(values, "calibrated_scales")
    if scales.shape != shape:
        raise ValueError(
            "calibrated_scales must match calibrated_innovations; "
            f"got {scales.shape} versus {shape}"
        )
    if np.any(scales <= 0.0):
        raise ValueError("calibrated_scales must be strictly positive")
    return scales


def _feature_matrix(values: ArrayLike, name: str) -> FloatArray:
    matrix = _finite_float64(values, name)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError(f"{name} must have shape (samples, coordinates)")
    return matrix


def _source_labels(sources: Sequence[object], count: int) -> NDArray[np.str_]:
    labels = np.asarray([str(value) for value in sources], dtype=np.str_)
    if labels.ndim != 1 or labels.size != count:
        raise ValueError(
            f"sources must contain one label per sample ({count}); "
            f"got shape {labels.shape}"
        )
    if np.any(labels == ""):
        raise ValueError("source labels must be non-empty")
    return labels


def _source_order(labels: NDArray[np.str_]) -> tuple[str, ...]:
    return tuple(sorted(str(value) for value in np.unique(labels)))


def _unit_vector(vector: ArrayLike, name: str, floor: float = 1e-14) -> FloatArray:
    value = _finite_float64(vector, name).reshape(-1)
    norm = float(np.linalg.norm(value))
    if norm <= floor:
        raise ValueError(f"{name} has zero or numerically negligible norm")
    return value / norm


def _orthonormal_row_span(
    row_vectors: ArrayLike, dimension: int, *, relative_tolerance: float | None = None
) -> FloatArray:
    rows = _finite_float64(row_vectors, "row_vectors")
    if rows.size == 0:
        return np.empty((dimension, 0), dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.ndim != 2 or rows.shape[1] != dimension:
        raise ValueError(f"row_vectors must have shape (vectors, {dimension})")
    _, singular_values, right_singular_vectors = np.linalg.svd(
        rows, full_matrices=False
    )
    if not singular_values.size or singular_values[0] == 0.0:
        return np.empty((dimension, 0), dtype=np.float64)
    tolerance = (
        max(rows.shape) * np.finfo(np.float64).eps * singular_values[0]
        if relative_tolerance is None
        else float(relative_tolerance) * singular_values[0]
    )
    rank = int(np.sum(singular_values > tolerance))
    return right_singular_vectors[:rank].T.copy()


def project_away_span(values: ArrayLike, basis: ArrayLike) -> FloatArray:
    """Orthogonally remove the column span of an orthonormal basis."""

    array = _finite_float64(values, "values")
    orthonormal = _finite_float64(basis, "basis")
    if orthonormal.ndim != 2 or array.shape[-1] != orthonormal.shape[0]:
        raise ValueError("basis must have shape (coordinates, rank) matching values")
    if orthonormal.shape[1] == 0:
        return array.copy()
    return array - (array @ orthonormal) @ orthonormal.T


def gaussian_clipped_square_expectation(clip: float = SQUARE_CLIP) -> float:
    """Return ``E[min(Z**2, clip)]`` analytically for standard Gaussian ``Z``."""

    clip = float(clip)
    if not math.isfinite(clip) or clip <= 0.0:
        raise ValueError("clip must be a finite positive scalar")
    a = math.sqrt(clip)
    phi = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    upper_tail = 0.5 * math.erfc(a / math.sqrt(2.0))
    return float(1.0 - 2.0 * a * phi + 2.0 * (clip - 1.0) * upper_tail)


def gaussian_two_sided_tail_probability(threshold: float) -> float:
    """Return ``P(abs(Z) >= threshold)`` for standard Gaussian ``Z``."""

    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be finite and non-negative")
    return float(math.erfc(threshold / math.sqrt(2.0)))


@dataclass(frozen=True)
class ResidualScaleCalibrator:
    """Gaussian-NLL-optimal nine-band affine correction from real residuals."""

    center: FloatArray
    scale: FloatArray
    source_order: tuple[str, ...]
    floor: float = CALIBRATION_FLOOR

    def __post_init__(self) -> None:
        center = _finite_float64(self.center, "center").reshape(-1)
        scale = _finite_float64(self.scale, "scale").reshape(-1)
        if center.shape != (len(BAND_NAMES),) or scale.shape != center.shape:
            raise ValueError("center and scale must each have shape (9,)")
        if np.any(scale <= 0.0):
            raise ValueError("all calibration scales must be positive")
        object.__setattr__(self, "center", center.copy())
        object.__setattr__(self, "scale", scale.copy())

    @classmethod
    def fit(
        cls,
        raw_innovations: ArrayLike,
        sources: Sequence[object],
        *,
        floor: float = CALIBRATION_FLOOR,
    ) -> "ResidualScaleCalibrator":
        q = _innovation_maps(raw_innovations, "raw_innovations")
        if q.ndim != 4:
            raise ValueError(
                "raw_innovations used for fitting must have shape "
                "(images, 9, height, width)"
            )
        labels = _source_labels(sources, q.shape[0])
        order = _source_order(labels)
        floor = float(floor)
        if not math.isfinite(floor) or floor <= 0.0:
            raise ValueError("floor must be finite and positive")

        source_means = np.empty((len(order), len(BAND_NAMES)), dtype=np.float64)
        for source_index, source in enumerate(order):
            selected = q[labels == source]
            source_means[source_index] = np.asarray(
                [np.mean(selected[:, band]) for band in range(len(BAND_NAMES))]
            )
        center = np.mean(source_means, axis=0)

        source_second_moments = np.empty_like(source_means)
        for source_index, source in enumerate(order):
            selected = q[labels == source]
            source_second_moments[source_index] = np.asarray(
                [
                    np.mean((selected[:, band] - center[band]) ** 2)
                    for band in range(len(BAND_NAMES))
                ]
            )
        scale = np.maximum(np.sqrt(np.mean(source_second_moments, axis=0)), floor)
        return cls(center=center, scale=scale, source_order=order, floor=floor)

    def _broadcast(self, maps: FloatArray, parameters: FloatArray) -> FloatArray:
        shape = (1,) * (maps.ndim - 3) + (len(BAND_NAMES), 1, 1)
        return parameters.reshape(shape)

    def transform(self, raw_innovations: ArrayLike) -> FloatArray:
        q = _innovation_maps(raw_innovations, "raw_innovations")
        return (q - self._broadcast(q, self.center)) / self._broadcast(q, self.scale)

    def corrected_mean_and_scale(
        self, predicted_mean: ArrayLike, predicted_scale: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        mean = _innovation_maps(predicted_mean, "predicted_mean")
        scale = _positive_scale_maps(predicted_scale, mean.shape)
        corrected_mean = mean + self._broadcast(mean, self.center) * scale
        corrected_scale = self._broadcast(scale, self.scale) * scale
        return corrected_mean, corrected_scale

    def calibrated_minus_raw_nll(self, raw_innovations: ArrayLike) -> FloatArray:
        """Per-coefficient ``0.5*(z**2-q**2)+log(a_b)``."""

        q = _innovation_maps(raw_innovations, "raw_innovations")
        z = self.transform(q)
        return 0.5 * (z * z - q * q) + np.log(self._broadcast(q, self.scale))


def valid_moving_mean(values: ArrayLike, window: int = LOCAL_MEAN_WINDOW) -> FloatArray:
    """Stride-one valid 2-D moving mean without padding or circular wrap."""

    array = _finite_float64(values, "values")
    if array.ndim != 2:
        raise ValueError("values must be a two-dimensional map")
    if not isinstance(window, (int, np.integer)) or int(window) < 1:
        raise ValueError("window must be a positive integer")
    window = int(window)
    if array.shape[0] < window or array.shape[1] < window:
        raise ValueError(
            f"values shape {array.shape} is smaller than {window}x{window}"
        )
    # An integral image gives the exact valid support in O(HW); the leading
    # zero row/column is an algebraic accumulator, not padded image data.
    integral = np.pad(
        np.cumsum(np.cumsum(array, axis=0), axis=1),
        ((1, 0), (1, 0)),
        mode="constant",
    )
    sums = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    return np.asarray(sums / float(window * window), dtype=np.float64)


def _correlation(first: FloatArray, second: FloatArray) -> float:
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("correlation maps must be two-dimensional and equal-sized")

    # A mathematically constant valid-window map can acquire O(eps * HW)
    # variation from cumulative sums and the following logarithm.  Treating
    # that round-off pattern as signal produces arbitrary correlations.  The
    # scale-relative tolerance declares only numerically unresolvable maps
    # invalid and remains invariant to multiplying a map by a finite scalar.
    def numerically_constant(values: FloatArray) -> bool:
        magnitude = max(
            float(np.max(np.abs(values))), np.finfo(np.float64).tiny
        )
        tolerance = (
            64.0
            * np.finfo(np.float64).eps
            * max(values.shape)
            * magnitude
        )
        return float(np.ptp(values)) <= tolerance

    if numerically_constant(first) or numerically_constant(second):
        raise InvalidFeatureError(
            "undefined correlation: zero valid-support variance"
        )
    x = first - float(np.mean(first))
    y = second - float(np.mean(second))
    x_energy = float(np.mean(x * x))
    y_energy = float(np.mean(y * y))
    denominator = math.sqrt(max(x_energy * y_energy, 0.0))
    if denominator <= np.finfo(np.float64).tiny:
        raise InvalidFeatureError("undefined correlation: zero valid-support variance")
    result = float(np.mean(x * y) / denominator)
    if not math.isfinite(result):
        raise InvalidFeatureError("undefined correlation: non-finite result")
    return result


def matched_valid_correlations(
    first: ArrayLike, second: ArrayLike, shift_yx: Sequence[int]
) -> tuple[float, float]:
    """Return aligned and shifted correlations on the identical valid support."""

    x = _finite_float64(first, "first")
    y = _finite_float64(second, "second")
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("first and second must be equal-sized two-dimensional maps")
    if len(shift_yx) != 2:
        raise ValueError("shift_yx must contain (y, x)")
    dy, dx = int(shift_yx[0]), int(shift_yx[1])
    if dy == 0 and dx == 0:
        raise ValueError("control shifts must be nonzero")
    height, width = x.shape
    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError(f"shift {(dy, dx)} has no valid overlap for shape {x.shape}")

    base_y = slice(max(0, -dy), min(height, height - dy))
    shifted_y = slice(max(0, dy), min(height, height + dy))
    base_x = slice(max(0, -dx), min(width, width - dx))
    shifted_x = slice(max(0, dx), min(width, width + dx))
    x_valid = x[base_y, base_x]
    y_aligned = y[base_y, base_x]
    y_shifted = y[shifted_y, shifted_x]
    if x_valid.shape != y_shifted.shape or x_valid.size < 2:
        raise ValueError("control shift produced an invalid overlap")
    return _correlation(x_valid, y_aligned), _correlation(x_valid, y_shifted)


def cross_scale_colocation_coordinates(
    log_local_energies: ArrayLike,
    *,
    control_shifts_yx: Sequence[Sequence[int]] = CONTROL_SHIFTS_YX,
) -> FloatArray:
    """Return the two phase-robust adjacent-scale co-location coordinates."""

    energies = _single_innovation_image(log_local_energies, "log_local_energies")
    shifts = tuple(tuple(shift) for shift in control_shifts_yx)
    if len(shifts) != 8 or any(len(shift) != 2 for shift in shifts):
        raise ValueError("control_shifts_yx must contain exactly eight (y, x) shifts")
    coordinates: list[float] = []
    for first_level, second_level in ((0, 1), (1, 2)):
        orientation_excesses: list[float] = []
        for orientation in range(len(ORIENTATION_NAMES)):
            first = energies[3 * first_level + orientation]
            second = energies[3 * second_level + orientation]
            matched_differences = []
            for shift in shifts:
                aligned, shifted = matched_valid_correlations(first, second, shift)
                matched_differences.append(aligned - shifted)
            orientation_excesses.append(float(np.median(matched_differences)))
        coordinates.append(float(np.median(orientation_excesses)))
    return np.asarray(coordinates, dtype=np.float64)


def extract_cimc_features(
    calibrated_innovations: ArrayLike,
    calibrated_scales: ArrayLike,
) -> FloatArray:
    """Extract the frozen 19D feature from calibrated residual and scale maps."""

    z = _single_innovation_image(calibrated_innovations, "calibrated_innovations")
    scales = _positive_scale_maps(calibrated_scales, z.shape)
    clipped_square = np.minimum(z * z, SQUARE_CLIP)
    null_second_moment = gaussian_clipped_square_expectation(SQUARE_CLIP)

    robust_energy = 0.5 * (
        np.mean(clipped_square, axis=(1, 2)) - null_second_moment
    )
    null_tail = gaussian_two_sided_tail_probability(TAIL_THRESHOLD)
    tail_by_band = np.mean(np.abs(z) >= TAIL_THRESHOLD, axis=(1, 2)) - null_tail
    scale_tail = np.asarray(
        [np.mean(tail_by_band[3 * level : 3 * (level + 1)]) for level in range(3)]
    )

    local_energies = np.stack(
        [valid_moving_mean(clipped_square[band]) for band in range(9)], axis=0
    )
    log_local = np.log(LOCAL_LOG_FLOOR + local_energies)
    band_concentrations = np.asarray(
        [
            np.quantile(log_local[band], LOCAL_QUANTILE, method="linear")
            - np.quantile(log_local[band], 0.50, method="linear")
            for band in range(9)
        ]
    )
    scale_concentration = np.asarray(
        [
            np.median(band_concentrations[3 * level : 3 * (level + 1)])
            for level in range(3)
        ]
    )
    colocation = cross_scale_colocation_coordinates(log_local)

    mean_log_scale_by_band = np.mean(np.log(scales), axis=(1, 2))
    h = np.asarray(
        [
            np.mean(mean_log_scale_by_band[3 * level : 3 * (level + 1)])
            for level in range(3)
        ]
    )
    entropy_scale_law = np.asarray(((h[0] - h[2]) / 2.0, h[0] - 2.0 * h[1] + h[2]))

    result = np.concatenate(
        (robust_energy, scale_tail, scale_concentration, colocation, entropy_scale_law)
    ).astype(np.float64, copy=False)
    if result.shape != (FEATURE_DIMENSION,):
        raise RuntimeError(f"internal feature dimension error: got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise InvalidFeatureError("CIMC feature extraction produced a non-finite value")
    return result


def extract_cimc_feature_batch(
    calibrated_innovations: ArrayLike, calibrated_scales: ArrayLike
) -> FloatArray:
    """Extract 19D features for arrays shaped ``(images, 9, H, W)``."""

    z = _innovation_maps(calibrated_innovations, "calibrated_innovations")
    scales = _positive_scale_maps(calibrated_scales, z.shape)
    if z.ndim != 4:
        raise ValueError("batch inputs must have shape (images, 9, H, W)")
    return np.stack(
        [extract_cimc_features(z[index], scales[index]) for index in range(z.shape[0])]
    )


def residual_positive_control_loss(
    calibrated_innovations: ArrayLike, strength: float
) -> FloatArray:
    """Residual-space loss positive control; never a deployable mechanism ray."""

    values = _innovation_maps(calibrated_innovations, "calibrated_innovations")
    strength = float(strength)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("loss strength must lie in [0, 1]")
    factors = (1.0 - strength, 1.0 - strength / 2.0, 1.0)
    result = values.copy()
    for level, factor in enumerate(factors):
        result[..., 3 * level : 3 * (level + 1), :, :] *= factor
    return result


def residual_positive_control_excess(
    calibrated_innovations: ArrayLike, strength: float
) -> FloatArray:
    """Residual-space excess sign control; never admitted as a cone ray."""

    values = _innovation_maps(calibrated_innovations, "calibrated_innovations")
    strength = float(strength)
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError("excess strength must be finite and non-negative")
    factors = (1.0 + strength, 1.0 + strength / 2.0, 1.0)
    result = values.copy()
    for level, factor in enumerate(factors):
        result[..., 3 * level : 3 * (level + 1), :, :] *= factor
    return result


@dataclass(frozen=True)
class ReferenceGeometry:
    """Robust -> within-source whiten -> source/benign project geometry."""

    coordinate_center: FloatArray
    coordinate_scale: FloatArray
    clip_low: float
    clip_high: float
    source_order: tuple[str, ...]
    standardized_source_centers: FloatArray
    within_source_covariance: FloatArray
    within_source_eigenvalues: FloatArray
    whitener: FloatArray
    whitened_source_centers: FloatArray
    pooled_whitened_center: FloatArray
    source_nuisance_basis: FloatArray
    benign_direction_names: tuple[str, ...]
    whitened_benign_directions: FloatArray
    benign_nuisance_basis: FloatArray
    nuisance_basis: FloatArray
    eigenvalue_floor: float

    @classmethod
    def fit(
        cls,
        reference_features: ArrayLike,
        sources: Sequence[object],
        *,
        benign_variants: Mapping[str, ArrayLike] | None = None,
        mad_floor: float = CALIBRATION_FLOOR,
        coordinate_clip: tuple[float, float] = REFERENCE_CLIP,
        eigenvalue_floor: float = WHITENING_EIGENVALUE_FLOOR,
    ) -> "ReferenceGeometry":
        features = _feature_matrix(reference_features, "reference_features")
        if features.shape[0] < 2:
            raise ValueError("at least two reference samples are required")
        labels = _source_labels(sources, features.shape[0])
        order = _source_order(labels)
        if len(order) < 2:
            raise ValueError("at least two real sources are required")
        counts = [int(np.sum(labels == source)) for source in order]
        if len(set(counts)) != 1:
            raise ValueError(
                "reference_fit must be source balanced; got "
                f"{dict(zip(order, counts))}"
            )
        low, high = map(float, coordinate_clip)
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("coordinate_clip must be a finite increasing pair")
        if mad_floor <= 0.0 or eigenvalue_floor <= 0.0:
            raise ValueError("MAD and eigenvalue floors must be positive")

        center = np.median(features, axis=0)
        mad = np.median(np.abs(features - center[None, :]), axis=0)
        scale = np.maximum(MAD_CONSISTENCY * mad, float(mad_floor))

        def standardize(values: ArrayLike, name: str) -> FloatArray:
            matrix = _feature_matrix(values, name)
            if matrix.shape != features.shape:
                raise ValueError(f"{name} must match reference_features shape")
            return np.clip((matrix - center) / scale, low, high)

        standardized = standardize(features, "reference_features")
        standardized_source_centers = np.stack(
            [np.mean(standardized[labels == source], axis=0) for source in order]
        )
        within_source = standardized.copy()
        for source_index, source in enumerate(order):
            within_source[labels == source] -= standardized_source_centers[source_index]
        estimator = LedoitWolf(assume_centered=True).fit(within_source)
        covariance = np.asarray(estimator.covariance_, dtype=np.float64)
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        floored = np.maximum(eigenvalues, float(eigenvalue_floor))
        whitener = (eigenvectors * (1.0 / np.sqrt(floored))[None, :]) @ eigenvectors.T

        whitened = standardized @ whitener
        whitened_source_centers = np.stack(
            [np.mean(whitened[labels == source], axis=0) for source in order]
        )
        # Equal-source pooling is explicit even though the registered split is
        # balanced.  This is the common null location that must be removed at
        # deployment; source contrasts alone only remove between-source drift.
        pooled_whitened_center = np.mean(whitened_source_centers, axis=0)
        source_contrasts = (
            whitened_source_centers - pooled_whitened_center[None, :]
        )
        source_basis = _orthonormal_row_span(source_contrasts, features.shape[1])

        benign_names = tuple(sorted(benign_variants or {}))
        benign_directions: list[FloatArray] = []
        for name in benign_names:
            variant_standardized = standardize(
                benign_variants[name], f"benign_variants[{name!r}]"
            )
            paired_delta = variant_standardized - standardized
            source_medians = np.stack(
                [np.median(paired_delta[labels == source], axis=0) for source in order]
            )
            whitened_source_directions = source_medians @ whitener
            unit_source_directions = np.stack(
                [
                    _unit_vector(direction, f"benign {name!r} source {source!r}")
                    for source, direction in zip(order, whitened_source_directions)
                ]
            )
            benign_directions.append(
                _unit_vector(
                    np.mean(unit_source_directions, axis=0),
                    f"source-balanced benign direction {name!r}",
                )
            )
        benign_array = (
            np.stack(benign_directions)
            if benign_directions
            else np.empty((0, features.shape[1]), dtype=np.float64)
        )
        benign_basis = _orthonormal_row_span(benign_array, features.shape[1])
        nuisance_rows = np.concatenate((source_contrasts, benign_array), axis=0)
        nuisance_basis = _orthonormal_row_span(nuisance_rows, features.shape[1])

        return cls(
            coordinate_center=np.asarray(center, dtype=np.float64),
            coordinate_scale=np.asarray(scale, dtype=np.float64),
            clip_low=low,
            clip_high=high,
            source_order=order,
            standardized_source_centers=standardized_source_centers,
            within_source_covariance=covariance,
            within_source_eigenvalues=np.asarray(eigenvalues, dtype=np.float64),
            whitener=np.asarray(whitener, dtype=np.float64),
            whitened_source_centers=whitened_source_centers,
            pooled_whitened_center=np.asarray(
                pooled_whitened_center, dtype=np.float64
            ),
            source_nuisance_basis=source_basis,
            benign_direction_names=benign_names,
            whitened_benign_directions=benign_array,
            benign_nuisance_basis=benign_basis,
            nuisance_basis=nuisance_basis,
            eigenvalue_floor=float(eigenvalue_floor),
        )

    @property
    def dimension(self) -> int:
        return int(self.coordinate_center.size)

    @property
    def source_nuisance_rank(self) -> int:
        return int(self.source_nuisance_basis.shape[1])

    @property
    def benign_nuisance_rank(self) -> int:
        return int(self.benign_nuisance_basis.shape[1])

    @property
    def nuisance_rank(self) -> int:
        return int(self.nuisance_basis.shape[1])

    def robust_standardize(self, features: ArrayLike) -> FloatArray:
        values = _finite_float64(features, "features")
        if values.shape[-1] != self.dimension:
            raise ValueError(f"features must have final dimension {self.dimension}")
        return np.clip(
            (values - self.coordinate_center) / self.coordinate_scale,
            self.clip_low,
            self.clip_high,
        )

    def whiten_standardized(self, standardized: ArrayLike) -> FloatArray:
        values = _finite_float64(standardized, "standardized")
        if values.shape[-1] != self.dimension:
            raise ValueError(f"standardized must have final dimension {self.dimension}")
        return values @ self.whitener

    def project_whitened(self, whitened: ArrayLike) -> FloatArray:
        return project_away_span(whitened, self.nuisance_basis)

    def transform(self, features: ArrayLike) -> FloatArray:
        """Deploy centered ``P(W robust_standardize(features) - mu_0)``."""

        whitened = self.whiten_standardized(self.robust_standardize(features))
        return self.project_whitened(whitened - self.pooled_whitened_center)

    def standardized_paired_delta(
        self, original_features: ArrayLike, intervened_features: ArrayLike
    ) -> FloatArray:
        original = self.robust_standardize(original_features)
        intervened = self.robust_standardize(intervened_features)
        if original.shape != intervened.shape:
            raise ValueError("paired original and intervened features must match")
        return intervened - original


def pairwise_cosines(vectors: Mapping[str, ArrayLike]) -> dict[str, float]:
    names = tuple(sorted(vectors))
    normalized = {
        name: _unit_vector(vectors[name], f"vectors[{name!r}]") for name in names
    }
    result: dict[str, float] = {}
    for first_index, first in enumerate(names):
        for second in names[first_index + 1 :]:
            result[f"{first}__{second}"] = float(
                np.dot(normalized[first], normalized[second])
            )
    return result


def direction_cosine(first: ArrayLike, second: ArrayLike) -> float:
    """Cosine used for the non-selective fine-loss/excess sign sanity audit."""

    return float(
        np.dot(
            _unit_vector(first, "first direction"),
            _unit_vector(second, "second direction"),
        )
    )


@dataclass(frozen=True)
class SourceBalancedRay:
    """A paired real mechanism direction and its nuisance/stability audit."""

    direction: FloatArray
    pre_projection_direction: FloatArray
    source_order: tuple[str, ...]
    source_standardized_median_deltas: FloatArray
    source_projected_unit_directions: FloatArray
    pairwise_source_cosines: Mapping[str, float]
    minimum_pairwise_source_cosine: float
    retained_norm_fraction: float
    squared_benign_nuisance_projection: float


def fit_source_balanced_ray(
    original_features: ArrayLike,
    intervened_features: ArrayLike,
    sources: Sequence[object],
    geometry: ReferenceGeometry,
) -> SourceBalancedRay:
    """Accept paired feature arrays from a detector-independent intervention.

    This function intentionally knows nothing about how the intervention was
    generated.  The runner must rerun SWT/V4 and pass the resulting paired 19D
    features.  Residual-space controls must not be supplied as candidate rays.
    """

    original = _feature_matrix(original_features, "original_features")
    intervened = _feature_matrix(intervened_features, "intervened_features")
    if original.shape != intervened.shape or original.shape[1] != geometry.dimension:
        raise ValueError("paired feature matrices must match the reference dimension")
    labels = _source_labels(sources, original.shape[0])
    order = _source_order(labels)
    standardized_delta = geometry.standardized_paired_delta(original, intervened)
    source_medians = np.stack(
        [np.median(standardized_delta[labels == source], axis=0) for source in order]
    )
    whitened_source = geometry.whiten_standardized(source_medians)
    pre_source_units = np.stack(
        [
            _unit_vector(direction, f"pre-projection source direction {source!r}")
            for source, direction in zip(order, whitened_source)
        ]
    )
    pre_consensus = _unit_vector(
        np.mean(pre_source_units, axis=0), "pre-projection source-balanced direction"
    )
    retained = float(np.linalg.norm(geometry.project_whitened(pre_consensus)))
    benign_projection = float(
        np.sum((pre_consensus @ geometry.benign_nuisance_basis) ** 2)
        if geometry.benign_nuisance_rank
        else 0.0
    )

    projected_source = geometry.project_whitened(whitened_source)
    projected_source_units = np.stack(
        [
            _unit_vector(direction, f"projected source direction {source!r}")
            for source, direction in zip(order, projected_source)
        ]
    )
    consensus = _unit_vector(
        np.mean(projected_source_units, axis=0),
        "projected source-balanced mechanism direction",
    )
    cosine_map = pairwise_cosines(
        {source: direction for source, direction in zip(order, projected_source_units)}
    )
    return SourceBalancedRay(
        direction=consensus,
        pre_projection_direction=pre_consensus,
        source_order=order,
        source_standardized_median_deltas=source_medians,
        source_projected_unit_directions=projected_source_units,
        pairwise_source_cosines=cosine_map,
        minimum_pairwise_source_cosine=(
            float(min(cosine_map.values())) if cosine_map else 1.0
        ),
        retained_norm_fraction=retained,
        squared_benign_nuisance_projection=benign_projection,
    )


@dataclass(frozen=True)
class CandidateAdmission:
    name: str
    admitted: bool
    reasons: tuple[str, ...]
    intervention_auroc: float
    per_source_paired_median_score_change: Mapping[str, float]


def evaluate_candidate_admission(
    name: str,
    ray: SourceBalancedRay,
    *,
    intervention_auroc: float,
    per_source_paired_median_score_change: Mapping[str, float],
    minimum_retained_norm: float = 0.25,
    minimum_cross_source_cosine: float = 0.50,
    maximum_squared_benign_projection: float = 0.90,
    minimum_intervention_auroc: float = 0.80,
) -> CandidateAdmission:
    """Apply only the predeclared real-only stability/intervention gates."""

    name = str(name)
    if name not in ALLOWED_CANDIDATE_RAY_NAMES:
        raise ValueError(
            f"{name!r} is not a registered candidate ray; fine-detail excess "
            "is sign-sanity only"
        )
    reasons: list[str] = []
    if ray.retained_norm_fraction < minimum_retained_norm:
        reasons.append("retained_norm_below_minimum")
    if ray.minimum_pairwise_source_cosine < minimum_cross_source_cosine:
        reasons.append("cross_source_cosine_below_minimum")
    if ray.squared_benign_nuisance_projection > maximum_squared_benign_projection:
        reasons.append("benign_nuisance_projection_above_maximum")
    intervention_auroc = float(intervention_auroc)
    if not math.isfinite(intervention_auroc) or intervention_auroc < minimum_intervention_auroc:
        reasons.append("intervention_auroc_below_minimum")
    changes = {
        str(source): float(value)
        for source, value in per_source_paired_median_score_change.items()
    }
    if set(changes) != set(ray.source_order):
        reasons.append("paired_median_source_set_mismatch")
    if not changes or any(
        not math.isfinite(value) or value <= 0.0 for value in changes.values()
    ):
        reasons.append("nonpositive_source_paired_median")
    return CandidateAdmission(
        name=name,
        admitted=not reasons,
        reasons=tuple(reasons),
        intervention_auroc=intervention_auroc,
        per_source_paired_median_score_change=changes,
    )


def admitted_ray_matrix(
    candidates: Mapping[str, tuple[SourceBalancedRay, CandidateAdmission]]
) -> tuple[FloatArray, tuple[str, ...]]:
    """Return admitted unit rays as columns and enforce at least one survivor."""

    names = tuple(
        sorted(
            name
            for name, (_, admission) in candidates.items()
            if admission.admitted
        )
    )
    if not names:
        raise ValueError("no candidate mechanism ray passed the real-only gates")
    columns = [
        _unit_vector(candidates[name][0].direction, f"candidate ray {name!r}")
        for name in names
    ]
    for name in names:
        if candidates[name][1].name != name:
            raise ValueError(f"candidate key {name!r} does not match its admission name")
    return np.stack(columns, axis=1), names


def ray_matrix_audit(ray_matrix: ArrayLike) -> dict[str, float]:
    """Report Gram condition and participation-ratio effective rank."""

    rays = _finite_float64(ray_matrix, "ray_matrix")
    if rays.ndim != 2 or rays.shape[1] < 1:
        raise ValueError("ray_matrix must have shape (dimension, rays)")
    gram = rays.T @ rays
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    positive = eigenvalues[eigenvalues > np.finfo(np.float64).eps]
    condition = float(np.max(positive) / np.min(positive)) if positive.size else math.inf
    denominator = float(np.sum(eigenvalues * eigenvalues))
    effective_rank = (
        float(np.sum(eigenvalues) ** 2 / denominator) if denominator > 0.0 else 0.0
    )
    return {
        "gram_condition": condition,
        "effective_rank": effective_rank,
    }


@dataclass(frozen=True)
class RaySetAdmission:
    admitted: bool
    reasons: tuple[str, ...]
    gram_condition: float
    effective_rank: float


def evaluate_ray_set_admission(
    ray_matrix: ArrayLike,
    *,
    maximum_gram_condition: float = 100.0,
    minimum_effective_rank: float = 1.25,
) -> RaySetAdmission:
    """Apply the registered two-ray geometry gate (one ray passes vacuously)."""

    rays = _finite_float64(ray_matrix, "ray_matrix")
    if rays.ndim != 2 or rays.shape[1] < 1:
        raise ValueError("ray_matrix must contain at least one admitted ray")
    audit = ray_matrix_audit(rays)
    reasons: list[str] = []
    if rays.shape[1] > 1:
        if audit["gram_condition"] > float(maximum_gram_condition):
            reasons.append("gram_condition_above_maximum")
        if audit["effective_rank"] < float(minimum_effective_rank):
            reasons.append("effective_rank_below_minimum")
    return RaySetAdmission(
        admitted=not reasons,
        reasons=tuple(reasons),
        gram_condition=audit["gram_condition"],
        effective_rank=audit["effective_rank"],
    )


@dataclass(frozen=True)
class ConeProjection:
    coefficients: FloatArray
    projected: FloatArray
    residual: FloatArray
    score: FloatArray
    coefficient_sum: FloatArray
    maximum_coefficient: FloatArray
    residual_norm: FloatArray


def nnls_cone_projection(
    representations: ArrayLike, ray_matrix: ArrayLike
) -> ConeProjection:
    """Exact NNLS and literal explained-energy cone-GLRT score."""

    values = _finite_float64(representations, "representations")
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("representations must be a vector or matrix")
    rays = _finite_float64(ray_matrix, "ray_matrix")
    if rays.ndim != 2 or rays.shape[0] != values.shape[1] or rays.shape[1] < 1:
        raise ValueError("ray_matrix must have shape (dimension, admitted_rays)")

    coefficients = np.empty((values.shape[0], rays.shape[1]), dtype=np.float64)
    projected = np.empty_like(values)
    for index, value in enumerate(values):
        alpha, _ = nnls(rays, value)
        coefficients[index] = alpha
        projected[index] = rays @ alpha
    residual = values - projected
    total_energy = np.einsum("nd,nd->n", values, values)
    residual_energy = np.einsum("nd,nd->n", residual, residual)
    score = np.maximum(total_energy - residual_energy, 0.0)
    coefficient_sum = np.sum(coefficients, axis=1)
    maximum_coefficient = np.max(coefficients, axis=1)
    residual_norm = np.sqrt(residual_energy)

    if single:
        return ConeProjection(
            coefficients=coefficients[0],
            projected=projected[0],
            residual=residual[0],
            score=np.asarray(score[0], dtype=np.float64),
            coefficient_sum=np.asarray(coefficient_sum[0], dtype=np.float64),
            maximum_coefficient=np.asarray(maximum_coefficient[0], dtype=np.float64),
            residual_norm=np.asarray(residual_norm[0], dtype=np.float64),
        )
    return ConeProjection(
        coefficients=coefficients,
        projected=projected,
        residual=residual,
        score=score,
        coefficient_sum=coefficient_sum,
        maximum_coefficient=maximum_coefficient,
        residual_norm=residual_norm,
    )


def nnls_cone_score(representations: ArrayLike, ray_matrix: ArrayLike):
    score = nnls_cone_projection(representations, ray_matrix).score
    return float(score) if np.ndim(score) == 0 else score


def higher_quantile(values: ArrayLike, quantile: float = 0.95) -> float:
    scores = _finite_float64(values, "values").reshape(-1)
    if scores.size == 0:
        raise ValueError("values must not be empty")
    if not 0.0 <= float(quantile) <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    return float(np.quantile(scores, float(quantile), method="higher"))


def scores_by_source(
    scores: ArrayLike, sources: Sequence[object]
) -> dict[str, FloatArray]:
    values = _finite_float64(scores, "scores").reshape(-1)
    labels = _source_labels(sources, values.size)
    return {
        source: values[labels == source].copy() for source in _source_order(labels)
    }


def worst_source_threshold(
    scores: ArrayLike, sources: Sequence[object], quantile: float = 0.95
) -> tuple[float, dict[str, float]]:
    grouped = scores_by_source(scores, sources)
    source_thresholds = {
        source: higher_quantile(values, quantile) for source, values in grouped.items()
    }
    return float(max(source_thresholds.values())), source_thresholds


def wilson_interval(successes: int, count: int) -> tuple[float, float]:
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("Wilson inputs must satisfy 0 <= successes <= count")
    z = 1.959963984540054
    proportion = successes / count
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2.0 * count)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / count
            + z * z / (4.0 * count * count)
        )
        / denominator
    )
    return float(center - half), float(center + half)


def _fpr_record(scores: FloatArray, threshold: float) -> dict[str, object]:
    false_positives = int(np.sum(scores > threshold))
    count = int(scores.size)
    return {
        "fpr": float(false_positives / count),
        "false_positive_count": false_positives,
        "count": count,
        "wilson_95_ci": wilson_interval(false_positives, count),
    }


def fixed_threshold_fpr(
    scores: ArrayLike, sources: Sequence[object], threshold: float
) -> dict[str, object]:
    grouped = scores_by_source(scores, sources)
    by_source = {
        source: _fpr_record(values, float(threshold))
        for source, values in grouped.items()
    }
    return {
        "threshold": float(threshold),
        "source_balanced_overall_fpr": float(
            np.mean([record["fpr"] for record in by_source.values()])
        ),
        "by_source": by_source,
    }


@dataclass(frozen=True)
class CompleteRefitFold:
    """Scores emitted by one externally refitted post-predictor LOSO fold."""

    heldout_source: str
    fit_sources: tuple[str, ...]
    calibration_scores_by_source: Mapping[str, ArrayLike]
    heldout_scores: ArrayLike
    refit_components: frozenset[str]


def complete_refit_loso(
    sources: Sequence[str],
    refit_fold: Callable[[str, tuple[str, ...]], CompleteRefitFold],
    *,
    quantile: float = 0.95,
) -> dict[str, dict[str, object]]:
    """Orchestrate and validate complete post-predictor calibration LOSO.

    The callback must refit every registered component from the four fit
    sources and return only their calibration scores plus untouched scores for
    the held-out source.  This helper deliberately cannot accept a single
    already-fitted geometry, preventing the obsolete score-only LOSO audit.
    """

    order = tuple(sorted({str(source) for source in sources}))
    if len(order) < 2:
        raise ValueError("complete LOSO requires at least two sources")
    results: dict[str, dict[str, object]] = {}
    for heldout_source in order:
        fit_sources = tuple(source for source in order if source != heldout_source)
        fold = refit_fold(heldout_source, fit_sources)
        if str(fold.heldout_source) != heldout_source:
            raise ValueError("refit callback returned the wrong held-out source")
        if tuple(sorted(fold.fit_sources)) != fit_sources:
            raise ValueError("refit callback returned the wrong fit-source set")
        if not REQUIRED_LOSO_REFIT_COMPONENTS.issubset(fold.refit_components):
            missing = sorted(REQUIRED_LOSO_REFIT_COMPONENTS - fold.refit_components)
            raise ValueError(f"LOSO fold did not refit all required components: {missing}")
        calibration = {
            str(source): _finite_float64(values, f"calibration[{source!r}]").reshape(-1)
            for source, values in fold.calibration_scores_by_source.items()
        }
        if set(calibration) != set(fit_sources):
            raise ValueError("LOSO calibration scores must come from fit sources only")
        source_thresholds = {
            source: higher_quantile(values, quantile)
            for source, values in calibration.items()
        }
        threshold = float(max(source_thresholds.values()))
        heldout_scores = _finite_float64(
            fold.heldout_scores, f"heldout_scores[{heldout_source!r}]"
        ).reshape(-1)
        record = _fpr_record(heldout_scores, threshold)
        results[heldout_source] = {
            "fit_sources": fit_sources,
            "refit_components": tuple(sorted(fold.refit_components)),
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            **record,
        }
    return results


__all__ = [
    "ALLOWED_CANDIDATE_RAY_NAMES",
    "BAND_NAMES",
    "CONTROL_SHIFTS_YX",
    "FEATURE_DIMENSION",
    "FEATURE_NAMES",
    "REQUIRED_LOSO_REFIT_COMPONENTS",
    "CandidateAdmission",
    "CompleteRefitFold",
    "ConeProjection",
    "InvalidFeatureError",
    "ReferenceGeometry",
    "ResidualScaleCalibrator",
    "SourceBalancedRay",
    "RaySetAdmission",
    "admitted_ray_matrix",
    "complete_refit_loso",
    "cross_scale_colocation_coordinates",
    "direction_cosine",
    "evaluate_candidate_admission",
    "evaluate_ray_set_admission",
    "extract_cimc_feature_batch",
    "extract_cimc_features",
    "fixed_threshold_fpr",
    "fit_source_balanced_ray",
    "gaussian_clipped_square_expectation",
    "gaussian_two_sided_tail_probability",
    "higher_quantile",
    "matched_valid_correlations",
    "nnls_cone_projection",
    "nnls_cone_score",
    "pairwise_cosines",
    "project_away_span",
    "ray_matrix_audit",
    "residual_positive_control_excess",
    "residual_positive_control_loss",
    "scores_by_source",
    "valid_moving_mean",
    "wilson_interval",
    "worst_source_threshold",
]
