"""Synthetic, image-free tests for the CIMC-D0-v1.1 numerical core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cyclo_pilot.conditional_innovation_cone import (
    ALLOWED_CANDIDATE_RAY_NAMES,
    FEATURE_DIMENSION,
    FEATURE_NAMES,
    REQUIRED_LOSO_REFIT_COMPONENTS,
    CompleteRefitFold,
    InvalidFeatureError,
    ReferenceGeometry,
    ResidualScaleCalibrator,
    complete_refit_loso,
    evaluate_candidate_admission,
    evaluate_ray_set_admission,
    extract_cimc_features,
    fit_source_balanced_ray,
    gaussian_clipped_square_expectation,
    higher_quantile,
    matched_valid_correlations,
    nnls_cone_projection,
    residual_positive_control_excess,
    residual_positive_control_loss,
    valid_moving_mean,
    worst_source_threshold,
)


_ORACLE_CONTROL_SHIFTS = (
    (-24, 0),
    (24, 0),
    (0, -24),
    (0, 24),
    (-24, -24),
    (-24, 24),
    (24, -24),
    (24, 24),
)


def _deterministic_non_symmetric_maps() -> tuple[np.ndarray, np.ndarray]:
    """Construct nine distinct maps without stochastic or reflection symmetry."""

    height, width = 49, 53
    y, x = np.mgrid[:height, :width]
    innovations = np.empty((9, height, width), dtype=np.float64)
    log_scales = np.empty_like(innovations)
    for band in range(9):
        frequency = band + 1
        innovations[band] = (
            0.23 * np.sin(0.071 * frequency * (y + 1))
            + 0.31 * np.cos(0.053 * (frequency + 1) * (x + 2))
            + 0.00009 * frequency * (y + 1) ** 2
            - 0.0043 * (frequency + 1) * (x + 1)
            + 0.00073 * (y + 1) * (x + 3)
            + 0.037 * ((3 * x + 5 * y + 2 * band) % 11)
        )
        log_scales[band] = (
            -0.18
            + 0.047 * frequency
            + 0.0017 * frequency * y
            - 0.0011 * (frequency + 2) * x
            + 0.021 * np.sin(0.031 * (frequency + 1) * (x + y + 1))
        )
    return innovations, np.exp(log_scales)


def _oracle_valid_mean(values: np.ndarray, window: int = 16) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (window, window)
    )
    return np.mean(windows, axis=(-2, -1), dtype=np.float64)


def _oracle_corr(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first.ravel(), second.ravel())[0, 1])


def _oracle_matched_correlations(
    first: np.ndarray, second: np.ndarray, shift: tuple[int, int]
) -> tuple[float, float]:
    dy, dx = shift
    rows = np.arange(first.shape[0])
    columns = np.arange(first.shape[1])
    rows = rows[(rows + dy >= 0) & (rows + dy < first.shape[0])]
    columns = columns[
        (columns + dx >= 0) & (columns + dx < first.shape[1])
    ]
    base = np.ix_(rows, columns)
    displaced = np.ix_(rows + dy, columns + dx)
    return (
        _oracle_corr(first[base], second[base]),
        _oracle_corr(first[base], second[displaced]),
    )


def _independent_feature_oracle(
    innovations: np.ndarray, scales: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independently evaluate all 19 frozen coordinates.

    The second result is a deliberately wrong mean-aggregation alternative for
    K, used to ensure the fixture distinguishes the registered nested medians.
    """

    clipped = np.minimum(innovations**2, 16.0)
    a = 4.0
    phi = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    upper_tail = 0.5 * math.erfc(a / math.sqrt(2.0))
    m16 = 1.0 - 2.0 * a * phi + 30.0 * upper_tail
    robust_energy = 0.5 * (np.mean(clipped, axis=(1, 2)) - m16)

    gaussian_tail_25 = math.erfc(2.5 / math.sqrt(2.0))
    band_tail = (
        np.mean(np.abs(innovations) >= 2.5, axis=(1, 2))
        - gaussian_tail_25
    )
    scale_tail = np.asarray(
        [np.mean(band_tail[3 * level : 3 * level + 3]) for level in range(3)]
    )

    local_energy = np.stack(
        [_oracle_valid_mean(clipped[band]) for band in range(9)]
    )
    log_local = np.log(1e-8 + local_energy)
    band_concentration = np.asarray(
        [
            np.quantile(log_local[band], 0.90, method="linear")
            - np.quantile(log_local[band], 0.50, method="linear")
            for band in range(9)
        ]
    )
    scale_concentration = np.asarray(
        [
            np.median(band_concentration[3 * level : 3 * level + 3])
            for level in range(3)
        ]
    )

    colocation: list[float] = []
    wrong_mean_colocation: list[float] = []
    for first_level, second_level in ((0, 1), (1, 2)):
        orientation_medians: list[float] = []
        orientation_means: list[float] = []
        for orientation in range(3):
            first = log_local[3 * first_level + orientation]
            second = log_local[3 * second_level + orientation]
            matched_differences = []
            for shift in _ORACLE_CONTROL_SHIFTS:
                aligned, displaced = _oracle_matched_correlations(
                    first, second, shift
                )
                matched_differences.append(aligned - displaced)
            orientation_medians.append(float(np.median(matched_differences)))
            orientation_means.append(float(np.mean(matched_differences)))
        colocation.append(float(np.median(orientation_medians)))
        wrong_mean_colocation.append(float(np.mean(orientation_means)))

    band_mean_log_scale = np.mean(np.log(scales), axis=(1, 2))
    h = np.asarray(
        [
            np.mean(band_mean_log_scale[3 * level : 3 * level + 3])
            for level in range(3)
        ]
    )
    entropy_law = np.asarray(
        [(h[0] - h[2]) / 2.0, h[0] - 2.0 * h[1] + h[2]]
    )
    return (
        np.concatenate(
            (
                robust_energy,
                scale_tail,
                scale_concentration,
                np.asarray(colocation),
                entropy_law,
            )
        ),
        np.asarray(wrong_mean_colocation),
    )


def test_affine_calibrator_is_equal_source_gaussian_nll_optimum() -> None:
    # Deliberately unequal image counts verify equal source, rather than equal
    # coefficient, weighting.
    rng = np.random.default_rng(2026073101)
    q = rng.normal(size=(5, 9, 4, 6))
    sources = np.asarray(["a", "a", "b", "b", "b"])
    calibrator = ResidualScaleCalibrator.fit(q, sources)

    source_means = np.stack(
        [
            [np.mean(q[sources == source, band]) for band in range(9)]
            for source in ("a", "b")
        ]
    )
    expected_center = np.mean(source_means, axis=0)
    source_second_moments = np.stack(
        [
            [
                np.mean((q[sources == source, band] - expected_center[band]) ** 2)
                for band in range(9)
            ]
            for source in ("a", "b")
        ]
    )
    expected_scale = np.sqrt(np.mean(source_second_moments, axis=0))

    np.testing.assert_allclose(calibrator.center, expected_center, rtol=1e-15)
    np.testing.assert_allclose(calibrator.scale, expected_scale, rtol=1e-15)
    z = calibrator.transform(q)
    nll_delta = calibrator.calibrated_minus_raw_nll(q)
    expected_delta = 0.5 * (z * z - q * q) + np.log(
        calibrator.scale[None, :, None, None]
    )
    np.testing.assert_allclose(nll_delta, expected_delta, rtol=0, atol=2e-15)


def test_affine_calibrator_corrected_mean_and_scale_are_equivalent() -> None:
    center = np.linspace(-0.2, 0.2, 9)
    scale = np.linspace(0.7, 1.3, 9)
    calibrator = ResidualScaleCalibrator(center, scale, ("real",))
    predicted_mean = np.ones((9, 3, 4)) * 2.0
    predicted_scale = np.ones((9, 3, 4)) * 0.5
    corrected_mean, corrected_scale = calibrator.corrected_mean_and_scale(
        predicted_mean, predicted_scale
    )
    np.testing.assert_allclose(
        corrected_mean,
        np.broadcast_to(2.0 + 0.5 * center[:, None, None], corrected_mean.shape),
        atol=1e-15,
    )
    np.testing.assert_allclose(
        corrected_scale,
        np.broadcast_to(0.5 * scale[:, None, None], corrected_scale.shape),
        atol=1e-15,
    )


def test_clipped_gaussian_expectation_uses_analytic_m16() -> None:
    a = 4.0
    phi = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * math.erfc(a / math.sqrt(2.0))
    expected = 1.0 - 2.0 * a * phi + 30.0 * tail
    actual = gaussian_clipped_square_expectation(16.0)
    assert actual == pytest.approx(expected, rel=0, abs=2e-16)
    assert actual < 1.0


def test_valid_moving_mean_has_stride_one_and_no_wrap_or_padding() -> None:
    values = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
    result = valid_moving_mean(values, window=2)
    expected = np.asarray(
        [
            [np.mean(values[y : y + 2, x : x + 2]) for x in range(4)]
            for y in range(3)
        ]
    )
    assert result.shape == (3, 4)
    np.testing.assert_allclose(result, expected, rtol=0, atol=0)
    # The top-left window must not contain the bottom/right boundary values.
    assert result[0, 0] == pytest.approx(np.mean([1.0, 2.0, 6.0, 7.0]))


def test_matched_valid_correlations_use_identical_support() -> None:
    rng = np.random.default_rng(4)
    first = rng.normal(size=(40, 43))
    second = 0.8 * first + 0.2 * rng.normal(size=first.shape)
    aligned, shifted = matched_valid_correlations(first, second, (5, -7))

    x = first[0:35, 7:43]
    y_aligned = second[0:35, 7:43]
    y_shifted = second[5:40, 0:36]
    expected_aligned = np.corrcoef(x.ravel(), y_aligned.ravel())[0, 1]
    expected_shifted = np.corrcoef(x.ravel(), y_shifted.ravel())[0, 1]
    assert aligned == pytest.approx(expected_aligned, abs=2e-15)
    assert shifted == pytest.approx(expected_shifted, abs=2e-15)


def test_undefined_valid_correlation_is_invalid_not_zero_filled() -> None:
    constant = np.ones((40, 40), dtype=np.float64)
    with pytest.raises(InvalidFeatureError, match="zero valid-support variance"):
        matched_valid_correlations(constant, constant, (24, 0))

    # A valid-window accumulator may leave machine-epsilon ripples even when
    # the mathematical input is constant.  Those ripples must not become an
    # arbitrary co-location feature.
    accumulated_constant = valid_moving_mean(
        np.full((49, 53), 0.123456789, dtype=np.float64)
    )
    log_constant = np.log(1e-8 + accumulated_constant)
    with pytest.raises(InvalidFeatureError, match="zero valid-support variance"):
        matched_valid_correlations(log_constant, log_constant, (24, 0))


def test_19d_feature_order_dimension_finiteness_and_entropy_scale_law() -> None:
    rng = np.random.default_rng(2026073102)
    z = rng.normal(size=(9, 72, 76))
    # log scales are 1, 2, 4 by level, constant across orientations.
    level_log_scales = (1.0, 2.0, 4.0)
    scales = np.empty_like(z)
    for level, log_scale in enumerate(level_log_scales):
        scales[3 * level : 3 * (level + 1)] = math.exp(log_scale)
    features = extract_cimc_features(z, scales)

    assert FEATURE_DIMENSION == 19
    assert len(FEATURE_NAMES) == 19
    assert len(set(FEATURE_NAMES)) == 19
    assert features.shape == (19,)
    assert features.dtype == np.float64
    assert np.all(np.isfinite(features))
    assert features[-2] == pytest.approx((1.0 - 4.0) / 2.0, abs=2e-15)
    assert features[-1] == pytest.approx(1.0 - 2.0 * 2.0 + 4.0, abs=2e-15)


def test_complete_19d_feature_vector_matches_independent_deterministic_oracle() -> None:
    innovations, scales = _deterministic_non_symmetric_maps()
    actual = extract_cimc_features(innovations, scales)
    expected, wrong_mean_k = _independent_feature_oracle(innovations, scales)

    expected_names = (
        "R_j1_D",
        "R_j1_H",
        "R_j1_V",
        "R_j2_D",
        "R_j2_H",
        "R_j2_V",
        "R_j3_D",
        "R_j3_H",
        "R_j3_V",
        "U_j1",
        "U_j2",
        "U_j3",
        "C_j1",
        "C_j2",
        "C_j3",
        "K_j1_j2",
        "K_j2_j3",
        "H_slope",
        "H_curve",
    )
    assert FEATURE_NAMES == expected_names
    np.testing.assert_allclose(actual[0:9], expected[0:9], rtol=0, atol=2e-13)
    np.testing.assert_allclose(actual[9:12], expected[9:12], rtol=0, atol=2e-15)
    np.testing.assert_allclose(actual[12:15], expected[12:15], rtol=0, atol=2e-13)
    # K is a median over matched-support differences within orientation, then
    # a median over orientations.  The asymmetric fixture makes a mean-based
    # implementation observably different.
    np.testing.assert_allclose(actual[15:17], expected[15:17], rtol=0, atol=2e-13)
    assert float(np.max(np.abs(expected[15:17] - wrong_mean_k))) > 1e-4
    np.testing.assert_allclose(actual[17:19], expected[17:19], rtol=0, atol=2e-14)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


def test_residual_interventions_remain_explicit_positive_controls() -> None:
    z = np.ones((9, 5, 6), dtype=np.float64)
    loss = residual_positive_control_loss(z, 0.35)
    excess = residual_positive_control_excess(z, 0.35)
    np.testing.assert_array_equal(loss[:3], 0.65)
    np.testing.assert_array_equal(loss[3:6], 0.825)
    np.testing.assert_array_equal(loss[6:9], 1.0)
    np.testing.assert_array_equal(excess[:3], 1.35)
    np.testing.assert_array_equal(excess[3:6], 1.175)
    np.testing.assert_array_equal(excess[6:9], 1.0)


def _synthetic_reference_geometry() -> tuple[
    ReferenceGeometry, np.ndarray, list[str], np.ndarray
]:
    rng = np.random.default_rng(123)
    half = rng.normal(scale=0.05, size=(24, 19))
    base = np.concatenate((half, -half), axis=0)
    source_offsets = {
        "a": np.asarray([0.12, 0.00] + [0.0] * 17),
        "b": np.asarray([0.00, 0.12] + [0.0] * 17),
        "c": np.asarray([-0.12, -0.12] + [0.0] * 17),
    }
    reference = np.concatenate(
        [base + source_offsets[source] for source in source_offsets]
    )
    sources = [source for source in source_offsets for _ in range(base.shape[0])]
    benign_jpeg = reference + np.asarray([0.0, 0.0, 0.035] + [0.0] * 16)
    benign_resize = reference + np.asarray([0.0, 0.0, 0.0, 0.04] + [0.0] * 15)
    geometry = ReferenceGeometry.fit(
        reference,
        sources,
        benign_variants={"jpeg95": benign_jpeg, "resize0875": benign_resize},
    )
    return geometry, reference, sources, base


def _skewed_reference_geometry() -> tuple[
    ReferenceGeometry, np.ndarray, np.ndarray
]:
    """A balanced but deliberately non-centrally-symmetric reference null."""

    rng = np.random.default_rng(2026073103)
    coordinate_sigma = np.linspace(0.22, 0.55, 19)
    base = rng.lognormal(
        mean=np.linspace(-0.15, 0.20, 19),
        sigma=coordinate_sigma,
        size=(40, 19),
    )
    source_offsets = {
        "a": np.asarray([0.09, 0.00] + [0.0] * 17),
        "b": np.asarray([0.00, 0.11] + [0.0] * 17),
        "c": np.asarray([-0.09, -0.11] + [0.0] * 17),
    }
    reference = np.concatenate(
        [base + source_offsets[source] for source in source_offsets]
    )
    sources = np.asarray(
        [source for source in source_offsets for _ in range(base.shape[0])]
    )
    jpeg_direction = np.asarray([0.0, 0.0, 0.025] + [0.0] * 16)
    resize_direction = np.asarray([0.0, 0.0, 0.0, -0.03] + [0.0] * 15)
    geometry = ReferenceGeometry.fit(
        reference,
        sources,
        benign_variants={
            "jpeg95": reference + jpeg_direction,
            "resize0875": reference + resize_direction,
        },
    )
    return geometry, reference, sources


def test_geometry_whitens_within_source_before_removing_source_and_benign_span() -> None:
    geometry, reference, _, _ = _synthetic_reference_geometry()
    identity = geometry.whitener @ geometry.within_source_covariance @ geometry.whitener
    np.testing.assert_allclose(identity, np.eye(19), rtol=2e-12, atol=2e-12)

    np.testing.assert_allclose(
        geometry.pooled_whitened_center,
        np.mean(geometry.whitened_source_centers, axis=0),
        rtol=0,
        atol=2e-15,
    )
    source_contrasts = (
        geometry.whitened_source_centers
        - geometry.pooled_whitened_center[None, :]
    )
    assert float(
        np.max(np.abs(geometry.project_whitened(source_contrasts)))
    ) <= 2e-12
    assert float(
        np.max(
            np.abs(
                geometry.project_whitened(geometry.whitened_benign_directions)
            )
        )
    ) <= 2e-12
    assert geometry.source_nuisance_rank == 2
    assert geometry.benign_nuisance_rank == 2
    transformed = geometry.transform(reference)
    assert transformed.shape == reference.shape
    assert np.all(np.isfinite(transformed))
    assert float(np.max(np.abs(np.mean(transformed, axis=0)))) <= 2e-12

    # The pooled null center belongs only to absolute representations.  It
    # must cancel, rather than be subtracted again, for a paired delta.
    perturbed = reference + np.asarray([0.0] * 8 + [0.003] + [0.0] * 10)
    expected_delta = geometry.project_whitened(
        geometry.whiten_standardized(
            geometry.standardized_paired_delta(reference, perturbed)
        )
    )
    np.testing.assert_allclose(
        geometry.transform(perturbed) - geometry.transform(reference),
        expected_delta,
        rtol=0,
        atol=3e-14,
    )


def test_skewed_reference_requires_pooled_null_center_in_deployed_transform() -> None:
    geometry, reference, sources = _skewed_reference_geometry()
    standardized = np.clip(
        (reference - geometry.coordinate_center[None, :])
        / geometry.coordinate_scale[None, :],
        geometry.clip_low,
        geometry.clip_high,
    )
    whitened = standardized @ geometry.whitener
    independent_pooled_center = np.mean(whitened, axis=0)
    assert np.linalg.norm(independent_pooled_center) > 0.1
    np.testing.assert_allclose(
        geometry.pooled_whitened_center,
        independent_pooled_center,
        rtol=0,
        atol=3e-14,
    )

    centered = whitened - independent_pooled_center[None, :]
    expected = centered - (
        centered @ geometry.nuisance_basis
    ) @ geometry.nuisance_basis.T
    actual = geometry.transform(reference)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-14)
    assert float(np.max(np.abs(np.mean(actual, axis=0)))) <= 3e-14

    # This is the obsolete formula without the pooled null center.  The skewed
    # fixture forces it to differ materially instead of passing accidentally.
    wrong_without_center = whitened - (
        whitened @ geometry.nuisance_basis
    ) @ geometry.nuisance_basis.T
    assert np.linalg.norm(actual - wrong_without_center) / math.sqrt(actual.size) > 1e-3

    source_centers = np.stack(
        [np.mean(whitened[sources == source], axis=0) for source in ("a", "b", "c")]
    )
    source_contrasts = source_centers - independent_pooled_center[None, :]
    projected_source_contrasts = source_contrasts - (
        source_contrasts @ geometry.nuisance_basis
    ) @ geometry.nuisance_basis.T
    assert float(np.max(np.abs(projected_source_contrasts))) <= 3e-13


def test_paired_delta_ray_and_real_only_candidate_admission() -> None:
    geometry, reference, sources, base = _synthetic_reference_geometry()
    mechanism = np.asarray([0.0] * 5 + [0.03, -0.015, 0.02] + [0.0] * 11)
    source_offsets = {
        "a": np.asarray([0.12, 0.00] + [0.0] * 17),
        "b": np.asarray([0.00, 0.12] + [0.0] * 17),
        "c": np.asarray([-0.12, -0.12] + [0.0] * 17),
    }
    magnitudes = {"a": 0.6, "b": 1.0, "c": 2.0}
    intervened = np.concatenate(
        [
            base + source_offsets[source] + magnitudes[source] * mechanism
            for source in source_offsets
        ]
    )
    ray = fit_source_balanced_ray(reference, intervened, sources, geometry)
    assert ray.direction.shape == (19,)
    assert np.linalg.norm(ray.direction) == pytest.approx(1.0)
    assert ray.minimum_pairwise_source_cosine == pytest.approx(1.0, abs=2e-12)
    assert ray.retained_norm_fraction > 0.25
    assert ray.squared_benign_nuisance_projection < 0.90

    passing = evaluate_candidate_admission(
        "fine_detail_loss",
        ray,
        intervention_auroc=0.90,
        per_source_paired_median_score_change={"a": 0.1, "b": 0.2, "c": 0.3},
    )
    assert passing.admitted
    assert passing.reasons == ()
    failing = evaluate_candidate_admission(
        "fine_detail_loss",
        ray,
        intervention_auroc=0.79,
        per_source_paired_median_score_change={"a": 0.1, "b": 0.0, "c": 0.3},
    )
    assert not failing.admitted
    assert "intervention_auroc_below_minimum" in failing.reasons
    assert "nonpositive_source_paired_median" in failing.reasons
    assert ALLOWED_CANDIDATE_RAY_NAMES == frozenset(
        {"fine_detail_loss", "cross_scale_rotation"}
    )
    rotation = evaluate_candidate_admission(
        "cross_scale_rotation",
        ray,
        intervention_auroc=0.90,
        per_source_paired_median_score_change={"a": 0.1, "b": 0.2, "c": 0.3},
    )
    assert rotation.admitted
    with pytest.raises(ValueError, match="sign-sanity only"):
        evaluate_candidate_admission(
            "fine_detail_excess",
            ray,
            intervention_auroc=0.99,
            per_source_paired_median_score_change={
                "a": 0.1,
                "b": 0.1,
                "c": 0.1,
            },
        )


def test_two_ray_admission_detects_collapsed_effective_rank() -> None:
    good = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    good_result = evaluate_ray_set_admission(good)
    assert good_result.admitted
    assert good_result.effective_rank == pytest.approx(2.0)

    collapsed = np.asarray([[1.0, 1.0], [0.0, 1e-4], [0.0, 0.0]])
    collapsed_result = evaluate_ray_set_admission(collapsed)
    assert not collapsed_result.admitted
    assert "gram_condition_above_maximum" in collapsed_result.reasons
    assert "effective_rank_below_minimum" in collapsed_result.reasons


def test_cone_glrt_uses_literal_explained_energy_and_keeps_audits_separate() -> None:
    rays = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    values = np.asarray([[2.0, -1.0, 3.0], [-1.0, -2.0, 4.0]])
    result = nnls_cone_projection(values, rays)

    np.testing.assert_allclose(result.coefficients[0], [2.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(result.projected[0], [2.0, 0.0, 0.0], atol=1e-14)
    expected = np.sum(values[0] ** 2) - np.sum(result.residual[0] ** 2)
    assert result.score[0] == pytest.approx(expected)
    assert result.score[0] == pytest.approx(4.0)
    assert result.coefficient_sum[0] == pytest.approx(2.0)
    assert result.maximum_coefficient[0] == pytest.approx(2.0)
    assert result.residual_norm[0] == pytest.approx(math.sqrt(10.0))
    assert result.score[1] == pytest.approx(0.0)


def test_complete_refit_loso_requires_every_component_and_excludes_target() -> None:
    calls: list[tuple[str, tuple[str, ...]]] = []

    def refit(heldout: str, fit_sources: tuple[str, ...]) -> CompleteRefitFold:
        calls.append((heldout, fit_sources))
        calibration = {
            source: np.asarray([0.0, 1.0, 2.0])
            for source in fit_sources
        }
        heldout_scores = np.asarray([0.0, 1.0, 3.0])
        return CompleteRefitFold(
            heldout_source=heldout,
            fit_sources=fit_sources,
            calibration_scores_by_source=calibration,
            heldout_scores=heldout_scores,
            refit_components=REQUIRED_LOSO_REFIT_COMPONENTS,
        )

    result = complete_refit_loso(("a", "b", "c"), refit, quantile=0.5)
    assert len(calls) == 3
    for target, record in result.items():
        assert target not in record["fit_sources"]
        assert record["threshold"] == 1.0
        assert record["fpr"] == pytest.approx(1.0 / 3.0)
        assert len(record["wilson_95_ci"]) == 2

    def incomplete(heldout: str, fit_sources: tuple[str, ...]) -> CompleteRefitFold:
        return CompleteRefitFold(
            heldout,
            fit_sources,
            {source: np.asarray([0.0, 1.0]) for source in fit_sources},
            np.asarray([0.0]),
            frozenset({"threshold"}),
        )

    with pytest.raises(ValueError, match="did not refit all required components"):
        complete_refit_loso(("a", "b"), incomplete)


def test_worst_source_threshold_uses_higher_quantile() -> None:
    scores = np.asarray([0, 1, 2, 10, 11, 12], dtype=np.float64)
    sources = ["a", "a", "a", "b", "b", "b"]
    threshold, per_source = worst_source_threshold(scores, sources, quantile=0.5)
    assert per_source == {"a": 1.0, "b": 11.0}
    assert threshold == 11.0


def test_frozen_95_percent_quantile_uses_higher_at_noninteger_rank() -> None:
    values = np.arange(20, dtype=np.float64)
    # (n-1)*0.95 = 18.05: linear interpolation is 18.05, whereas the frozen
    # conservative empirical method must select order statistic 19.
    assert np.quantile(values, 0.95, method="linear") == pytest.approx(18.05)
    assert higher_quantile(values, 0.95) == 19.0
