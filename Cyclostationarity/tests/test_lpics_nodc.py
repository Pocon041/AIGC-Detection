import numpy as np
import pytest

from cyclo_pilot.lpics_contrast import binary_auc
from cyclo_pilot.lpics_nodc import (
    DegenerateNODCError,
    fit_descriptor_whitener,
    fit_nuisance_orthogonal_contrast,
    project_away_span,
    score_passive_descriptors,
)


def _balanced_originals(*, dimension=4, repeats=2):
    # Every source receives the same axis-balanced cloud.  Its pooled mean is
    # exactly zero and its covariance is diagonal with equal entries, so the
    # synthetic effect axes remain analytically transparent after whitening.
    cloud = np.concatenate((np.eye(dimension), -np.eye(dimension)), axis=0)
    cloud = np.tile(cloud, (repeats, 1))
    sources = np.repeat(np.asarray(["a", "b", "c", "d", "e"]), cloud.shape[0])
    return np.tile(cloud, (5, 1)), sources


def _fit(
    original,
    direct,
    reconstruction,
    sources,
    *,
    effect_tolerance=1e-12,
):
    whitener = fit_descriptor_whitener(
        original,
        covariance_shrinkage=0.2,
        covariance_trace_minimum=1e-12,
    )
    return fit_nuisance_orthogonal_contrast(
        whitener,
        original,
        direct,
        reconstruction,
        sources,
        expected_source_count=5,
        effect_norm_tolerance=effect_tolerance,
    )


def test_projection_annihilates_the_exact_nuisance_span():
    basis = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    values = np.asarray([[3.0, -2.0, 7.0], [-4.0, 9.0, -1.0]])
    projected = project_away_span(values, basis)
    np.testing.assert_allclose(projected[:, :2], 0.0, atol=1e-15)
    np.testing.assert_allclose(projected[:, 2], values[:, 2])
    np.testing.assert_allclose(projected @ basis.T, 0.0, atol=1e-15)


def test_five_source_direct_loss_effects_have_the_expected_svd_rank():
    original, sources = _balanced_originals()
    source_index = np.searchsorted(np.asarray(["a", "b", "c", "d", "e"]), sources)
    direct_effects = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -3.0, 0.0, 0.0],
            [1.5, 2.0, 0.0, 0.0],
        ]
    )
    direct = original + direct_effects[source_index]
    alias = np.asarray([0.0, 0.0, 1.25, 0.0])
    reconstruction = np.broadcast_to(
        direct[:, None, :] + alias[None, None, :],
        (direct.shape[0], 4, direct.shape[1]),
    ).copy()

    model = _fit(original, direct, reconstruction, sources)
    assert model.nuisance_rank == 2
    np.testing.assert_allclose(
        np.linalg.norm(model.unit_source_loss_effects, axis=-1),
        1.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        project_away_span(model.source_loss_effects, model.nuisance_basis),
        0.0,
        atol=1e-12,
    )
    expected_tolerance = (
        max(model.unit_source_loss_effects.shape)
        * np.finfo(np.float64).eps
        * model.nuisance_singular_values[0]
    )
    assert model.nuisance_rank_threshold == pytest.approx(expected_tolerance)
    assert model.nuisance_rank == np.linalg.matrix_rank(
        model.unit_source_loss_effects
    )
    assert model.source_order == ("a", "b", "c", "d", "e")


def test_nuisance_projection_recovers_a_common_alias_direction_and_score():
    original, sources = _balanced_originals(repeats=3)
    source_index = np.searchsorted(np.asarray(["a", "b", "c", "d", "e"]), sources)
    nuisance_strength = np.asarray([0.5, 1.0, -0.75, 1.5, -1.25])
    nuisance = np.asarray([1.0, 0.0, 0.0, 0.0])
    alias = np.asarray([0.0, 0.0, 3.0, 0.0])
    direct = original + nuisance_strength[source_index, None] * nuisance
    reconstruction = np.broadcast_to(
        direct[:, None, :] + alias[None, None, :],
        (direct.shape[0], 4, direct.shape[1]),
    ).copy()

    model = _fit(original, direct, reconstruction, sources)
    assert model.nuisance_rank == 1
    np.testing.assert_allclose(model.retention, 1.0, atol=1e-12)
    np.testing.assert_allclose(model.common_cosine, 1.0, atol=1e-12)
    np.testing.assert_allclose(
        model.leave_one_cell_out_cosine,
        1.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.linalg.norm(model.unit_projected_alias_effects, axis=-1),
        1.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        model.projected_alias_effects,
        model.raw_alias_effects,
        atol=1e-12,
    )
    assert np.mean(model.score(reconstruction)) > np.mean(model.score(direct))

    # This deliberately imports the existing implementation rather than
    # duplicating AUC inside lpics_nodc.
    labels = np.concatenate((np.zeros(direct.shape[0]), np.ones(direct.shape[0])))
    scores = model.score(np.concatenate((direct, direct + alias), axis=0))
    assert binary_auc(labels, scores, positive_label=1.0) == pytest.approx(1.0)


def test_alias_collinear_with_full_nuisance_space_is_an_explicit_failure():
    original, sources = _balanced_originals(dimension=2)
    source_index = np.searchsorted(np.asarray(["a", "b", "c", "d", "e"]), sources)
    spanning_effects = np.asarray(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    )
    direct = original + spanning_effects[source_index]
    reconstruction = np.broadcast_to(
        direct[:, None, :] + np.asarray([1.0, 1.0])[None, None, :],
        (direct.shape[0], 4, 2),
    ).copy()
    with pytest.raises(DegenerateNODCError, match="exhausts descriptor space"):
        _fit(original, direct, reconstruction, sources)


def test_source_phase_sign_reversal_and_low_retention_remain_visible():
    original, sources = _balanced_originals()
    source_index = np.searchsorted(np.asarray(["a", "b", "c", "d", "e"]), sources)
    nuisance_strength = np.asarray([0.5, 1.0, -0.75, 1.5, -1.25])
    direct = original.copy()
    direct[:, 0] += nuisance_strength[source_index]

    # Most cells share +e2.  One phase has the opposite sign, while another
    # contains a large nuisance component and a small retained alias part.
    effects = np.zeros((5, 4, 4), dtype=np.float64)
    effects[..., 2] = 1.0
    effects[0, 0, 2] = -1.0
    effects[1, 1] = np.asarray([10.0, 0.0, 0.1, 0.0])
    reconstruction = direct[:, None, :] + effects[source_index]

    model = _fit(original, direct, reconstruction, sources)
    assert model.common_cosine[0, 0] < -0.999
    assert model.leave_one_cell_out_cosine[0, 0] < -0.999
    assert model.retention[1, 1] < 0.02
    assert model.common_cosine[1, 1] > 0.999
    # The unusually large nuisance-contaminated raw effect receives the same
    # directional vote as every other source-phase cell after projection.
    np.testing.assert_allclose(
        np.linalg.norm(model.unit_projected_alias_effects[1, 1]),
        1.0,
        atol=1e-12,
    )
    assert np.linalg.norm(model.magnitude_weighted_effect_mean) > 0.0
    assert np.linalg.norm(model.unit_effect_mean) > 0.0
    assert model.raw_effect_valid[0, 0]
    assert model.projected_effect_valid[0, 0]
    assert not model.retention.flags.writeable
    assert not model.common_cosine.flags.writeable


def test_projected_effect_cancellation_is_not_silently_oriented():
    original, sources = _balanced_originals()
    direct = original.copy()
    direct[:, 0] += 1.0
    effects = np.zeros((5, 4, 4), dtype=np.float64)
    effects[:, :2, 2] = 1.0
    effects[:, 2:, 2] = -1.0
    reconstruction = direct[:, None, :] + effects[np.searchsorted(
        np.asarray(["a", "b", "c", "d", "e"]), sources
    )]
    with pytest.raises(DegenerateNODCError, match="no identifiable common mean"):
        _fit(original, direct, reconstruction, sources)


def test_score_is_linear_in_white_coordinates_and_wrapper_matches():
    original, sources = _balanced_originals()
    direct = original.copy()
    direct[:, 0] += 1.0
    alias = np.asarray([0.0, 0.0, 1.0, 0.0])
    reconstruction = np.broadcast_to(
        direct[:, None, :] + alias[None, None, :],
        (direct.shape[0], 4, 4),
    ).copy()
    model = _fit(original, direct, reconstruction, sources)

    x = np.asarray([0.4, -0.5, 1.2, 0.7])
    y = np.asarray([-1.1, 0.2, 0.3, -0.8])
    weight = 0.37
    expected = (
        weight * model.score_whitened(x)
        + (1.0 - weight) * model.score_whitened(y)
    )
    assert model.score_whitened(weight * x + (1.0 - weight) * y) == pytest.approx(
        expected
    )
    np.testing.assert_allclose(
        score_passive_descriptors(model, np.stack((x, y))),
        model.score(np.stack((x, y))),
    )
    white_x = (x - model.whitener.center) @ model.whitener.whitening_matrix
    manual_projected = white_x - (
        (white_x @ model.nuisance_basis.T) @ model.nuisance_basis
    )
    assert model.score(x) == pytest.approx(
        manual_projected @ model.common_direction
    )


def test_symmetric_whitener_is_positive_definite_and_read_only():
    rng = np.random.default_rng(911)
    latent = rng.normal(size=(300, 3))
    mixing = np.asarray(
        [[1.0, 0.8, -0.2], [0.1, 1.5, 0.4], [-0.3, 0.2, 0.7]]
    )
    original = latent @ mixing
    whitener = fit_descriptor_whitener(
        original,
        covariance_shrinkage=0.15,
        covariance_trace_minimum=1e-12,
    )
    eigenvalues = np.linalg.eigvalsh(whitener.regularized_covariance)
    assert np.all(eigenvalues > 0.0)
    np.testing.assert_allclose(
        whitener.empirical_covariance,
        np.cov(original, rowvar=False, ddof=1),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        whitener.whitening_matrix
        @ whitener.regularized_covariance
        @ whitener.whitening_matrix,
        np.eye(3),
        atol=1e-10,
    )
    assert not whitener.center.flags.writeable
    assert not whitener.empirical_covariance.flags.writeable
    assert not whitener.regularized_covariance.flags.writeable
    assert not whitener.whitening_matrix.flags.writeable


def test_frozen_90d_raw_covariance_shrinkage_is_exact_and_trace_preserving():
    rng = np.random.default_rng(2607)
    original = rng.normal(size=(240, 90)) * np.linspace(0.1, 4.0, 90)
    whitener = fit_descriptor_whitener(
        original,
        covariance_shrinkage=0.2,
        covariance_trace_minimum=1e-12,
    )
    empirical = np.cov(original, rowvar=False, ddof=1)
    expected = 0.8 * empirical + 0.2 * np.trace(empirical) / 90.0 * np.eye(90)
    np.testing.assert_allclose(whitener.empirical_covariance, empirical, atol=1e-12)
    np.testing.assert_allclose(whitener.regularized_covariance, expected, atol=1e-12)
    assert np.trace(whitener.regularized_covariance) == pytest.approx(
        np.trace(empirical)
    )


def test_one_projected_invalid_cell_keeps_the_fixed_twenty_cell_denominator():
    original, sources = _balanced_originals()
    source_index = np.searchsorted(np.asarray(["a", "b", "c", "d", "e"]), sources)
    direct = original.copy()
    direct[:, 0] += np.asarray([0.5, 1.0, 1.5, 2.0, 2.5])[source_index]
    effects = np.zeros((5, 4, 4), dtype=np.float64)
    effects[..., 2] = 1.0
    effects[0, 0] = np.asarray([4.0, 0.0, 0.0, 0.0])
    reconstruction = direct[:, None, :] + effects[source_index]
    model = _fit(original, direct, reconstruction, sources)
    assert not model.projected_effect_valid[0, 0]
    assert model.retention[0, 0] == pytest.approx(0.0)
    expected_mean = np.sum(model.unit_projected_alias_effects, axis=(0, 1)) / 20.0
    np.testing.assert_allclose(model.unit_effect_mean, expected_mean, atol=1e-12)
