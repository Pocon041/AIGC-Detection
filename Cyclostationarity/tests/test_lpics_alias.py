import numpy as np
import pytest

from cyclo_pilot.lpics import patch_cvar
from cyclo_pilot.lpics_alias import (
    AliasDirectionModel,
    fit_alias_directions,
    orthogonalize_alias_against_nuisance,
    score_alias_direction,
)
from cyclo_pilot.lpics_density import ReferenceDensity
from cyclo_pilot.lpics_features import LPICSPatchField


def _reference(*, edges=None, precisions=None, means=None):
    if edges is None:
        edges = np.asarray([[-np.inf, np.inf]])
    edges = np.asarray(edges, dtype=np.float64)
    n_bands = edges.shape[0]
    n_bins = edges.shape[1] - 1
    if means is None:
        means = np.zeros((n_bands, n_bins, 2), dtype=np.float64)
    if precisions is None:
        precisions = np.broadcast_to(
            np.eye(2, dtype=np.float64),
            (n_bands, n_bins, 2, 2),
        ).copy()
    precisions = np.asarray(precisions, dtype=np.float64)
    covariances = np.linalg.inv(precisions)
    return ReferenceDensity(
        context_edges=edges,
        means=np.asarray(means, dtype=np.float64),
        covariances=covariances,
        precisions=precisions,
        counts=np.full((n_bands, n_bins), 10, dtype=np.int64),
        shrinkage=0.25,
    )


def _field(shape, context=None, valid=None):
    shape = np.asarray(shape, dtype=np.float64)
    if context is None:
        context = np.zeros(shape.shape[:-1], dtype=np.float64)
    if valid is None:
        valid = np.ones(shape.shape[:-1], dtype=bool)
    return LPICSPatchField(
        shape=shape,
        logtrace=np.asarray(context, dtype=np.float64),
        valid=np.asarray(valid),
    )


def _constant_field(vector, *, height=2, width=3, context=0.0):
    values = np.empty((4, 1, height, width, 2), dtype=np.float64)
    values[...] = np.asarray(vector, dtype=np.float64)
    contexts = np.full(values.shape[:-1], context, dtype=np.float64)
    return _field(values, contexts)


def test_fit_recovers_precision_unit_direction_and_counts_all_four_origins():
    precision = np.asarray([[[[4.0, 0.0], [0.0, 1.0]]]])
    reference = _reference(precisions=precision)
    direct = _constant_field([0.0, 0.0])
    reconstructed = _constant_field([3.0, 4.0])
    model = fit_alias_directions(
        reference,
        direct,
        reconstructed,
        minimum_count=24,
        minimum_direction_norm=1e-9,
    )

    expected_norm = np.sqrt(3.0**2 * 4.0 + 4.0**2)
    assert model.norms[0, 0] == pytest.approx(expected_norm)
    np.testing.assert_allclose(
        model.directions[0, 0],
        np.asarray([3.0, 4.0]) / expected_norm,
    )
    assert model.counts[0, 0] == 4 * 2 * 3
    assert not model.directions.flags.writeable


def test_direction_and_scores_are_invariant_to_positive_surrogate_scaling():
    reference = _reference()
    direct = _constant_field([0.0, 0.0])
    small = _constant_field([2.0, -1.0])
    large = _constant_field([14.0, -7.0])
    kwargs = {"minimum_count": 1, "minimum_direction_norm": 1e-12}
    model_small = fit_alias_directions(reference, direct, small, **kwargs)
    model_large = fit_alias_directions(reference, direct, large, **kwargs)
    np.testing.assert_allclose(model_small.directions, model_large.directions)
    np.testing.assert_allclose(model_large.norms, 7.0 * model_small.norms)

    test = _constant_field([5.0, 3.0])
    score_small = score_alias_direction(reference, model_small, test, alpha=0.5)
    score_large = score_alias_direction(reference, model_large, test, alpha=0.5)
    assert score_small.score == pytest.approx(score_large.score)
    np.testing.assert_allclose(score_small.projections, score_large.projections)


def test_orthogonal_outlier_has_zero_one_sided_alias_projection():
    reference = _reference()
    direct = _constant_field([0.0, 0.0])
    reconstructed = _constant_field([1.0, 0.0])
    model = fit_alias_directions(
        reference,
        direct,
        reconstructed,
        minimum_count=1,
        minimum_direction_norm=1e-12,
    )

    orthogonal = score_alias_direction(
        reference,
        model,
        _constant_field([0.0, 100.0]),
        alpha=0.9,
    )
    aligned = score_alias_direction(
        reference,
        model,
        _constant_field([4.0, 0.0]),
        alpha=0.9,
    )
    assert orthogonal.score == 0.0
    assert np.all(orthogonal.projections == 0.0)
    assert aligned.score == pytest.approx(4.0)


def test_fit_and_score_match_reference_bins_using_direct_context():
    reference = _reference(edges=[[-np.inf, 0.0, np.inf]])
    direct_shape = np.zeros((4, 1, 1, 2, 2), dtype=np.float64)
    direct_context = np.empty((4, 1, 1, 2), dtype=np.float64)
    direct_context[..., 0] = -1.0
    direct_context[..., 1] = 1.0
    direct = _field(direct_shape, direct_context)

    reconstructed_shape = direct_shape.copy()
    reconstructed_shape[..., 0, :] = [2.0, 0.0]
    reconstructed_shape[..., 1, :] = [0.0, 3.0]
    # Deliberately reverse reconstruction contexts: fitting must retain the
    # direct-term reference cell instead of conditioning on its consequence.
    reconstructed = _field(reconstructed_shape, -direct_context)
    model = fit_alias_directions(
        reference,
        (item for item in (direct,)),
        (item for item in (reconstructed,)),
        minimum_count=4,
        minimum_direction_norm=1e-12,
    )
    np.testing.assert_allclose(model.directions[0, 0], [1.0, 0.0])
    np.testing.assert_allclose(model.directions[0, 1], [0.0, 1.0])
    np.testing.assert_array_equal(model.counts, [[4, 4]])

    test_shape = direct_shape.copy()
    test_shape[..., 0, :] = [5.0, 90.0]
    test_shape[..., 1, :] = [80.0, 7.0]
    scored = score_alias_direction(
        reference,
        model,
        _field(test_shape, direct_context),
        alpha=0.0,
    )
    np.testing.assert_allclose(scored.projections[..., 0], 5.0)
    np.testing.assert_allclose(scored.projections[..., 1], 7.0)
    np.testing.assert_array_equal(scored.context_bins[..., 0], 0)
    np.testing.assert_array_equal(scored.context_bins[..., 1], 1)
    assert scored.score == pytest.approx(6.0)


def test_invalid_patch_is_zero_but_remains_in_fixed_cvar_pool():
    reference = _reference()
    direct = _constant_field([0.0, 0.0], height=1, width=2)
    reconstructed = _constant_field([1.0, 0.0], height=1, width=2)
    model = fit_alias_directions(
        reference,
        direct,
        reconstructed,
        minimum_count=1,
        minimum_direction_norm=1e-12,
    )

    values = np.zeros((4, 1, 1, 2, 2), dtype=np.float64)
    values[..., 0] = np.arange(1.0, 9.0).reshape(4, 1, 1, 2)
    valid = np.ones(values.shape[:-1], dtype=bool)
    valid[3, 0, 0, 1] = False
    scored = score_alias_direction(
        reference,
        model,
        _field(values, valid=valid),
        alpha=0.0,
    )

    expected = np.arange(1.0, 9.0)
    expected[-1] = 0.0
    assert scored.invalid_ratio == pytest.approx(1.0 / 8.0)
    assert scored.projections[3, 0, 0, 1] == 0.0
    assert scored.context_bins[3, 0, 0, 1] == -1
    assert scored.score == pytest.approx(np.mean(expected))
    # Excluding the invalid item would produce a different, inflated mean.
    assert scored.score != pytest.approx(np.mean(np.arange(1.0, 8.0)))


def test_score_uses_exact_fractional_empirical_cvar():
    reference = _reference()
    direct = _constant_field([0.0, 0.0], height=1, width=2)
    reconstructed = _constant_field([1.0, 0.0], height=1, width=2)
    model = fit_alias_directions(
        reference,
        direct,
        reconstructed,
        minimum_count=1,
        minimum_direction_norm=1e-12,
    )
    values = np.zeros((4, 1, 1, 2, 2), dtype=np.float64)
    values[..., 0] = np.arange(1.0, 9.0).reshape(4, 1, 1, 2)
    observed = score_alias_direction(
        reference,
        model,
        _field(values),
        alpha=0.7,
    )
    assert observed.score == pytest.approx(
        patch_cvar(np.arange(1.0, 9.0), alpha=0.7)
    )


def test_fit_fails_explicitly_for_zero_or_near_zero_cell_direction():
    reference = _reference()
    direct = _constant_field([0.0, 0.0])
    zero = _constant_field([0.0, 0.0])
    with pytest.raises(ValueError, match="precision norm"):
        fit_alias_directions(
            reference,
            direct,
            zero,
            minimum_count=1,
            minimum_direction_norm=1e-8,
        )

    tiny = _constant_field([1e-9, 0.0])
    with pytest.raises(ValueError, match="minimum_direction_norm"):
        fit_alias_directions(
            reference,
            direct,
            tiny,
            minimum_count=1,
            minimum_direction_norm=1e-8,
        )


def test_pair_lengths_and_four_origin_layout_are_mandatory():
    reference = _reference()
    direct = _constant_field([0.0, 0.0])
    reconstructed = _constant_field([1.0, 0.0])
    with pytest.raises(ValueError, match="equal length"):
        fit_alias_directions(
            reference,
            [direct, direct],
            [reconstructed],
            minimum_count=1,
            minimum_direction_norm=1e-12,
        )

    bad = _field(np.zeros((3, 1, 2, 2, 2), dtype=np.float64))
    with pytest.raises(ValueError, match=r"layout \[4"):
        fit_alias_directions(
            reference,
            bad,
            reconstructed,
            minimum_count=1,
            minimum_direction_norm=1e-12,
        )


def test_precision_gram_schmidt_removes_direct_term_nuisance():
    reference = _reference()
    alias = AliasDirectionModel(
        directions=np.asarray([[[1.0, 1.0]]]) / np.sqrt(2.0),
        norms=np.asarray([[np.sqrt(2.0)]]),
        counts=np.asarray([[100]]),
        minimum_count=10,
        minimum_direction_norm=1e-12,
    )
    nuisance = AliasDirectionModel(
        directions=np.asarray([[[1.0, 0.0]]]),
        norms=np.asarray([[3.0]]),
        counts=np.asarray([[80]]),
        minimum_count=10,
        minimum_direction_norm=1e-12,
    )
    orthogonal, audit = orthogonalize_alias_against_nuisance(
        reference,
        alias,
        nuisance,
        minimum_direction_norm=1e-10,
    )
    np.testing.assert_allclose(orthogonal.directions, [[[0.0, 1.0]]])
    np.testing.assert_allclose(orthogonal.norms, [[1.0]])
    np.testing.assert_array_equal(orthogonal.counts, [[80]])
    np.testing.assert_allclose(audit.alias_nuisance_cosine, [[1.0 / np.sqrt(2.0)]])
    np.testing.assert_allclose(audit.retained_norm_fraction, [[1.0 / np.sqrt(2.0)]])

    nuisance_only = score_alias_direction(
        reference,
        orthogonal,
        _constant_field([50.0, 0.0]),
        alpha=0.9,
    )
    alias_only = score_alias_direction(
        reference,
        orthogonal,
        _constant_field([0.0, 4.0]),
        alpha=0.9,
    )
    assert nuisance_only.score == 0.0
    assert alias_only.score == pytest.approx(4.0)


def test_collinear_alias_and_nuisance_is_an_explicit_failure():
    reference = _reference()
    common = AliasDirectionModel(
        directions=np.asarray([[[1.0, 0.0]]]),
        norms=np.asarray([[2.0]]),
        counts=np.asarray([[50]]),
        minimum_count=5,
        minimum_direction_norm=1e-12,
    )
    with pytest.raises(ValueError, match="nuisance-orthogonal"):
        orthogonalize_alias_against_nuisance(
            reference,
            common,
            common,
            minimum_direction_norm=1e-8,
        )


def test_joint_fit_uses_common_triple_mask_and_projects_matched_direct_effect():
    reference = _reference()
    base = _constant_field([0.0, 0.0], height=1, width=3)
    direct = _constant_field([2.0, 0.0], height=1, width=3)
    reconstructed = _constant_field([3.0, 1.0], height=1, width=3)
    # Remove one location only from R.  The same common mask must govern both
    # R-B and B-x estimates, leaving 4 origins * 2 positions = 8 samples.
    reconstructed_valid = np.ones(reconstructed.valid.shape, dtype=bool)
    reconstructed_valid[..., 2] = False
    reconstructed = _field(
        reconstructed.shape,
        reconstructed.logtrace,
        reconstructed_valid,
    )
    model = fit_alias_directions(
        reference,
        direct,
        reconstructed,
        base_fields=base,
        nuisance_projection=True,
        minimum_count=8,
        minimum_direction_norm=1e-12,
        minimum_retained_fraction=0.5,
    )
    np.testing.assert_allclose(model.directions, [[[0.0, 1.0]]], atol=1e-12)
    np.testing.assert_allclose(model.raw_alias_norms, [[np.sqrt(2.0)]])
    np.testing.assert_allclose(model.nuisance_norms, [[2.0]])
    np.testing.assert_allclose(model.retained_norm_fraction, [[1.0 / np.sqrt(2.0)]])
    np.testing.assert_allclose(model.orthogonality_error, 0.0, atol=1e-15)
    np.testing.assert_array_equal(model.counts, [[8]])
