import numpy as np
import pytest

from cyclo_pilot.lpics import patch_cvar
from cyclo_pilot.lpics_density import (
    PatchCalibration,
    ReferenceDensity,
    all_origin_patch_cvar,
    assign_context_bins,
    fit_patch_calibration,
    fit_reference_density,
    score_conformal_patches,
    spectrum_shape_context,
)


def _reference_arrays():
    # Layout is [bands,cells,2].  Each half has variation in both coordinates,
    # so trace-preserving shrinkage produces strictly positive covariances.
    shape = np.asarray(
        [
            [
                [-2.0, -0.5],
                [-1.0, 0.7],
                [-0.2, -0.1],
                [0.8, 1.0],
                [2.0, -0.8],
                [3.0, 0.9],
                [3.8, -0.2],
                [5.0, 1.2],
            ],
            [
                [4.0, 0.0],
                [3.0, 1.1],
                [2.2, -0.3],
                [1.0, 0.8],
                [-1.0, -0.6],
                [-2.0, 1.3],
                [-3.1, -0.4],
                [-4.0, 0.6],
            ],
        ],
        dtype=np.float64,
    )
    context = np.asarray(
        [
            [-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0],
            [-8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0],
        ],
        dtype=np.float64,
    )
    valid = np.ones(context.shape, dtype=bool)
    return shape, context, valid


def test_spectrum_to_alr_shape_and_logtrace_without_hidden_floor():
    spectrum = np.asarray(
        [
            [[0.1, 0.2, 0.7], [0.2, 0.3, 0.5]],
            [[0.25, 0.25, 0.5], [np.nan, np.nan, np.nan]],
        ]
    )
    trace = np.asarray([[2.0, 4.0], [8.0, np.nan]])
    valid = np.asarray([[True, True], [True, False]])
    converted = spectrum_shape_context(spectrum, trace, valid=valid)

    np.testing.assert_allclose(converted.shape[0, 0], [np.log(7.0), np.log(2.0)])
    np.testing.assert_allclose(converted.logtrace[0], np.log([2.0, 4.0]))
    assert np.all(np.isnan(converted.shape[1, 1]))
    assert np.isnan(converted.logtrace[1, 1])
    assert not converted.shape.flags.writeable

    zero_eigenvalue = np.asarray([[[0.0, 0.4, 0.6]]])
    with pytest.raises(ValueError, match="strictly positive"):
        spectrum_shape_context(zero_eigenvalue, np.ones((1, 1)), valid=None)


def test_context_bin_edges_belong_to_right_bin():
    edges = np.asarray(
        [
            [-np.inf, -1.0, 2.0, np.inf],
            [-np.inf, 0.0, 5.0, np.inf],
        ]
    )
    context = np.asarray(
        [
            [-2.0, -1.0, 1.999, 2.0, 9.0],
            [-3.0, 0.0, 4.999, 5.0, 8.0],
        ]
    )
    assigned = assign_context_bins(context, edges)
    np.testing.assert_array_equal(assigned[0], [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(assigned[1], [0, 1, 1, 2, 2])


def test_reference_fit_is_positive_definite_and_trace_preserving():
    shape, context, valid = _reference_arrays()
    reference = fit_reference_density(
        shape,
        context,
        valid=valid,
        n_context_bins=2,
        shrinkage=0.25,
        minimum_count=4,
        quantile_method="linear",
    )
    np.testing.assert_array_equal(reference.counts, np.full((2, 2), 4))
    assert np.all(np.linalg.eigvalsh(reference.covariances) > 0.0)

    # Reconstruct the unshrunk covariance and verify that the shrinkage did
    # not inject or remove total coordinate variance.
    bins = assign_context_bins(context, reference.context_edges)
    for band in range(2):
        for context_bin in range(2):
            cell = shape[band, bins[band] == context_bin]
            empirical = np.cov(cell, rowvar=False, ddof=1)
            assert np.trace(reference.covariances[band, context_bin]) == pytest.approx(
                np.trace(empirical)
            )
            inverse_product = (
                reference.covariances[band, context_bin]
                @ reference.precisions[band, context_bin]
            )
            np.testing.assert_allclose(inverse_product, np.eye(2), atol=1e-12)


def test_reference_rejects_degenerate_shape_cell_instead_of_adding_a_floor():
    shape = np.zeros((1, 6, 2), dtype=np.float64)
    context = np.arange(6, dtype=np.float64)[None, :]
    with pytest.raises(ValueError, match="degenerate"):
        fit_reference_density(
            shape,
            context,
            valid=None,
            n_context_bins=1,
            shrinkage=0.5,
            minimum_count=2,
            quantile_method="linear",
        )


def test_conformal_ties_use_greater_or_equal_count():
    reference = ReferenceDensity(
        context_edges=np.asarray([[-np.inf, np.inf]]),
        means=np.zeros((1, 1, 2), dtype=np.float64),
        covariances=np.eye(2, dtype=np.float64)[None, None],
        precisions=np.eye(2, dtype=np.float64)[None, None],
        counts=np.asarray([[2]], dtype=np.int64),
        shrinkage=0.5,
    )
    # Directly construct a valid, sorted cell to isolate the exact conformal
    # tie convention from floating-point Mahalanobis recomputation.
    calibration = PatchCalibration(
        sorted_distances=np.asarray([0.5, 1.0, 1.0, 4.0]),
        offsets=np.asarray([0, 4], dtype=np.int64),
        n_bands=1,
        n_context_bins=1,
    )

    # Integer locations under an identity precision give exactly represented
    # squared Mahalanobis radii 1 and 4.
    test_shape = np.asarray([[[1.0, 0.0], [2.0, 0.0]]])
    test_context = np.zeros((1, 2), dtype=np.float64)
    scored = score_conformal_patches(
        reference,
        calibration,
        test_shape,
        test_context,
        valid=None,
    )
    np.testing.assert_allclose(scored.mahalanobis_squared, [[1.0, 4.0]])
    # At d=1, the two tied 1s and the 4 are included: (1+3)/(4+1)=4/5.
    # At d=4, the tied 4 is included: (1+1)/(4+1)=2/5.
    np.testing.assert_allclose(scored.p_values, [[0.8, 0.4]])
    np.testing.assert_allclose(scored.surprisal, -np.log([[0.8, 0.4]]))


def test_calibration_records_every_cell_distance_and_is_read_only():
    shape, context, valid = _reference_arrays()
    reference = fit_reference_density(
        shape,
        context,
        valid=valid,
        n_context_bins=2,
        shrinkage=0.2,
        minimum_count=4,
        quantile_method="linear",
    )
    calibration = fit_patch_calibration(
        reference,
        shape,
        context,
        valid=valid,
        minimum_count=4,
    )
    np.testing.assert_array_equal(calibration.counts, np.full((2, 2), 4))
    assert calibration.sorted_distances.size == shape.shape[0] * shape.shape[1]
    assert not calibration.sorted_distances.flags.writeable
    for band in range(2):
        for context_bin in range(2):
            cell = calibration.distances_for(band, context_bin)
            assert np.all(np.diff(cell) >= 0.0)


def test_all_origin_cvar_pools_the_complete_score_set_and_is_permutation_invariant():
    scores = np.asarray(
        [
            [[1.0, 5.0, 2.0]],
            [[3.0, 7.0, 0.0]],
            [[6.0, 4.0, 8.0]],
            [[9.0, 2.5, 1.5]],
        ]
    )
    expected = patch_cvar(scores.reshape(-1), alpha=0.75)
    observed = all_origin_patch_cvar(scores, valid=None, alpha=0.75)
    shuffled = scores[[2, 0, 3, 1]][..., [2, 0, 1]]
    shuffled_observed = all_origin_patch_cvar(
        shuffled,
        valid=None,
        alpha=0.75,
    )
    assert observed == pytest.approx(expected)
    assert shuffled_observed == pytest.approx(expected)

    with pytest.raises(ValueError, match="four origins"):
        all_origin_patch_cvar(scores[:3], valid=None, alpha=0.75)


def test_invalid_entries_are_excluded_but_each_origin_must_contribute():
    scores = np.arange(12, dtype=np.float64).reshape(4, 3)
    valid = np.ones_like(scores, dtype=bool)
    valid[0, 0] = False
    assert all_origin_patch_cvar(scores, valid=valid, alpha=0.5) == pytest.approx(
        patch_cvar(scores[valid], alpha=0.5)
    )
    valid[2] = False
    with pytest.raises(ValueError, match="each of the four origins"):
        all_origin_patch_cvar(scores, valid=valid, alpha=0.5)


def test_scoring_rejects_corrupt_calibration_and_reference_state():
    reference = ReferenceDensity(
        context_edges=np.asarray([[-np.inf, np.inf]]),
        means=np.zeros((1, 1, 2), dtype=np.float64),
        covariances=np.eye(2, dtype=np.float64)[None, None],
        precisions=np.eye(2, dtype=np.float64)[None, None],
        counts=np.asarray([[2]], dtype=np.int64),
        shrinkage=0.5,
    )
    shape = np.zeros((1, 1, 2), dtype=np.float64)
    context = np.zeros((1, 1), dtype=np.float64)
    negative_calibration = PatchCalibration(
        sorted_distances=np.asarray([-1.0, 1.0]),
        offsets=np.asarray([0, 2], dtype=np.int64),
        n_bands=1,
        n_context_bins=1,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        score_conformal_patches(
            reference,
            negative_calibration,
            shape,
            context,
            valid=None,
        )

    wrong_precision = ReferenceDensity(
        context_edges=reference.context_edges,
        means=reference.means,
        covariances=reference.covariances,
        precisions=(2.0 * np.eye(2))[None, None],
        counts=reference.counts,
        shrinkage=reference.shrinkage,
    )
    valid_calibration = PatchCalibration(
        sorted_distances=np.asarray([0.0, 1.0]),
        offsets=np.asarray([0, 2], dtype=np.int64),
        n_bands=1,
        n_context_bins=1,
    )
    with pytest.raises(ValueError, match="must be inverses"):
        score_conformal_patches(
            wrong_precision,
            valid_calibration,
            shape,
            context,
            valid=None,
        )
