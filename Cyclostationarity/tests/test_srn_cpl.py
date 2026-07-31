from itertools import combinations

import numpy as np
import pytest
from scipy.stats import multivariate_t, t

from cyclo_pilot.lpics import HAAR_2X2, haar_range_null
from cyclo_pilot.srn_cpl import (
    NULL_INDICES,
    FixedDfStudentTModel,
    conditional_univariate_parameters,
    conditional_univariate_statistics,
    evaluate_null_baselines,
    evaluate_univariate_student_t,
    fit_fixed_df_student_t,
    haar_range_null_joint,
    marginal_univariate_statistics,
    multivariate_student_t_log_likelihood,
)


def _known_model(*, scale_floor=1e-10):
    location = np.asarray((0.5, -0.3, 0.8, 0.2), dtype=np.float64)
    factor = np.asarray(
        (
            (1.3, 0.0, 0.0, 0.0),
            (0.7, 0.9, 0.0, 0.0),
            (-0.4, 0.25, 0.8, 0.0),
            (0.35, -0.2, 0.3, 0.7),
        ),
        dtype=np.float64,
    )
    return FixedDfStudentTModel(
        location=location,
        scatter=factor @ factor.T,
        degrees_of_freedom=7.0,
        shrinkage=0.1,
        scale_floor=scale_floor,
    )


def _sample_multivariate_t(rng, count, location, scatter, degrees):
    precision = rng.gamma(degrees / 2.0, 2.0 / degrees, size=count)
    gaussian = rng.multivariate_normal(
        np.zeros(location.size), scatter, size=count
    )
    return location + gaussian / np.sqrt(precision)[:, None]


def test_haar_joint_reuses_project_range_null_convention_and_energy():
    lifted = np.arange(5 * 7 * 4, dtype=np.float32).reshape(5, 7, 4)
    expected_range, expected_null = haar_range_null(lifted)
    joint = haar_range_null_joint(lifted)
    assert joint.shape == (5, 7, 4)
    assert joint.dtype == np.float64
    np.testing.assert_allclose(joint[..., 0], expected_range)
    np.testing.assert_allclose(joint[..., 1:], expected_null)
    np.testing.assert_allclose(joint, lifted @ HAAR_2X2.T)
    np.testing.assert_allclose(
        np.sum(joint**2, axis=-1), np.sum(lifted**2, axis=-1)
    )


def test_fixed_df_em_is_deterministic_robust_fp64_and_audited():
    rng = np.random.default_rng(601)
    location = np.asarray((0.4, -0.7, 1.1, 0.2))
    factor = np.asarray(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.3, 0.8, 0.0, 0.0),
            (-0.2, 0.1, 0.7, 0.0),
            (0.15, -0.25, 0.2, 0.6),
        )
    )
    inliers = _sample_multivariate_t(
        rng, 1200, location, factor @ factor.T, 6.0
    )
    outliers = np.tile(np.asarray((35.0, -40.0, 30.0, 45.0)), (12, 1))
    samples = np.concatenate((inliers, outliers), axis=0).astype(np.float32)
    kwargs = dict(
        degrees_of_freedom=6.0,
        shrinkage=0.08,
        scale_floor=1e-8,
        maximum_iterations=400,
        relative_tolerance=1e-9,
    )
    first = fit_fixed_df_student_t(samples, **kwargs)
    second = fit_fixed_df_student_t(samples, **kwargs)

    assert first.location.dtype == np.float64
    assert first.scatter.dtype == np.float64
    assert not first.location.flags.writeable
    assert not first.scatter.flags.writeable
    np.testing.assert_array_equal(first.location, second.location)
    np.testing.assert_array_equal(first.scatter, second.scatter)
    assert first.fit_audit is not None
    assert first.fit_audit.converged
    assert first.fit_audit.iterations < 400
    assert first.fit_audit.log_likelihood_history.shape == (
        first.fit_audit.iterations + 1,
    )
    assert first.fit_audit.relative_change_history.shape == (
        first.fit_audit.iterations,
    )
    assert first.fit_audit.minimum_latent_weight > 0.0
    assert first.fit_audit.maximum_latent_weight <= (6.0 + 4.0) / 6.0
    assert first.fit_audit.minimum_scatter_eigenvalue > 0.0
    assert np.isfinite(first.fit_audit.scatter_condition_number)
    assert first.fit_audit.maximum_trace_shrinkage_relative_error < 1e-12

    # The repeated extreme contamination pulls the ordinary mean far away;
    # fixed-df latent precision weighting retains a robust center.
    robust_error = np.linalg.norm(first.location - location)
    mean_error = np.linalg.norm(np.mean(samples, axis=0) - location)
    assert robust_error < 0.25 * mean_error


def test_joint_log_likelihood_matches_scipy_parameterization():
    rng = np.random.default_rng(602)
    model = _known_model()
    samples = rng.normal(size=(17, 4))
    actual = multivariate_student_t_log_likelihood(samples, model)
    expected = float(
        np.sum(
            multivariate_t.logpdf(
                samples,
                loc=model.location,
                shape=model.scatter,
                df=model.degrees_of_freedom,
            )
        )
    )
    assert actual == pytest.approx(expected, abs=1e-12)


def test_arbitrary_conditional_parameters_match_closed_form():
    model = _known_model()
    joint = np.asarray(
        (
            (0.1, np.nan, -0.2, 0.7),
            (1.4, np.nan, 0.5, -0.8),
        )
    )
    target = 1
    context = (0, 2, 3)
    result = conditional_univariate_parameters(
        model,
        joint,
        target_index=target,
        conditioning_indices=context,
    )

    context_array = np.asarray(context)
    sigma_xx = model.scatter[np.ix_(context_array, context_array)]
    sigma_xy = model.scatter[context_array, target]
    regression = np.linalg.solve(sigma_xx, sigma_xy)
    centered = joint[:, context_array] - model.location[context_array]
    expected_location = model.location[target] + centered @ regression
    delta = np.einsum(
        "ni,ij,nj->n",
        centered,
        np.linalg.inv(sigma_xx),
        centered,
    )
    schur = model.scatter[target, target] - sigma_xy @ regression
    expected_scale = np.sqrt(
        (model.degrees_of_freedom + delta)
        / (model.degrees_of_freedom + len(context))
        * schur
    )
    np.testing.assert_allclose(result.location, expected_location, atol=1e-13)
    np.testing.assert_allclose(result.raw_scale, expected_scale, atol=1e-13)
    np.testing.assert_allclose(result.scale, expected_scale, atol=1e-13)
    assert result.degrees_of_freedom == 10.0
    assert result.target_index == target
    assert result.conditioning_indices == context


def test_every_conditioning_subset_matches_joint_over_context_density_ratio():
    rng = np.random.default_rng(605)
    model = _known_model()
    joint = rng.normal(size=(3, 4))
    for target in range(4):
        available = tuple(index for index in range(4) if index != target)
        for context_size in range(4):
            for context in combinations(available, context_size):
                result = conditional_univariate_statistics(
                    model,
                    joint,
                    target_index=target,
                    conditioning_indices=context,
                    pit_boundary_tolerance=1e-12,
                )
                if context:
                    joint_indices = (target,) + context
                    numerator = multivariate_t.logpdf(
                        joint[:, joint_indices],
                        loc=model.location[list(joint_indices)],
                        shape=model.scatter[np.ix_(joint_indices, joint_indices)],
                        df=model.degrees_of_freedom,
                    )
                    denominator = multivariate_t.logpdf(
                        joint[:, context],
                        loc=model.location[list(context)],
                        shape=model.scatter[np.ix_(context, context)],
                        df=model.degrees_of_freedom,
                    )
                    expected_nll = -(numerator - denominator)
                else:
                    expected_nll = -t.logpdf(
                        joint[:, target],
                        loc=model.location[target],
                        scale=np.sqrt(model.scatter[target, target]),
                        df=model.degrees_of_freedom,
                    )
                np.testing.assert_allclose(result.nll, expected_nll, atol=2e-12)


def test_conditional_parameters_cannot_read_the_masked_target():
    rng = np.random.default_rng(603)
    model = _known_model()
    joint = rng.normal(size=(4, 5, 4))
    target = 2
    conditioning = (0, 1, 3)
    baseline = conditional_univariate_parameters(
        model,
        joint,
        target_index=target,
        conditioning_indices=conditioning,
    )
    changed = joint.copy()
    changed[..., target] = np.nan
    masked = conditional_univariate_parameters(
        model,
        changed,
        target_index=target,
        conditioning_indices=conditioning,
    )
    np.testing.assert_array_equal(masked.location, baseline.location)
    np.testing.assert_array_equal(masked.scale, baseline.scale)

    with pytest.raises(ValueError, match="cannot appear"):
        conditional_univariate_parameters(
            model,
            joint,
            target_index=target,
            conditioning_indices=(0, target),
        )


def test_nll_and_pit_match_scipy_and_keep_invalid_rows_masked():
    model = _known_model()
    joint = np.asarray(
        (
            (0.1, -0.5, 0.4, 0.8),
            (np.nan, np.nan, np.nan, np.nan),
            (1.3, 0.2, -0.4, -0.7),
        )
    )
    valid = np.asarray((True, False, True))
    statistics = conditional_univariate_statistics(
        model,
        joint,
        target_index=3,
        conditioning_indices=(0, 1),
        valid=valid,
        pit_boundary_tolerance=1e-12,
    )
    selected = valid
    standardized = (
        joint[selected, 3] - statistics.parameters.location[selected]
    ) / statistics.parameters.scale[selected]
    expected_nll = -t.logpdf(
        standardized,
        df=statistics.parameters.degrees_of_freedom,
    ) + np.log(statistics.parameters.scale[selected])
    expected_pit = t.cdf(
        standardized, df=statistics.parameters.degrees_of_freedom
    )
    np.testing.assert_allclose(statistics.nll[selected], expected_nll, atol=1e-13)
    np.testing.assert_allclose(statistics.pit[selected], expected_pit, atol=1e-14)
    assert np.isnan(statistics.nll[1])
    assert np.isnan(statistics.pit[1])
    assert not statistics.parameters.valid[1]


def test_marginal_baseline_uses_only_target_marginal():
    model = _known_model()
    joint = np.asarray(
        (
            (100.0, -0.1, -4.0, 9.0),
            (-200.0, 0.5, 8.0, -12.0),
        )
    )
    result = marginal_univariate_statistics(
        model,
        joint,
        target_index=1,
        pit_boundary_tolerance=1e-12,
    )
    np.testing.assert_allclose(result.parameters.location, model.location[1])
    np.testing.assert_allclose(
        result.parameters.scale, np.sqrt(model.scatter[1, 1])
    )
    assert result.parameters.degrees_of_freedom == model.degrees_of_freedom
    expected = -t.logpdf(
        joint[:, 1],
        df=model.degrees_of_freedom,
        loc=model.location[1],
        scale=np.sqrt(model.scatter[1, 1]),
    )
    np.testing.assert_allclose(result.nll, expected, atol=1e-13)


def test_three_null_baselines_isolate_incremental_range_information():
    rng = np.random.default_rng(604)
    model = _known_model()
    joint = rng.normal(size=(2, 6, 4))
    changed_range = joint.copy()
    changed_range[..., 0] += 5.0
    baseline = evaluate_null_baselines(
        model, joint, pit_boundary_tolerance=1e-12
    )
    changed = evaluate_null_baselines(
        model, changed_range, pit_boundary_tolerance=1e-12
    )

    for field in (baseline.marginal, baseline.null_only, baseline.full):
        assert field.location.shape == (2, 6, 3)
        assert field.nll.shape == (2, 6, 3)
        assert field.pit.shape == (2, 6, 3)
        assert field.valid.shape == (2, 6, 3)
        assert not field.location.flags.writeable
    np.testing.assert_array_equal(
        baseline.marginal.degrees_of_freedom,
        np.full(3, model.degrees_of_freedom),
    )
    np.testing.assert_array_equal(
        baseline.null_only.degrees_of_freedom,
        np.full(3, model.degrees_of_freedom + 2),
    )
    np.testing.assert_array_equal(
        baseline.full.degrees_of_freedom,
        np.full(3, model.degrees_of_freedom + 3),
    )

    # Marginal and null-only objects do not contain range information.
    np.testing.assert_array_equal(
        baseline.marginal.location, changed.marginal.location
    )
    np.testing.assert_array_equal(
        baseline.null_only.location, changed.null_only.location
    )
    np.testing.assert_array_equal(baseline.null_only.scale, changed.null_only.scale)
    np.testing.assert_array_equal(baseline.null_only.nll, changed.null_only.nll)
    # The full object does use range, so this perturbation must be visible.
    assert not np.allclose(baseline.full.location, changed.full.location)
    assert not np.allclose(baseline.full.nll, changed.full.nll)


def test_scale_floor_and_unclipped_pit_saturation_are_audited():
    model = FixedDfStudentTModel(
        location=np.zeros(4),
        scatter=np.diag((1.0, 1e-20, 0.8, 0.6)),
        degrees_of_freedom=5.0,
        shrinkage=0.2,
        scale_floor=1e-4,
    )
    joint = np.zeros((3, 4), dtype=np.float64)
    parameters = conditional_univariate_parameters(
        model,
        joint,
        target_index=1,
        conditioning_indices=(),
    )
    np.testing.assert_allclose(parameters.raw_scale, 1e-10)
    np.testing.assert_allclose(parameters.scale, 1e-4)
    assert parameters.scale_audit.floor_count == 3
    assert parameters.scale_audit.valid_count == 3

    # These finite residuals would overflow under a direct z**2 NLL formula.
    target = np.asarray((-1e300, 0.0, 1e300))
    statistics = evaluate_univariate_student_t(
        target,
        parameters,
        pit_boundary_tolerance=1e-12,
    )
    assert statistics.pit[0] == 0.0
    assert statistics.pit[2] == 1.0
    assert statistics.pit_audit.exact_zero_count == 1
    assert statistics.pit_audit.exact_one_count == 1
    assert statistics.pit_audit.near_zero_count == 1
    assert statistics.pit_audit.near_one_count == 1
    assert np.all(np.isfinite(statistics.nll))


def test_fit_and_conditional_validation_fail_closed():
    samples = np.ones((8, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="positive"):
        fit_fixed_df_student_t(
            samples,
            degrees_of_freedom=0.0,
            shrinkage=0.1,
            scale_floor=1e-6,
            maximum_iterations=10,
            relative_tolerance=1e-6,
        )
    for unrepresentable_floor in (1e-300, 1e200):
        with pytest.raises(ValueError, match="squared"):
            fit_fixed_df_student_t(
                samples,
                degrees_of_freedom=5.0,
                shrinkage=0.1,
                scale_floor=unrepresentable_floor,
                maximum_iterations=10,
                relative_tolerance=1e-6,
            )
    # Student-t scatter and likelihood remain well-defined below df=2 even
    # though the distribution then has no finite covariance.
    heavy_tail = fit_fixed_df_student_t(
        samples,
        degrees_of_freedom=1.0,
        shrinkage=0.1,
        scale_floor=1e-6,
        maximum_iterations=10,
        relative_tolerance=1e-10,
    )
    assert heavy_tail.fit_audit is not None
    assert heavy_tail.fit_audit.converged
    assert heavy_tail.fit_audit.scatter_eigenvalue_floor_count > 0
    assert heavy_tail.fit_audit.total_eigenvalue_floor_trace_inflation > 0.0
    assert (
        heavy_tail.fit_audit.maximum_eigenvalue_floor_relative_trace_inflation
        == pytest.approx(1.0)
    )
    np.testing.assert_allclose(np.diag(heavy_tail.scatter), 1e-12)
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_fixed_df_student_t(
            np.arange(40, dtype=np.float64).reshape(10, 4),
            degrees_of_freedom=5.0,
            shrinkage=0.1,
            scale_floor=1e-8,
            maximum_iterations=1,
            relative_tolerance=1e-30,
        )
    nonconverged = fit_fixed_df_student_t(
        np.arange(40, dtype=np.float64).reshape(10, 4),
        degrees_of_freedom=5.0,
        shrinkage=0.1,
        scale_floor=1e-8,
        maximum_iterations=1,
        relative_tolerance=1e-30,
        raise_on_nonconvergence=False,
    )
    assert nonconverged.fit_audit is not None
    assert not nonconverged.fit_audit.converged
    with pytest.raises(ValueError, match="conditioning coordinates"):
        conditional_univariate_parameters(
            _known_model(),
            np.asarray(((np.nan, 0.0, 0.0, 0.0),)),
            target_index=1,
            conditioning_indices=(0, 2),
        )


@pytest.mark.parametrize("target", NULL_INDICES)
def test_each_null_can_be_targeted_with_arbitrary_conditioning(target):
    model = _known_model()
    joint = np.arange(28, dtype=np.float64).reshape(7, 4) / 10.0
    conditioning = tuple(index for index in range(4) if index != target)
    result = conditional_univariate_statistics(
        model,
        joint,
        target_index=target,
        conditioning_indices=conditioning,
        pit_boundary_tolerance=1e-10,
    )
    assert result.nll.shape == (7,)
    assert result.pit.shape == (7,)
    assert np.all(np.isfinite(result.nll))
    assert np.all((result.pit >= 0.0) & (result.pit <= 1.0))
