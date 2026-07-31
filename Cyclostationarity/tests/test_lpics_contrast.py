import numpy as np
import pytest

from cyclo_pilot.lpics_contrast import (
    DegenerateContrastError,
    binary_auc,
    expand_image_phase_pairs,
    fit_paired_fisher,
    fixed_higher_quantile,
    paired_win_rate,
    score_descriptors,
)


def _fit_example():
    rng = np.random.default_rng(731)
    baseline = rng.normal(size=(240, 3))
    displacement = np.asarray([1.25, -0.6, 0.3])
    phases = baseline[:, None, :] + displacement[None, None, :]
    phases = np.broadcast_to(phases, (240, 4, 3)).copy()
    phases += 0.08 * rng.normal(size=phases.shape)
    model = fit_paired_fisher(
        baseline,
        phases,
        shrinkage=0.15,
        ridge=1e-8,
        scale_floor=1e-10,
        degeneracy_tolerance=1e-12,
    )
    return baseline, phases, displacement, model


def test_pair_expansion_is_image_major_phase_minor_and_balanced():
    baseline = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    phases = np.asarray(
        [
            [[11.0, 12.0], [13.0, 14.0], [15.0, 16.0]],
            [[21.0, 22.0], [23.0, 24.0], [25.0, 26.0]],
        ]
    )
    negative, positive = expand_image_phase_pairs(baseline, phases)
    np.testing.assert_array_equal(
        negative,
        [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0],
         [3.0, 4.0], [3.0, 4.0], [3.0, 4.0]],
    )
    np.testing.assert_array_equal(positive, phases.reshape(6, 2))
    assert not negative.flags.writeable
    assert not positive.flags.writeable

    with pytest.raises(ValueError, match="same images"):
        expand_image_phase_pairs(baseline, phases[:1])
    with pytest.raises(ValueError, match="same fixed dimension"):
        expand_image_phase_pairs(baseline, np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="baseline_descriptors"):
        expand_image_phase_pairs(np.zeros((2, 3, 2)), phases)


def test_fisher_recovers_the_injected_raw_descriptor_direction():
    baseline, phases, displacement, model = _fit_example()
    # The model direction is in standardized coordinates.  Dividing by its
    # stored scale gives the corresponding coefficient in raw coordinates.
    raw_coefficient = model.direction / model.scale
    cosine = float(
        raw_coefficient @ displacement
        / (np.linalg.norm(raw_coefficient) * np.linalg.norm(displacement))
    )
    assert cosine > 0.97
    assert np.mean(model.score(phases)) > np.mean(model.score(baseline))
    assert model.n_pairs == baseline.shape[0] * phases.shape[1]


def test_identical_paired_classes_are_an_explicit_failure():
    rng = np.random.default_rng(9)
    baseline = rng.normal(size=(12, 4))
    phases = np.broadcast_to(baseline[:, None, :], (12, 3, 4)).copy()
    with pytest.raises(DegenerateContrastError, match="indistinguishable"):
        fit_paired_fisher(
            baseline,
            phases,
            shrinkage=0.2,
            ridge=1e-8,
            scale_floor=1e-10,
            degeneracy_tolerance=1e-12,
        )


def test_shrinkage_makes_a_rank_deficient_covariance_positive_definite():
    t = np.linspace(-2.0, 2.0, 20)
    baseline = t[:, None] * np.asarray([[1.0, 2.0, -1.0, 0.5]])
    phases = np.broadcast_to(baseline[:, None, :], (20, 2, 4)).copy()
    phases += np.asarray([0.8, -0.2, 0.1, 0.0])[None, None, :]
    model = fit_paired_fisher(
        baseline,
        phases,
        shrinkage=0.25,
        ridge=0.0,
        scale_floor=1e-10,
        degeneracy_tolerance=1e-12,
    )
    assert np.all(np.linalg.eigvalsh(model.pooled_covariance) > 0.0)
    assert not model.center.flags.writeable
    assert not model.scale.flags.writeable
    assert not model.direction.flags.writeable
    assert not model.pooled_covariance.flags.writeable


def test_auc_and_paired_wins_assign_exact_ties_half_credit():
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.0, 1.0, 1.0, 2.0])
    assert binary_auc(labels, scores, positive_label=1) == pytest.approx(0.875)
    assert binary_auc(labels, np.ones(4), positive_label=1) == pytest.approx(0.5)
    assert paired_win_rate(
        np.asarray([2.0, 1.0, 0.0]),
        np.asarray([1.0, 1.0, 2.0]),
    ) == pytest.approx(0.5)


def test_fixed_higher_quantile_has_no_interpolation():
    values = np.asarray([3.0, 0.0, 2.0, 1.0])
    assert fixed_higher_quantile(values, quantile=0.0) == 0.0
    assert fixed_higher_quantile(values, quantile=0.5) == 2.0
    assert fixed_higher_quantile(values, quantile=0.75) == 3.0
    assert fixed_higher_quantile(values, quantile=1.0) == 3.0


def test_score_is_affine_and_functional_wrapper_matches_method():
    _, _, _, model = _fit_example()
    x = np.asarray([0.2, -1.0, 0.4])
    y = np.asarray([1.4, 0.5, -0.7])
    weight = 0.37
    mixture = weight * x + (1.0 - weight) * y
    expected = weight * model.score(x) + (1.0 - weight) * model.score(y)
    assert model.score(mixture) == pytest.approx(expected)
    np.testing.assert_allclose(
        score_descriptors(model, np.stack((x, y))),
        model.score(np.stack((x, y))),
    )
