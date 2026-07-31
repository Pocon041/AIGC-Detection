import numpy as np
import pytest

from cyclo_pilot.lpics import (
    HAAR_2X2,
    haar_range_null,
    local_covariance_3x3,
    patch_cvar,
    phase_origin_permutation,
    polyphase_lift_2x2,
    trace_normalized_spectrum,
    trace_preserving_shrinkage,
    transform_phase_origin,
)


ORIGINS = ((0, 0), (0, 1), (1, 0), (1, 1))


def test_constant_and_linear_images_have_expected_haar_null_coordinates():
    constant = np.full((12, 14), 7.0)
    lifted_constant = polyphase_lift_2x2(constant, boundary="error")
    range_constant, null_constant = haar_range_null(lifted_constant)
    np.testing.assert_allclose(range_constant, 14.0)
    np.testing.assert_allclose(null_constant, 0.0)

    yy, xx = np.mgrid[:12, :14]
    linear = 5.0 + 2.0 * yy + 3.0 * xx
    lifted_linear = polyphase_lift_2x2(linear, boundary="error")
    _, null_linear = haar_range_null(lifted_linear)
    np.testing.assert_allclose(null_linear[..., 0], -3.0)
    np.testing.assert_allclose(null_linear[..., 1], -2.0)
    np.testing.assert_allclose(null_linear[..., 2], 0.0)

    covariance = local_covariance_3x3(
        null_linear,
        boundary="wrap",
        shrinkage=0.25,
    )
    np.testing.assert_allclose(covariance, 0.0)
    summary = trace_normalized_spectrum(covariance)
    assert not np.any(summary.valid)
    assert np.all(np.isnan(summary.effective_rank))


def test_lift_wrap_boundary_keeps_all_samples_and_orthonormal_energy():
    image = np.arange(35, dtype=np.float64).reshape(5, 7)
    lifted = polyphase_lift_2x2(image, boundary="wrap")
    assert lifted.shape == (3, 4, 4)
    np.testing.assert_allclose(lifted[-1, -1], (34.0, 28.0, 6.0, 0.0))

    range_coefficient, null_coefficients = haar_range_null(lifted)
    transformed_energy = range_coefficient**2 + np.sum(
        null_coefficients**2,
        axis=-1,
    )
    np.testing.assert_allclose(
        transformed_energy,
        np.sum(lifted**2, axis=-1),
    )
    np.testing.assert_allclose(HAAR_2X2 @ HAAR_2X2.T, np.eye(4))


def test_phase_origin_permutations_are_reversible_and_composable():
    lifted = np.arange(4 * 5 * 4, dtype=np.float64).reshape(4, 5, 4)
    for first in ORIGINS:
        moved = transform_phase_origin(lifted, (0, 0), first)
        restored = transform_phase_origin(moved, first, (0, 0))
        np.testing.assert_array_equal(restored, lifted)
        expected = lifted[..., phase_origin_permutation((0, 0), first)]
        np.testing.assert_array_equal(moved, expected)

        for second in ORIGINS:
            direct = transform_phase_origin(lifted, (0, 0), second)
            composed = transform_phase_origin(moved, first, second)
            np.testing.assert_array_equal(composed, direct)


def test_shrinkage_preserves_trace_and_makes_positive_trace_covariance_pd():
    singular = np.asarray(
        (
            (4.0, 2.0, 0.0),
            (2.0, 1.0, 0.0),
            (0.0, 0.0, 0.0),
        )
    )
    shrunk = trace_preserving_shrinkage(singular, rho=0.2)
    np.testing.assert_allclose(np.trace(shrunk), np.trace(singular))
    np.testing.assert_allclose(shrunk, shrunk.T)
    assert np.min(np.linalg.eigvalsh(shrunk)) > 0.0

    rng = np.random.default_rng(120)
    field = rng.normal(size=(7, 9, 3))
    covariance = local_covariance_3x3(
        field,
        boundary="reflect",
        shrinkage=0.15,
    )
    assert covariance.shape == (7, 9, 3, 3)
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)

    summary = trace_normalized_spectrum(covariance)
    assert np.all(summary.valid)
    np.testing.assert_allclose(
        np.sum(summary.normalized_eigenvalues, axis=-1),
        1.0,
    )
    assert np.all(summary.effective_rank >= 1.0)
    assert np.all(summary.effective_rank <= 3.0 + 1e-12)
    assert np.all(np.isfinite(summary.logdet))


def test_local_null_covariance_spectrum_is_invariant_to_gauge_relabeling():
    rng = np.random.default_rng(121)
    image = rng.normal(size=(18, 22))
    canonical = polyphase_lift_2x2(
        image,
        origin=(0, 0),
        boundary="error",
    )
    spectra = []
    ranks = []
    logdets = []

    for origin in ORIGINS:
        lifted = transform_phase_origin(
            canonical,
            from_origin=(0, 0),
            to_origin=origin,
        )
        _, null = haar_range_null(lifted)
        covariance = local_covariance_3x3(
            null,
            boundary="wrap",
            shrinkage=0.2,
        )
        summary = trace_normalized_spectrum(covariance)
        assert np.all(summary.valid)
        spectra.append(summary.normalized_eigenvalues)
        ranks.append(summary.effective_rank)
        logdets.append(summary.logdet)

    for index in range(1, len(ORIGINS)):
        np.testing.assert_allclose(spectra[index], spectra[0], atol=1e-12)
        np.testing.assert_allclose(ranks[index], ranks[0], atol=1e-12)
        np.testing.assert_allclose(logdets[index], logdets[0], atol=1e-11)


def test_all_partition_origin_spectra_are_invariant_as_a_set_to_pixel_shift():
    rng = np.random.default_rng(122)
    image = rng.normal(size=(18, 22))

    def pooled_spectra(values):
        rows = []
        for origin in ORIGINS:
            lifted = polyphase_lift_2x2(
                values,
                origin=origin,
                boundary="wrap",
            )
            _, null = haar_range_null(lifted)
            covariance = local_covariance_3x3(
                null,
                boundary="wrap",
                shrinkage=0.2,
            )
            summary = trace_normalized_spectrum(covariance)
            rows.append(summary.normalized_eigenvalues.reshape(-1, 3))
        pooled = np.concatenate(rows, axis=0)
        # Lexicographic sorting removes the harmless origin/spatial
        # permutation induced by a circular pixel shift.
        order = np.lexsort((pooled[:, 2], pooled[:, 1], pooled[:, 0]))
        return pooled[order]

    baseline = pooled_spectra(image)
    for shift in ((1, 0), (0, 1), (1, 1)):
        shifted = np.roll(image, shift=shift, axis=(0, 1))
        np.testing.assert_allclose(pooled_spectra(shifted), baseline, atol=1e-11)


def test_patch_cvar_uses_fractional_upper_tail_mass():
    scores = np.asarray((1.0, 2.0, 3.0, 4.0))
    assert patch_cvar(scores, alpha=0.0) == pytest.approx(2.5)
    assert patch_cvar(scores, alpha=0.5) == pytest.approx(3.5)
    assert patch_cvar(scores, alpha=0.75) == pytest.approx(4.0)
    # Top 30% of four values has mass 1.2: all of 4 plus 0.2 of 3.
    assert patch_cvar(scores, alpha=0.7) == pytest.approx(23.0 / 6.0)


@pytest.mark.parametrize("alpha", (-0.1, 1.0))
def test_patch_cvar_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        patch_cvar(np.asarray((1.0, 2.0)), alpha=alpha)
