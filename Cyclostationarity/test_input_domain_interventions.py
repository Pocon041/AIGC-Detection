"""Synthetic, detector-free tests for CIMC input-domain interventions."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cyclo_pilot.input_domain_interventions import (
    DEFAULT_TRANSFORM_NAME,
    HAAR_NUMERIC_CONTROL_NAME,
    amplify_fine_and_middle,
    amplify_fine_scale,
    coefficient_energy,
    detail_energy_by_level,
    haar_decompose,
    haar_reconstruct,
    laplacian_decompose,
    laplacian_reconstruct,
    period2_phase_peak,
    redistribute_cross_scale_energy,
    redistribute_cross_scale_energy_global_rescale_numeric_control,
    smooth_range_preserving_compose,
    suppress_fine_and_middle,
    suppress_fine_scale,
    suppress_fine_scale_haar_numeric_control,
    synthetic_natural_style_probe,
    synthetic_probe_specification,
    translate_nonperiodic,
    translation_phase_audit,
)


def _natural_style_image(height: int = 96, width: int = 104) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.float64)
    x = xx / max(1.0, width - 1.0)
    y = yy / max(1.0, height - 1.0)
    image = (
        0.18
        + 0.31 * x
        + 0.17 * y
        + 0.11 * np.sin(2.0 * np.pi * (0.043 * xx + 0.019 * yy))
        + 0.07 * np.cos(2.0 * np.pi * (0.017 * xx - 0.031 * yy))
        + 0.23 * np.exp(-((x - 0.31) ** 2 + (y - 0.63) ** 2) / 0.018)
        - 0.13 * np.exp(-((x - 0.76) ** 2 + (y - 0.29) ** 2) / 0.031)
    )
    return np.stack((image, 0.83 * image + 0.04 * x, 0.71 * image + 0.06 * y), axis=-1)


@pytest.mark.parametrize("shape", [(32, 40), (31, 37), (33, 35, 3)])
@pytest.mark.parametrize("boundary", ["symmetric", "reflect"])
def test_default_laplacian_pyramid_has_exact_telescope_reconstruction(
    shape: tuple[int, ...], boundary: str
) -> None:
    rng = np.random.default_rng(2026073101)
    image = rng.normal(size=shape)

    pyramid = laplacian_decompose(image, levels=3, boundary=boundary)
    reconstructed = laplacian_reconstruct(pyramid)

    assert reconstructed.shape == image.shape
    assert all(band.shape == pyramid.final_low.shape for band in pyramid.bands)
    assert pyramid.dilations == (1, 2, 4)
    np.testing.assert_allclose(reconstructed, image, rtol=0, atol=5e-16)


@pytest.mark.parametrize("shape", [(32, 40), (31, 37), (33, 35, 3)])
@pytest.mark.parametrize("boundary", ["symmetric", "reflect"])
def test_haar_is_retained_as_perfect_reconstruction_numeric_control(
    shape: tuple[int, ...], boundary: str
) -> None:
    rng = np.random.default_rng(2026073102)
    image = rng.normal(size=shape)
    pyramid = haar_decompose(image, levels=3, boundary=boundary)
    np.testing.assert_allclose(haar_reconstruct(pyramid), image, rtol=0, atol=2e-15)


def test_registered_suppression_is_one_pass_fine_mid_coarse_profile() -> None:
    image = _natural_style_image()
    strength = 0.35
    pyramid = laplacian_decompose(image, levels=3, boundary="reflect")
    bands_hwc = [np.moveaxis(band, 0, -1) for band in pyramid.bands]
    raw_expected = image - strength * bands_hwc[0] - 0.5 * strength * bands_hwc[1]
    expected = smooth_range_preserving_compose(image, raw_expected)

    result = suppress_fine_scale(image, strength=strength)
    explicit_alias = suppress_fine_and_middle(image, strength=strength)

    np.testing.assert_allclose(result.image, expected, rtol=0, atol=6e-16)
    np.testing.assert_array_equal(result.image, explicit_alias.image)
    assert result.report["transform"] == DEFAULT_TRANSFORM_NAME
    assert result.report["default_mechanism"] is True
    assert result.report["critically_sampled_numeric_control"] is False
    assert result.report["transform_parameters"]["critical_sampling"] is False
    assert result.report["transform_parameters"]["dilations"] == [1, 2, 4]
    assert result.report["transform_parameters"]["kernel_1d"] == pytest.approx(
        [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16]
    )
    assert result.report["parameters"][
        "registered_amplitude_factors_fine_mid_coarse"
    ] == pytest.approx([0.65, 0.825, 1.0])
    audit = result.report["intervention_audit"]
    before = audit["band_energy_before"]
    after = audit["band_energy_after"]
    assert after[0] == pytest.approx(0.65**2 * before[0], rel=2e-14)
    assert after[1] == pytest.approx(0.825**2 * before[1], rel=2e-14)
    assert after[2] == pytest.approx(before[2], rel=2e-14)
    assert audit["sign_sanity_pass"] is True
    assert result.report["identity_reconstruction"]["max_abs_error"] < 1e-15
    composition = result.report["range_composition"]
    assert composition["mode"] == "smooth_gamut"
    assert composition["mechanism_ray_eligible"] is True
    assert composition["hard_clip_fraction"] == 0.0
    assert 0.0 < composition["bounded_norm_retention"] <= 1.0
    assert composition["relative_response_distortion"] >= 0.0
    json.dumps(result.report, allow_nan=False)


def test_excess_is_the_registered_opposite_sign_sanity_not_a_new_ray() -> None:
    image = _natural_style_image()
    suppressed = suppress_fine_scale(image, strength=0.2)
    excess = amplify_fine_scale(image, strength=0.2)
    excess_alias = amplify_fine_and_middle(image, strength=0.2)

    np.testing.assert_array_equal(excess.image, excess_alias.image)
    suppression_response = suppressed.image - image
    excess_response = excess.image - image
    cosine = float(
        np.vdot(suppression_response.ravel(), excess_response.ravel())
        / (
            np.linalg.norm(suppression_response.ravel())
            * np.linalg.norm(excess_response.ravel())
        )
    )
    assert cosine < -0.995
    suppress_delta = suppressed.report["intervention_audit"][
        "signed_band_energy_change"
    ]
    excess_delta = excess.report["intervention_audit"]["signed_band_energy_change"]
    assert suppress_delta[0] < 0.0 and suppress_delta[1] < 0.0
    assert excess_delta[0] > 0.0 and excess_delta[1] > 0.0
    assert excess.report["intervention_audit"]["sign_sanity_pass"] is True
    assert excess.report["parameters"]["direction"] == "excess"
    assert excess.report["default_mechanism"] is False
    assert excess.report["range_composition"]["mechanism_ray_eligible"] is False
    assert excess.report["intervention_audit"]["registered_default_mechanism"] is False
    assert excess.report["intervention_audit"]["protocol_role"] == "sign_sanity_only"
    assert suppressed.report["default_mechanism"] is True
    assert suppressed.report["range_composition"]["mechanism_ray_eligible"] is True


def test_registered_cross_scale_rotation_conserves_energy_pointwise() -> None:
    image = _natural_style_image()
    before = laplacian_decompose(image, levels=3, boundary="reflect")
    before_energy = coefficient_energy(before)
    before_levels = detail_energy_by_level(before)

    result = redistribute_cross_scale_energy(image, fraction=0.25)
    audit = result.report["intervention_audit"]
    after_levels = result.report["coefficient_energy"]["detail_by_level_after"]

    cosine, sine = np.sqrt(0.75), 0.5
    fine, middle, coarse = before.bands
    rotated_fine = cosine * fine - sine * middle
    rotated_middle = sine * fine + cosine * middle
    np.testing.assert_allclose(
        rotated_fine**2 + rotated_middle**2,
        fine**2 + middle**2,
        rtol=3e-15,
        atol=3e-18,
    )
    raw_chw = rotated_fine + rotated_middle + coarse + before.final_low
    raw_hwc = np.moveaxis(raw_chw, 0, -1)
    expected = smooth_range_preserving_compose(image, raw_hwc)
    np.testing.assert_allclose(result.image, expected, rtol=0, atol=5e-16)

    assert after_levels[0] + after_levels[1] == pytest.approx(
        before_levels[0] + before_levels[1], rel=2e-14
    )
    assert after_levels[2] == pytest.approx(before_levels[2], rel=2e-14)
    assert result.report["coefficient_energy"]["after"] == pytest.approx(
        before_energy, rel=2e-14
    )
    assert result.report["kind"] == "cross_scale_orthogonal_rotation"
    assert result.report["parameters"]["basis"] == (
        "pointwise_2x2_orthogonal_rotation"
    )
    assert audit["energy_conserving"] is True
    assert audit["conservation_domain"] == "pointwise_laplacian_band1_band2_l2"
    assert audit["pointwise_pair_energy_pass"] is True
    assert audit["pointwise_pair_energy_maximum_absolute_error"] <= audit[
        "pointwise_pair_energy_tolerance"
    ]
    assert audit["uses_global_image_statistics"] is False
    assert audit["zero_target_degeneracy"] is False
    assert audit["parseval_image_energy_claim"] is False
    assert abs(audit["band1_plus_band2_absolute_change"]) < 2e-14
    assert result.report["coefficient_energy"]["metric"]["redundant"] is True
    assert result.report["coefficient_energy"]["metric"][
        "parseval_image_energy_on_unpadded_lattice"
    ] is False


def test_zero_strength_is_identity_with_reported_perfect_reconstruction() -> None:
    image = _natural_style_image(65, 71)
    result = suppress_fine_scale(image, strength=0.0, boundary="reflect")
    np.testing.assert_allclose(result.image, image, rtol=0, atol=5e-16)
    assert result.report["identity_reconstruction"]["max_abs_error"] < 5e-16
    assert result.report["intervention_audit"]["sign_sanity_pass"] is True


def test_smooth_gamut_zero_response_is_strict_identity() -> None:
    image = _natural_style_image(33, 37)
    output = smooth_range_preserving_compose(image, image)
    np.testing.assert_array_equal(output, image)


def test_smooth_gamut_boundaries_and_large_responses_never_leave_unit_range() -> None:
    image = np.asarray(
        [[0.0, 1.0, 0.25, 0.75], [1.0, 0.0, 0.5, 0.5]], dtype=np.float64
    )
    response = np.asarray(
        [[-1e6, 1e6, 1e6, -1e6], [-1e6, 1e6, 1e6, -1e6]],
        dtype=np.float64,
    )
    output = smooth_range_preserving_compose(image, image + response)

    assert np.all(np.isfinite(output))
    assert float(np.min(output)) >= 0.0
    assert float(np.max(output)) <= 1.0
    assert output[0, 0] == 0.0
    assert output[0, 1] == 1.0
    assert output[1, 0] == 0.0
    assert output[1, 1] == 1.0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_smooth_gamut_small_response_matches_registered_one_sided_derivative(
    sign: float,
) -> None:
    image = np.full((8, 9), 0.5, dtype=np.float64)
    step = sign * 1e-8
    output = smooth_range_preserving_compose(image, image + step)
    empirical = float(np.mean((output - image) / step))
    expected = 0.5 / (0.5 + 1.0 / 255.0)
    assert empirical == pytest.approx(expected, rel=2e-8)


def test_rotation_has_no_zero_target_degeneracy() -> None:
    yy, xx = np.indices((32, 32))
    checkerboard = ((yy + xx) % 2).astype(np.float64)
    result = redistribute_cross_scale_energy(checkerboard, fraction=0.25)
    assert np.all(np.isfinite(result.image))
    assert float(np.min(result.image)) >= 0.0
    assert float(np.max(result.image)) <= 1.0
    assert result.report["intervention_audit"]["zero_target_degeneracy"] is False
    assert result.report["intervention_audit"]["pointwise_pair_energy_pass"] is True


def test_retired_global_rescale_is_explicitly_ineligible_numeric_control() -> None:
    image = synthetic_natural_style_probe()
    result = redistribute_cross_scale_energy_global_rescale_numeric_control(
        image, fraction=0.25
    )
    assert result.report["kind"] == "cross_scale_global_rescale_numeric_control"
    assert result.report["range_composition"]["mechanism_ray_eligible"] is False
    assert result.report["default_mechanism"] is False
    assert result.report["intervention_audit"]["registered_default_mechanism"] is False
    assert result.report["intervention_audit"]["numeric_control_only"] is True


def test_default_nonperiodic_filter_does_not_couple_opposite_edges() -> None:
    image = np.zeros((64, 64), dtype=np.float64)
    image[0, 0] = 1.0
    result = suppress_fine_scale(image, strength=0.35, boundary="reflect")
    response = result.image - image

    # The registered suppression uses only bands 1 and 2, whose cumulative
    # support radius is six pixels.  The opposite boundary must remain exact 0.
    assert np.all(response[-8:, :] == 0.0)
    assert np.all(response[:, -8:] == 0.0)
    assert np.any(response[:8, :8] != 0.0)
    assert result.report["periodic_or_wrap_boundary"] is False


def test_period2_metric_detects_checkerboard_and_default_does_not_create_one() -> None:
    yy, xx = np.indices((96, 104))
    checkerboard = np.where((yy + xx) % 2 == 0, 1.0, -1.0)
    assert period2_phase_peak(checkerboard)["checkerboard_nyquist"] == pytest.approx(
        1.0, abs=2e-15
    )

    image = _natural_style_image()
    result = suppress_fine_scale(image, strength=0.35)
    response = result.image - image
    peaks = period2_phase_peak(response, crop=16)
    assert peaks["maximum"] < 0.02
    assert result.report["intervention_audit"]["period2_phase_peak"][
        "maximum"
    ] < 0.03

    rotation = redistribute_cross_scale_energy(image, fraction=0.25)
    rotation_peaks = period2_phase_peak(rotation.image - image, crop=16)
    assert rotation_peaks["maximum"] < 0.02
    assert rotation.report["range_composition"]["hard_clip_fraction"] == 0.0
    assert rotation.report["range_composition"]["output_within_unit_interval"]


def test_shift_stable_default_is_materially_better_than_haar_phase_control() -> None:
    image = synthetic_natural_style_probe()
    laplacian = translation_phase_audit(
        image,
        strength=0.35,
        shift_yx=(1, 1),
        transform="laplacian",
        crop_margin=20,
    )
    haar = translation_phase_audit(
        image,
        strength=0.35,
        shift_yx=(1, 1),
        transform="haar_numeric_control",
        crop_margin=20,
    )

    assert laplacian["relative_l2_error"] < 2e-12
    assert haar["relative_l2_error"] > 0.05
    assert laplacian["relative_l2_error"] < 1e-6 * haar["relative_l2_error"]

    rotation = translation_phase_audit(
        image,
        shift_yx=(1, 1),
        transform="laplacian",
        crop_margin=20,
        intervention="cross_scale_rotation",
        rotation_fraction=0.25,
    )
    assert rotation["relative_l2_error"] < 2e-12


def test_synthetic_phase_probe_is_frozen_rng_free_and_reproducible() -> None:
    first = synthetic_natural_style_probe()
    second = synthetic_natural_style_probe()
    spec = synthetic_probe_specification()

    np.testing.assert_array_equal(first, second)
    assert first.shape == (112, 120, 3)
    assert first.dtype == np.float64
    assert float(np.min(first)) >= 0.0 and float(np.max(first)) <= 1.0
    assert spec["version"] == "analytic_natural_style_v1"
    assert spec["seed"] is None
    assert spec["uses_rng"] is False
    assert spec["shape"] == [112, 120, 3]
    assert len(spec["output_sha256_float64"]) == 64


def test_haar_report_is_clearly_labeled_nondefault_phase_risk() -> None:
    image = _natural_style_image(64, 72)
    result = suppress_fine_scale_haar_numeric_control(
        image,
        strength=0.35,
        affected_levels=(1,),
        boundary="reflect",
    )

    assert result.report["transform"] == HAAR_NUMERIC_CONTROL_NAME
    assert result.report["default_mechanism"] is False
    assert result.report["critically_sampled_numeric_control"] is True
    assert result.report["known_phase_risk"] == "period_2_sampling_phase"
    assert "checkerboard" in result.report["intervention_audit"]["warning"]


def test_nonperiodic_translation_has_no_wrap_and_inverts_interior() -> None:
    image = np.zeros((32, 36), dtype=np.float64)
    image[2, 3] = 1.0
    shifted = translate_nonperiodic(image, shift_yx=(3, -2), boundary="reflect")
    assert shifted[5, 1] == 1.0
    assert shifted[-1, -1] == 0.0
    restored = translate_nonperiodic(
        shifted, shift_yx=(-3, 2), boundary="reflect"
    )
    np.testing.assert_array_equal(restored[4:-4, 4:-4], image[4:-4, 4:-4])


def test_determinism_and_optional_clipping_are_explicitly_audited() -> None:
    rng = np.random.default_rng(2026073105)
    image = rng.uniform(0.0, 1.0, size=(48, 56, 3))
    first = suppress_fine_scale(
        image, strength=0.35, clip_range=(0.0, 1.0)
    )
    second = suppress_fine_scale(
        image, strength=0.35, clip_range=(0.0, 1.0)
    )

    np.testing.assert_array_equal(first.image, second.image)
    assert (
        first.report["determinism"]["output_sha256_float64"]
        == second.report["determinism"]["output_sha256_float64"]
    )
    assert first.report["determinism"]["random_state_used"] is False
    assert first.report["clipping"]["applied"] is True
    assert first.report["clipping"]["range"] == [0.0, 1.0]
    assert first.report["range_composition"]["mode"] == "hard_clip_numeric_control"
    assert first.report["range_composition"]["mechanism_ray_eligible"] is False
    assert first.report["range_composition"]["hard_clip_fraction"] == first.report[
        "clipping"
    ]["fraction"]
    assert np.min(first.image) >= 0.0 and np.max(first.image) <= 1.0
    json.dumps(first.report, allow_nan=False)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"strength": -0.1}, "strength"),
        ({"strength": 0.5, "boundary": "wrap"}, "periodic/wrap"),
        ({"strength": 0.5, "levels": 2}, "exactly 3 levels"),
    ],
)
def test_suppression_rejects_protocol_drift(
    kwargs: dict[str, object], message: str
) -> None:
    image = np.ones((32, 32), dtype=np.float64)
    with pytest.raises((TypeError, ValueError), match=message):
        suppress_fine_scale(image, **kwargs)


def test_redistribution_rejects_unregistered_scale_pair() -> None:
    image = _natural_style_image()
    with pytest.raises(ValueError, match="band 1 to band 2"):
        redistribute_cross_scale_energy(
            image, fraction=0.25, source_level=1, target_level=3
        )


def test_nonfinite_input_is_rejected() -> None:
    image = np.zeros((32, 32), dtype=np.float64)
    image[3, 4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        suppress_fine_scale(image, strength=0.35)
