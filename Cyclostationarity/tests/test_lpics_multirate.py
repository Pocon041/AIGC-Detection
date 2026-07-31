import numpy as np
import pytest

from cyclo_pilot.lpics_multirate import (
    BINOMIAL5,
    binomial5_direct_transfer,
    central_crop,
    matched_polyphase_family,
    polyphase_mask,
    separable_filter_reflect,
)


def test_binomial5_transfer_matches_discrete_frequency_response():
    omega = np.linspace(-np.pi, np.pi, 41)
    indices = np.arange(-2, 3, dtype=np.float64)
    response = np.exp(-1j * omega[:, None] * indices) @ BINOMIAL5
    np.testing.assert_allclose(
        response.real,
        np.cos(omega / 2.0) ** 4,
        atol=2e-15,
    )
    np.testing.assert_allclose(response.imag, 0.0, atol=1e-15)
    expected = response[:, None] ** 2 * response[None, :] ** 2
    observed = binomial5_direct_transfer(omega[:, None], omega[None, :])
    np.testing.assert_allclose(observed, expected.real, atol=2e-15)


def test_phase_masks_partition_even_and_odd_lattices():
    for shape in ((16, 18), (15, 17)):
        masks = np.stack(
            [polyphase_mask(shape, phase) for phase in ((0, 0), (0, 1), (1, 0), (1, 1))]
        )
        np.testing.assert_array_equal(np.sum(masks, axis=0), 1.0)


def test_matched_family_has_exact_direct_alias_identities():
    rng = np.random.default_rng(130)
    for shape in ((64, 66), (65, 63)):
        image = rng.normal(size=shape)
        family = matched_polyphase_family(image)
        np.testing.assert_allclose(
            np.mean(family.reconstructions, axis=0),
            family.direct,
            atol=2e-15,
        )
        np.testing.assert_allclose(
            np.sum(family.aliases, axis=0),
            0.0,
            atol=8e-15,
        )


def test_constant_is_reconstructed_by_every_phase_without_clipping():
    constant = np.full((65, 67), 3.25)
    family = matched_polyphase_family(constant)
    np.testing.assert_allclose(family.direct, constant, atol=1e-15)
    interior = central_crop(family.reconstructions, 4)
    expected = np.broadcast_to(3.25, interior.shape)
    np.testing.assert_allclose(interior, expected, atol=1e-15)
    np.testing.assert_allclose(central_crop(family.aliases, 4), 0.0, atol=1e-15)


def test_filter_and_crop_validation_is_explicit():
    image = np.arange(64, dtype=np.float64).reshape(8, 8)
    assert separable_filter_reflect(image).shape == image.shape
    assert central_crop(image, 2).shape == (4, 4)
    np.testing.assert_array_equal(central_crop(image, 0), image)
    with pytest.raises(ValueError):
        central_crop(image, 4)
    with pytest.raises(ValueError):
        separable_filter_reflect(image, np.asarray((0.5, 0.5)))


def test_matched_family_is_linear_and_range_preserving_interior():
    rng = np.random.default_rng(131)
    left = rng.uniform(0.0, 1.0, size=(72, 76))
    right = rng.uniform(0.0, 1.0, size=(72, 76))
    a, b = 0.35, -0.8
    combined = matched_polyphase_family(a * left + b * right)
    left_family = matched_polyphase_family(left)
    right_family = matched_polyphase_family(right)
    np.testing.assert_allclose(
        combined.direct,
        a * left_family.direct + b * right_family.direct,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        combined.reconstructions,
        a * left_family.reconstructions + b * right_family.reconstructions,
        atol=4e-15,
    )

    for family in (left_family, right_family):
        interior = central_crop(family.reconstructions, 4)
        assert np.min(interior) >= -1e-15
        assert np.max(interior) <= 1.0 + 1e-15


def test_phase_reconstructions_permute_and_direct_is_equivariant_under_shift():
    rng = np.random.default_rng(132)
    image = rng.normal(size=(80, 84))
    phases = ((0, 0), (0, 1), (1, 0), (1, 1))
    phase_index = {phase: index for index, phase in enumerate(phases)}
    baseline = matched_polyphase_family(image)
    for shift in ((1, 0), (0, 1), (1, 1)):
        shifted = matched_polyphase_family(
            np.roll(image, shift=shift, axis=(0, 1))
        )
        direct_expected = np.roll(baseline.direct, shift=shift, axis=(0, 1))
        np.testing.assert_allclose(
            central_crop(shifted.direct, 8),
            central_crop(direct_expected, 8),
            atol=2e-15,
        )
        for index, phase in enumerate(phases):
            previous_phase = (
                (phase[0] - shift[0]) % 2,
                (phase[1] - shift[1]) % 2,
            )
            expected = np.roll(
                baseline.reconstructions[phase_index[previous_phase]],
                shift=shift,
                axis=(0, 1),
            )
            np.testing.assert_allclose(
                central_crop(shifted.reconstructions[index], 8),
                central_crop(expected, 8),
                atol=2e-15,
            )


def test_center_impulse_direct_fft_matches_analytic_transfer():
    height = width = 64
    impulse = np.zeros((height, width), dtype=np.float64)
    center = (height // 2, width // 2)
    impulse[center] = 1.0
    direct = matched_polyphase_family(impulse).direct
    centered_kernel = np.roll(direct, shift=(-center[0], -center[1]), axis=(0, 1))
    empirical = np.fft.fft2(centered_kernel).real
    omega_y = 2.0 * np.pi * np.fft.fftfreq(height)[:, None]
    omega_x = 2.0 * np.pi * np.fft.fftfreq(width)[None, :]
    expected = binomial5_direct_transfer(omega_y, omega_x)
    np.testing.assert_allclose(empirical, expected, atol=2e-15)
