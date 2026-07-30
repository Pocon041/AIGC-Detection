import numpy as np

from cyclo_pilot.features import cyclic_coherence
from cyclo_pilot.stats import conformal_pvalues


def test_cyclic_coherence_magnitude_is_circular_shift_invariant():
    rng = np.random.default_rng(7)
    patches = rng.normal(size=(12, 32, 32, 3))
    spectra = np.fft.fft2(patches, axes=(1, 2), norm="ortho")
    _, before = cyclic_coherence(spectra, half_shift=(0, 4))

    shifted = np.roll(patches, shift=(3, 5), axis=(1, 2))
    shifted_spectra = np.fft.fft2(shifted, axes=(1, 2), norm="ortho")
    _, after = cyclic_coherence(shifted_spectra, half_shift=(0, 4))
    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-7)


def test_conformal_pvalues_use_finite_sample_correction():
    calibration = np.asarray([1.0, 2.0, 3.0, 4.0])
    test = np.asarray([0.0, 2.5, 5.0])
    actual = conformal_pvalues(calibration, test)
    expected = np.asarray([1.0, 3.0 / 5.0, 1.0 / 5.0])
    np.testing.assert_allclose(actual, expected)


def test_cyclic_coherence_detects_periodic_variance():
    rng = np.random.default_rng(11)
    size = 64
    x = np.arange(size)[None, :, None]
    modulation = 1.0 + 0.8 * np.cos(2.0 * np.pi * x / 4.0)
    patches = rng.normal(size=(128, size, size, 1)) * modulation
    spectra = np.fft.fft2(patches, axes=(1, 2), norm="ortho")

    _, target = cyclic_coherence(spectra, half_shift=(0, size // 8))
    _, control = cyclic_coherence(spectra, half_shift=(0, 3))
    assert float(np.mean(target)) > float(np.mean(control)) + 0.05
