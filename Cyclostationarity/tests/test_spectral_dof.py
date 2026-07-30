import numpy as np
from scipy.ndimage import gaussian_filter

from cyclo_pilot.spectral_dof import (
    spectral_dof_feature_names,
    spectral_dof_features,
)


def test_spectral_dof_shape_and_finiteness():
    rng = np.random.default_rng(31)
    image = rng.normal(size=(128, 128))
    values = spectral_dof_features(image)
    assert len(values) == 78
    assert len(values) == len(spectral_dof_feature_names())
    assert np.all(np.isfinite(values))


def test_spectral_dof_is_gain_and_offset_invariant():
    rng = np.random.default_rng(32)
    image = rng.normal(size=(128, 128))
    first = spectral_dof_features(image)
    second = spectral_dof_features(5.0 * image + 17.0)
    np.testing.assert_allclose(first, second, rtol=1e-7, atol=1e-7)


def test_antialias_energy_detects_blur():
    rng = np.random.default_rng(33)
    image = rng.normal(size=(128, 128))
    blurred = gaussian_filter(image, sigma=2.0)
    names = spectral_dof_feature_names()
    sharp_values = dict(
        zip(names, spectral_dof_features(image), strict=True)
    )
    blur_values = dict(
        zip(names, spectral_dof_features(blurred), strict=True)
    )
    assert (
        sharp_values["antialias_log_energy_sigma0.6"]
        > blur_values["antialias_log_energy_sigma0.6"]
    )
