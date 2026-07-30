import numpy as np

from cyclo_pilot.innovation_spectrum import (
    DEFAULT_ENVELOPE_LAGS,
    DEFAULT_RESIDUAL_LAGS,
    conditional_innovation_spectrum_features,
    innovation_spectrum_feature_names,
    radial_spectrum_features,
)


def test_innovation_spectrum_shape_and_finiteness():
    rng = np.random.default_rng(21)
    residual = rng.normal(size=(3, 32, 32))
    context = rng.normal(size=residual.shape)
    scale = np.exp(rng.normal(scale=0.1, size=residual.shape))
    luma = rng.normal(size=(64, 64))
    values = conditional_innovation_spectrum_features(
        residual=residual,
        context=context,
        predicted_scale=scale,
        luma=luma,
        residual_clip=8.0,
        patch_size=8,
    )
    names = innovation_spectrum_feature_names(("a", "b", "c"))
    expected = (
        5 * 3
        + 3
        + len(DEFAULT_ENVELOPE_LAGS) * 3
        + len(DEFAULT_RESIDUAL_LAGS) * 3
        + 2 * 3
        + 4
    )
    assert len(values) == expected
    assert len(names) == expected
    assert np.all(np.isfinite(values))


def test_local_energy_alignment_detects_scale_dependence():
    rng = np.random.default_rng(22)
    scale_map = np.tile(
        np.linspace(0.5, 2.0, 32)[None, :], (32, 1)
    )
    scale = np.stack((scale_map, scale_map))
    residual = scale * rng.normal(size=scale.shape)
    context = rng.normal(size=scale.shape)
    names = innovation_spectrum_feature_names(("a", "b"))
    values = conditional_innovation_spectrum_features(
        residual=residual,
        context=context,
        predicted_scale=scale,
        luma=rng.normal(size=(64, 64)),
        residual_clip=8.0,
        patch_size=8,
    )
    mapping = dict(zip(names, values, strict=True))
    assert (
        mapping["local_energy_predicted_scale_correlation_a"]
        > 0.5
    )


def test_radial_spectrum_features_are_gain_invariant():
    rng = np.random.default_rng(23)
    image = rng.normal(size=(64, 64))
    first = radial_spectrum_features(image)
    second = radial_spectrum_features(7.0 * image)
    np.testing.assert_allclose(first[[0, 1, 3]], second[[0, 1, 3]])
    np.testing.assert_allclose(first[2], second[2])
