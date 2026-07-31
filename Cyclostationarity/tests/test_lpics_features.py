import numpy as np
import pytest

from cyclo_pilot.lpics_features import (
    extract_lpics_descriptor,
    extract_lpics_patch_field,
)


KWARGS = {
    "covariance_shrinkage": 0.1,
    "trace_minimum": 1e-12,
    "quantiles": (0.1, 0.5, 0.9),
    "spatial_stride": 1,
}


def test_dense_all_origin_descriptor_is_invariant_to_one_pixel_roll():
    rng = np.random.default_rng(140)
    maps = rng.normal(size=(3, 20, 24))
    baseline = extract_lpics_descriptor(maps, **KWARGS)
    for shift in ((1, 0), (0, 1), (1, 1)):
        shifted = np.roll(maps, shift=shift, axis=(1, 2))
        observed = extract_lpics_descriptor(shifted, **KWARGS)
        np.testing.assert_allclose(observed.shape, baseline.shape, atol=2e-12)
        np.testing.assert_allclose(observed.energy, baseline.energy, atol=2e-12)
        np.testing.assert_allclose(observed.combined, baseline.combined, atol=2e-12)
        np.testing.assert_allclose(
            observed.invalid_ratio_by_band,
            baseline.invalid_ratio_by_band,
        )


def test_descriptor_dimensions_and_origin_layout_are_fixed():
    rng = np.random.default_rng(141)
    maps = rng.normal(size=(2, 18, 22))
    field = extract_lpics_patch_field(
        maps,
        covariance_shrinkage=0.2,
        trace_minimum=1e-12,
        spatial_stride=2,
    )
    assert field.shape.shape == (4, 2, 5, 6, 2)
    assert field.logtrace.shape == (4, 2, 5, 6)
    assert np.all(field.valid)

    descriptor = extract_lpics_descriptor(
        maps,
        covariance_shrinkage=0.2,
        trace_minimum=1e-12,
        quantiles=(0.25, 0.5, 0.75),
        spatial_stride=2,
    )
    assert descriptor.shape.shape == (2 * 2 * 3,)
    assert descriptor.energy.shape == (2 * 3,)
    assert descriptor.combined.shape == (18,)
    np.testing.assert_allclose(descriptor.invalid_ratio_by_band, 0.0)


def test_constant_field_fails_instead_of_inventing_covariance_shape():
    maps = np.ones((1, 16, 16), dtype=np.float64)
    with pytest.raises(ValueError, match="no valid LPICS patches"):
        extract_lpics_descriptor(maps, **KWARGS)


def test_subsampling_is_explicitly_not_shift_invariant():
    rng = np.random.default_rng(142)
    maps = rng.normal(size=(1, 24, 24))
    kwargs = dict(KWARGS)
    kwargs["spatial_stride"] = 3
    left = extract_lpics_descriptor(maps, **kwargs)
    right = extract_lpics_descriptor(
        np.roll(maps, 2, axis=1),
        **kwargs,
    )
    assert np.max(np.abs(left.combined - right.combined)) > 1e-6
