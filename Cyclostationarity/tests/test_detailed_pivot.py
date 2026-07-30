import numpy as np

from cyclo_pilot.detailed_pivot import (
    detailed_feature_names,
    detailed_residual_features,
)


def test_detailed_feature_shape_and_finiteness():
    rng = np.random.default_rng(11)
    residual = rng.normal(size=(3, 24, 24))
    context = rng.normal(size=(3, 24, 24))
    values = detailed_residual_features(
        residual,
        context,
        residual_clip=8.0,
        spatial_stride=2,
        lags=((1, 0), (0, 1)),
    )
    names = detailed_feature_names(("a", "b", "c"))
    assert len(values) == 3 * 6 + 6
    assert len(names) == len(values)
    assert np.all(np.isfinite(values))


def test_normalized_covariance_retains_signed_off_diagonal():
    rng = np.random.default_rng(12)
    first = rng.normal(size=(20, 20))
    residual = np.stack((first, -first, rng.normal(size=(20, 20))))
    context = rng.normal(size=residual.shape)
    values = detailed_residual_features(
        residual,
        context,
        residual_clip=8.0,
        spatial_stride=1,
        lags=((1, 0),),
    )
    names = detailed_feature_names(("a", "b", "c"))
    mapping = dict(zip(names, values, strict=True))
    assert mapping["normalized_covariance_a__b"] < -0.9
