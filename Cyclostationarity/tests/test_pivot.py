from __future__ import annotations

import numpy as np

from cyclo_pilot.pivot import (
    fit_pivot_reference,
    residual_geometry_features,
    score_pivot,
    worst_source_quantile,
)


def test_residual_geometry_detects_cross_subband_rank_collapse() -> None:
    rng = np.random.default_rng(19)
    independent = rng.normal(size=(9, 64, 64))
    shared = rng.normal(size=(1, 64, 64))
    collapsed = np.repeat(shared, 9, axis=0)
    context = rng.normal(size=(9, 64, 64))
    lags = ((1, 0), (0, 1), (1, 1))
    independent_features = residual_geometry_features(
        independent, context, 8.0, 4, lags
    )
    collapsed_features = residual_geometry_features(
        collapsed, context, 8.0, 4, lags
    )
    assert collapsed_features[1] > independent_features[1]
    assert collapsed_features[2] > independent_features[2]


def test_pivot_reference_scores_center_below_outlier() -> None:
    rng = np.random.default_rng(23)
    fit = rng.normal(size=(128, 5))
    reference, audit = fit_pivot_reference(fit, 1e-6, 25.0)
    center_score, _ = score_pivot(
        reference.center[None, :], reference
    )
    outlier_score, _ = score_pivot(
        (reference.center + 8.0 * reference.scale)[None, :],
        reference,
    )
    assert audit["mad_floor_count"] == 0
    assert center_score.item() == 0.0
    assert outlier_score.item() > center_score.item()


def test_worst_source_quantile_uses_largest_source_threshold() -> None:
    threshold, source = worst_source_quantile(
        {
            "a": np.asarray([0.0, 1.0, 2.0, 3.0]),
            "b": np.asarray([0.0, 2.0, 4.0, 6.0]),
        },
        0.75,
    )
    assert threshold == source["b"]
    assert threshold >= source["a"]
