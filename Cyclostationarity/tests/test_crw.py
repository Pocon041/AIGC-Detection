from __future__ import annotations

import numpy as np

from cyclo_pilot.crw import (
    fit_crw_reference,
    score_crw,
    spatial_whiteness_features,
)


def test_spatial_whiteness_features_are_translation_invariant() -> None:
    rng = np.random.default_rng(4)
    periodic = np.tile(rng.normal(size=(8, 8)), (8, 8))
    periodic_shifted = np.roll(periodic, shift=(8, 8), axis=(0, 1))
    assert np.allclose(
        spatial_whiteness_features(periodic),
        spatial_whiteness_features(periodic_shifted),
        atol=1e-12,
    )


def test_crw_reference_scores_center_lower_than_outlier() -> None:
    rng = np.random.default_rng(8)
    features = rng.normal(size=(64, 3, 10))
    reference, audit = fit_crw_reference(
        features, feature_count=10, mad_floor=1e-6
    )
    center = np.median(features, axis=0, keepdims=True)
    outlier = center + 8.0
    center_score, _ = score_crw(center, reference)
    outlier_score, _ = score_crw(outlier, reference)
    assert audit["minimum_covariance_eigenvalue"] > 0
    assert outlier_score.item() > center_score.item()
