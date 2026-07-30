from __future__ import annotations

import numpy as np

from cyclo_pilot.csd import (
    apply_whitening,
    fit_whitening_matrices,
    robust_center_scale,
)


def test_whitening_covariance_is_near_identity() -> None:
    rng = np.random.default_rng(10)
    base = rng.normal(size=(4000, 4))
    mixing = np.asarray(
        [
            [1.0, 0.4, 0.2, 0.0],
            [0.0, 0.8, 0.3, 0.1],
            [0.2, 0.0, 1.2, 0.2],
            [0.1, 0.1, 0.0, 0.7],
        ]
    )
    residuals = base @ mixing.T
    subbands = np.zeros(len(residuals), dtype=np.int64)
    matrices, _ = fit_whitening_matrices(
        residuals, subbands, subband_count=1, ridge=1e-8
    )
    whitened = apply_whitening(residuals, subbands, matrices)
    covariance = np.cov(whitened, rowvar=False)
    assert np.allclose(covariance, np.eye(4), atol=1e-5)


def test_robust_center_scale_uses_floor() -> None:
    center, scale = robust_center_scale(np.ones(10), mad_floor=1e-6)
    assert center == 1.0
    assert scale == 1e-6
