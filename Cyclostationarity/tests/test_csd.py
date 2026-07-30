from __future__ import annotations

import numpy as np
import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    extract_image_samples,
    gaussian_nll,
    trace_preserving_geometry,
    valid_patch_origins,
)


def test_gaussian_nll_penalizes_large_scale() -> None:
    target = torch.zeros(1)
    mean = torch.zeros(1)
    moderate = gaussian_nll(target, mean, torch.ones(1))
    huge = gaussian_nll(target, mean, torch.full((1,), 1e4))
    assert huge.item() > moderate.item()


def test_trace_preserving_shrinkage() -> None:
    covariance = np.diag([0.2, 0.5, 1.0, 2.3])
    m, shape_score, shrunk = trace_preserving_geometry(
        covariance, rho=0.1
    )
    assert np.isclose(np.trace(shrunk), np.trace(covariance))
    assert np.isclose(m, np.trace(covariance) / 4)
    assert shape_score is not None
    assert shape_score > 0


def test_isotropic_shape_is_zero() -> None:
    covariance = 2.5 * np.eye(16)
    _, shape_score, _ = trace_preserving_geometry(covariance, rho=0.1)
    assert shape_score is not None
    assert abs(shape_score) < 1e-12


def test_swt_patch_shapes_and_alignment() -> None:
    config = CSDPatchConfig(max_positions=4)
    image = np.random.default_rng(4).normal(
        size=(config.resolution, config.resolution)
    ).astype(np.float32)
    contexts, targets, subbands, positions, names = extract_image_samples(
        image, config
    )
    assert contexts.shape == (36, 1, 16, 16)
    assert targets.shape == (36, 16)
    assert subbands.shape == (36,)
    assert positions.shape == (36, 2)
    assert len(names) == 9
    assert len(valid_patch_origins(config)) == 4
    assert len({tuple(position) for position in positions[:4]}) == 4


def test_main_patch_grid_is_cartesian_8_by_8() -> None:
    origins = valid_patch_origins(CSDPatchConfig())
    ys = sorted({origin[0] for origin in origins})
    xs = sorted({origin[1] for origin in origins})
    assert len(origins) == 64
    assert len(ys) == 8
    assert len(xs) == 8
    assert set(origins) == {(y, x) for y in ys for x in xs}
