from __future__ import annotations

import numpy as np
import torch

from cyclo_pilot.csd_mean_v2 import (
    FrozenMeanScalePredictor,
    SpatialMeanPredictor,
)


def make_model() -> SpatialMeanPredictor:
    return SpatialMeanPredictor(
        context_mean=np.zeros(9, dtype=np.float32),
        context_scale=np.ones(9, dtype=np.float32),
        target_mean=np.arange(9 * 16, dtype=np.float32).reshape(9, 16),
        target_scale=np.ones((9, 16), dtype=np.float32),
        channels=16,
        residual_blocks=2,
        embedding_dimension=4,
    )


def test_spatial_mean_shape_and_unconditional_initialization() -> None:
    model = make_model()
    context = torch.randn(3, 1, 16, 16)
    subband = torch.tensor([0, 3, 8])
    output = model(context, subband)
    assert output.shape == (3, 16)
    assert torch.allclose(output, model.target_mean[subband])


def test_spatial_mean_has_no_global_pooling() -> None:
    model = make_model()
    assert not any(
        isinstance(module, torch.nn.AdaptiveAvgPool2d)
        for module in model.modules()
    )


def test_scale_stage_keeps_mean_frozen_and_starts_unconditional() -> None:
    mean_model = make_model()
    model = FrozenMeanScalePredictor(mean_model, s_min=1e-4)
    context = torch.randn(3, 1, 16, 16)
    subband = torch.tensor([0, 3, 8])
    mean, scale = model(context, subband)
    assert torch.allclose(mean, mean_model.target_mean[subband])
    assert torch.allclose(scale, mean_model.target_scale[subband])
    assert all(
        not parameter.requires_grad
        for parameter in model.mean_model.parameters()
    )
