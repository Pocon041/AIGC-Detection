from __future__ import annotations

import numpy as np
import torch

from cyclo_pilot.csd_full_v3 import FullSpatialPredictor


def make_model() -> FullSpatialPredictor:
    return FullSpatialPredictor(
        context_mean=np.zeros(9, dtype=np.float32),
        context_scale=np.ones(9, dtype=np.float32),
        target_mean=np.zeros(9, dtype=np.float32),
        target_scale=np.linspace(
            0.01, 0.09, 9, dtype=np.float32
        ),
        channels=8,
        residual_blocks=3,
        embedding_dimension=4,
    )


def test_full_predictor_initializes_to_scalar_subband_baseline() -> None:
    model = make_model()
    context = torch.randn(3, 1, 64, 64)
    subband = torch.tensor([0, 3, 8])
    mean, scale = model(context, subband)
    assert mean.shape == (3, 64, 64)
    assert scale.shape == (3, 64, 64)
    assert torch.allclose(mean, torch.zeros_like(mean))
    expected = model.target_scale[subband, None, None].expand_as(scale)
    assert torch.allclose(scale, expected)


def test_full_predictor_receptive_radius_matches_safe_margin() -> None:
    model = make_model()
    assert model.receptive_radius == 14


def test_full_predictor_is_translation_equivariant_away_from_edges() -> None:
    model = make_model()
    final = model.mean_head[-1]
    assert isinstance(final, torch.nn.Conv2d)
    torch.nn.init.normal_(final.weight)
    context = torch.randn(1, 1, 80, 80)
    subband = torch.tensor([2])
    shifted = torch.roll(context, shifts=(1, 1), dims=(-2, -1))
    mean, _ = model(context, subband)
    shifted_mean, _ = model(shifted, subband)
    restored = torch.roll(shifted_mean, shifts=(-1, -1), dims=(-2, -1))
    assert torch.allclose(
        mean[:, 16:-16, 16:-16],
        restored[:, 16:-16, 16:-16],
        atol=2e-5,
        rtol=2e-5,
    )
