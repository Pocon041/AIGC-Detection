import numpy as np
import torch

from cyclo_pilot.conditional_spectral import (
    conditional_context_names,
    conditional_target_names,
)
from cyclo_pilot.heteroscedastic_spectral import (
    HeteroscedasticSpectralMLP,
    gaussian_nll,
    multiphase_conditional_tokens,
)


def test_multiphase_tokens_cover_four_fixed_grids() -> None:
    rng = np.random.default_rng(18)
    image = rng.uniform(0, 255, size=(128, 128))
    phases = multiphase_conditional_tokens(image)
    assert len(phases) == 4
    assert [phase[2] for phase in phases] == [
        (8, 8),
        (8, 7),
        (7, 8),
        (7, 7),
    ]
    for context, target, _ in phases:
        assert context.shape[1] == len(conditional_context_names())
        assert target.shape[1] == len(conditional_target_names())
        assert np.all(np.isfinite(context))
        assert np.all(np.isfinite(target))


def test_heteroscedastic_model_has_positive_bounded_below_scale() -> None:
    model = HeteroscedasticSpectralMLP(scale_minimum=0.05)
    context = torch.randn(13, len(conditional_context_names()))
    mean, scale = model(context)
    assert mean.shape == (13, len(conditional_target_names()))
    assert scale.shape == mean.shape
    assert torch.all(scale >= 0.05)


def test_complete_gaussian_nll_penalizes_infinite_scale() -> None:
    target = torch.ones((16, 5))
    mean = torch.zeros_like(target)
    calibrated = torch.ones_like(target)
    huge = torch.full_like(target, 1e6)
    assert gaussian_nll(target, mean, huge) > gaussian_nll(
        target, mean, calibrated
    )
