import numpy as np
import torch

from cyclo_pilot.conditional_spectral import (
    ConditionalSpectralMLP,
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_residual_features,
    conditional_spectral_tokens,
    conditional_target_names,
)


def test_conditional_tokens_have_fixed_finite_shapes() -> None:
    rng = np.random.default_rng(12)
    image = rng.uniform(0, 255, size=(128, 128))
    context, target, grid = conditional_spectral_tokens(image)
    assert grid == (8, 8)
    assert context.shape == (64, len(conditional_context_names()))
    assert target.shape == (64, len(conditional_target_names()))
    assert np.all(np.isfinite(context))
    assert np.all(np.isfinite(target))


def test_conditional_model_matches_target_shape() -> None:
    model = ConditionalSpectralMLP()
    context = torch.zeros((11, len(conditional_context_names())))
    prediction = model(context)
    assert prediction.shape == (11, len(conditional_target_names()))


def test_conditional_residual_summary_has_fixed_shape() -> None:
    rng = np.random.default_rng(8)
    residual = rng.normal(size=(64, len(conditional_target_names())))
    features = conditional_residual_features(residual, (8, 8))
    assert features.shape == (len(conditional_residual_feature_names()),)
    assert len(features) == 45
    assert np.all(np.isfinite(features))


def test_target_is_invariant_to_positive_gain() -> None:
    rng = np.random.default_rng(9)
    image = rng.uniform(20, 180, size=(128, 128))
    _, first, _ = conditional_spectral_tokens(image)
    _, second, _ = conditional_spectral_tokens(image * 1.3)
    np.testing.assert_allclose(first, second, atol=2e-5, rtol=2e-5)
