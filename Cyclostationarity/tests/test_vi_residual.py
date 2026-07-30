import numpy as np
import torch

from cyclo_pilot.vi_residual import (
    VariationalResidualModel,
    diagonal_gaussian_kl,
    gaussian_nll,
)


def model() -> VariationalResidualModel:
    return VariationalResidualModel(
        context_mean=np.zeros(3, dtype=np.float32),
        context_scale=np.ones(3, dtype=np.float32),
        latent_channels=2,
        channels=4,
        residual_blocks=1,
        embedding_dimension=2,
    )


def test_identical_gaussians_have_zero_kl():
    mean = torch.randn(2, 2, 8, 8)
    log_variance = torch.randn(2, 2, 8, 8)
    kl = diagonal_gaussian_kl(
        mean, log_variance, mean, log_variance
    )
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


def test_model_shapes_and_positive_decoder_scale():
    network = model()
    context = torch.randn(2, 1, 16, 16)
    residual = torch.randn(2, 1, 16, 16)
    subband = torch.tensor([0, 2])
    prior_mean, prior_logvar = network.prior(context, subband)
    post_mean, post_logvar = network.posterior(
        context, subband, residual
    )
    decoded_mean, decoded_scale = network.decode(
        context, subband, post_mean
    )
    assert prior_mean.shape == (2, 2, 16, 16)
    assert prior_logvar.shape == prior_mean.shape
    assert post_mean.shape == prior_mean.shape
    assert post_logvar.shape == prior_mean.shape
    assert decoded_mean.shape == residual.shape
    assert decoded_scale.shape == residual.shape
    assert torch.all(decoded_scale > 0)


def test_gaussian_nll_is_finite():
    values = torch.randn(2, 1, 8, 8)
    nll = gaussian_nll(
        values, torch.zeros_like(values), torch.ones_like(values)
    )
    assert torch.all(torch.isfinite(nll))
