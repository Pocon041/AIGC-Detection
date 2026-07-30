import numpy as np
import torch

from cyclo_pilot.phase_c import (
    depthwise_binomial,
    holm_adjust,
    robust_reference,
    sign_flip_pvalue,
)


def test_depthwise_filter_preserves_constant_and_shape():
    tensor = torch.ones(2, 5, 12, 10)
    output = depthwise_binomial(tensor, 1.0)
    assert output.shape == tensor.shape
    assert torch.allclose(output, tensor)


def test_depthwise_filter_does_not_mix_channels():
    tensor = torch.zeros(1, 3, 9, 9)
    tensor[:, 1, 4, 4] = 1
    output = depthwise_binomial(tensor, 1.0)
    assert torch.count_nonzero(output[:, 0]) == 0
    assert torch.count_nonzero(output[:, 2]) == 0
    assert torch.isclose(output[:, 1].sum(), torch.tensor(1.0))


def test_robust_reference_is_per_feature():
    rows = [
        {"a": 0.0, "b": 100.0},
        {"a": 1.0, "b": 200.0},
        {"a": 2.0, "b": 300.0},
    ]
    reference = robust_reference(rows, ("a", "b"))
    assert reference["a"]["center"] == 1.0
    assert reference["b"]["center"] == 200.0
    assert reference["b"]["scale"] > reference["a"]["scale"]


def test_sign_flip_and_holm():
    p = sign_flip_pvalue(
        np.linspace(0.1, 2.0, 20),
        replicates=2000,
        seed=1,
    )
    assert p < 0.01
    adjusted = holm_adjust({"a": 0.01, "b": 0.04})
    assert np.isclose(adjusted["a"], 0.02)
    assert np.isclose(adjusted["b"], 0.04)
