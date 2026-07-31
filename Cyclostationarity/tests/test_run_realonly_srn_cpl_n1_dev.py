from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import run_realonly_srn_cpl_n1_dev as runner
from cyclo_pilot.srn_cpl_neural import make_matched_model_pair


def test_stratified_macro_bootstrap_weights_sources_equally() -> None:
    rows = [
        {"source": "a", "value": 1.0},
        {"source": "a", "value": 3.0},
        {"source": "b", "value": 10.0},
        {"source": "b", "value": 10.0},
    ]
    result = runner.stratified_macro_bootstrap(
        rows, "value", replicates=200, seed=13
    )
    assert result["point"] == 6.0
    assert result["ci95_low"] <= 6.0 <= result["ci95_high"]


def test_native_five_by_five_multiscale_tokens_have_frozen_shape(
    tmp_path: Path,
) -> None:
    y, x = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rgb = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    path = tmp_path / "image.png"
    Image.fromarray(rgb, mode="RGB").save(path)
    protocol = runner.read_protocol(Path("srn_cpl_n1_dev_protocol_v1.json"))
    levels = runner.raw_token_levels(path, protocol, stride=8)
    assert len(levels) == 3
    for range_context, null in levels:
        assert range_context.shape == (1024, 25)
        assert null.shape == (1024, 3)
        assert torch.all(torch.isfinite(range_context))
        assert torch.all(torch.isfinite(null))


def test_state_hash_is_equal_for_matched_initialization_and_parameter_sensitive() -> None:
    model_n, model_f = make_matched_model_pair(seed=5)
    assert runner.state_sha256(model_n) == runner.state_sha256(model_f)
    with torch.no_grad():
        next(model_f.parameters()).add_(1.0)
    assert runner.state_sha256(model_n) != runner.state_sha256(model_f)


def test_level_scoring_returns_finite_three_target_decomposition() -> None:
    generator = torch.Generator().manual_seed(3)
    range_context = torch.randn(20, 25, generator=generator)
    null = torch.randn(20, 3, generator=generator)
    model_n, model_f = make_matched_model_pair(seed=7)
    protocol = runner.read_protocol(Path("srn_cpl_n1_dev_protocol_v1.json"))
    result = runner._score_one_level(
        range_context,
        null,
        1,
        model_n,
        model_f,
        protocol,
        device=torch.device("cpu"),
        shuffle_seed=11,
    )
    for name in (
        "range_gain",
        "range_mse_gain",
        "shuffle_penalty",
        "mean_nll_contribution",
        "scale_nll_contribution",
    ):
        assert result[name].shape == (3,)
        assert np.all(np.isfinite(result[name]))
    np.testing.assert_allclose(
        result["range_gain"],
        result["mean_nll_contribution"] + result["scale_nll_contribution"],
        atol=1e-6,
    )


def test_runner_has_no_target_dataset_surface() -> None:
    source = inspect.getsource(runner).lower()
    assert 'add_argument("--dataset' not in source
    assert 'add_argument("--manifest' not in source
    assert "fake_manifest" not in source
    assert "chameleon_manifest" not in source
    assert "real_crosswalk" in source


def test_frozen_protocol_matches_neural_core_constants() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_n1_dev_protocol_v1.json"))
    runner.verify_protocol_constants(protocol)
