from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import run_realonly_srn_cpl_n2_cldn_dev as runner
from cyclo_pilot.srn_cpl_cldn import make_matched_cldn_pair


PROTOCOL = Path("srn_cpl_n2_cldn_dev_protocol_v1.json")


def test_frozen_protocol_and_implementation_hashes_verify() -> None:
    protocol = runner.read_protocol(PROTOCOL)
    runner.verify_protocol_constants(protocol)
    runner.verify_frozen_inputs(protocol)


def test_fresh_real_development_split_is_deterministic_and_disjoint() -> None:
    protocol = runner.read_protocol(PROTOCOL)
    train, calibration, gate = runner.read_real_roles(protocol, verify_content=False)
    assert len(train) == 320
    assert len(calibration) == 80
    assert len(gate) == 80
    for rows, expected in ((train, 64), (calibration, 16), (gate, 16)):
        assert {
            source: len([row for row in rows if row["source"] == source])
            for source in protocol["data"]["sources"]
        } == {source: expected for source in protocol["data"]["sources"]}
    identities = [row["content_sha256"] for row in train + calibration + gate]
    assert len(identities) == len(set(identities))
    assert (
        runner.selection_digest(
            calibration, gate, tuple(protocol["data"]["sources"])
        )
        == protocol["data"]["development_split_digest"]
    )


def test_native_multiscale_tokens_keep_raw_five_by_five_range(tmp_path: Path) -> None:
    y, x = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rgb = np.stack((x % 256, y % 256, (x + 2 * y) % 256), axis=-1).astype(np.uint8)
    path = tmp_path / "native.png"
    Image.fromarray(rgb, mode="RGB").save(path)
    protocol = runner.read_protocol(PROTOCOL)
    levels = runner.raw_token_levels(path, protocol, stride=8)
    assert len(levels) == 3
    for range_context, null in levels:
        assert range_context.shape == (1024, 25)
        assert null.shape == (1024, 3)
        assert torch.all(torch.isfinite(range_context))
        assert torch.all(torch.isfinite(null))


def test_predict_batch_returns_three_finite_masked_tasks() -> None:
    generator = torch.Generator().manual_seed(61)
    range_context = torch.randn(13, 25, generator=generator)
    null = torch.randn(13, 3, generator=generator)
    model_a, model_f = make_matched_cldn_pair(seed=67)
    predicted = runner.predict_batch(
        range_context,
        null,
        1,
        model_a,
        model_f,
        torch.tensor([0.1, 0.2, 0.3]),
        device=torch.device("cpu"),
    )
    assert predicted["target_index"].shape == (39,)
    np.testing.assert_array_equal(np.bincount(predicted["target_index"]), [13, 13, 13])
    for name, values in predicted.items():
        assert np.all(np.isfinite(values)), name
    assert np.all(predicted["activity"] > 0)
    assert np.all(predicted["raw_scale_a"] > 0)
    assert np.all(predicted["raw_scale_f"] > 0)


def test_calibration_cell_uses_frozen_bins_and_higher_quantiles() -> None:
    scales = np.linspace(0.01, 2.0, 1000)
    residuals = np.linspace(0.001, 4.0, 1000)
    fitted = runner.fit_calibration_cell(
        scales,
        residuals,
        scale_quantiles=np.asarray([0.0, 0.5, 0.9, 0.99, 1.0]),
        nominal_coverages=(0.5, 0.8, 0.95),
        minimum_tokens_per_bin=5,
    )
    assert fitted["scale_edges_strict"]
    assert fitted["thresholds_strict"]
    assert fitted["minimum_support_met"]
    assert fitted["empirical_abs_z_thresholds"].shape == (4, 3)


def test_ncre_is_zero_for_nominal_coverage() -> None:
    nominal = np.asarray([0.5, 0.8, 0.95])
    coverage = np.broadcast_to(nominal, (3, 3, 4, 3))
    assert runner.normalized_calibration_root_error(coverage, nominal) == 0.0


def test_runner_exposes_no_alternate_dataset_or_manifest_cli() -> None:
    source = inspect.getsource(runner).lower()
    assert 'add_argument("--dataset' not in source
    assert 'add_argument("--manifest' not in source
    assert "fake_manifest" not in source
    assert "chameleon_manifest" not in source
    assert "fresh_real_manifest" in source
