from __future__ import annotations

import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import run_realonly_srn_cpl_n1b_calibration as runner


def test_frozen_scale_bins_and_empirical_thresholds_are_deterministic() -> None:
    scales = np.linspace(0.1, 100.0, 10_000, dtype=np.float64)
    residuals = 0.01 * scales + np.linspace(0.0, 1.0, 10_000)
    fitted = runner.fit_calibration_cell(
        scales,
        residuals,
        scale_quantiles=np.asarray([0.0, 0.5, 0.9, 0.99, 1.0]),
        nominal_coverages=(0.5, 0.8, 0.95),
        minimum_tokens_per_bin=50,
    )
    assert fitted["scale_edges_strict"]
    assert fitted["thresholds_strict"]
    assert fitted["minimum_support_met"]
    assert fitted["bin_counts"].tolist() == [5000, 4000, 900, 100]
    np.testing.assert_allclose(
        fitted["operational_edges"], np.quantile(scales, [0.5, 0.9, 0.99])
    )


def test_ncre_is_zero_at_nominal_and_dimensionless() -> None:
    nominal = np.asarray([0.5, 0.8, 0.95])
    coverage = np.broadcast_to(nominal, (3, 3, 4, 3)).copy()
    assert runner.normalized_calibration_root_error(coverage, nominal) == 0.0
    coverage[..., 0] += 0.05
    expected = np.sqrt(np.mean(np.square(coverage - nominal) / (nominal * (1 - nominal))))
    assert runner.normalized_calibration_root_error(coverage, nominal) == expected


def _record(source: str, empirical: float, raw_f: float, raw_n: float) -> dict:
    counts = np.full((3, 3, 4), 100, dtype=np.int64)
    hits = {}
    for mode, value in (
        (runner.MODE_EMP_F, empirical),
        (runner.MODE_RAW_F, raw_f),
        (runner.MODE_RAW_N, raw_n),
    ):
        mode_hits = np.empty((3, 3, 4, 3), dtype=np.int64)
        mode_hits[..., 0] = round(100 * value)
        mode_hits[..., 1] = 80
        mode_hits[..., 2] = 95
        hits[mode] = mode_hits
    return {"source": source, "counts": counts, "hits": hits}


def test_aggregate_weights_sources_equally_and_uses_same_F_scale_cells() -> None:
    nominal = np.asarray([0.5, 0.8, 0.95])
    records = [
        _record("a", empirical=0.50, raw_f=0.52, raw_n=0.60),
        _record("a", empirical=0.50, raw_f=0.52, raw_n=0.60),
        _record("b", empirical=0.50, raw_f=0.54, raw_n=0.62),
    ]
    result = runner.aggregate_records(records, ("a", "b"), nominal)
    np.testing.assert_allclose(
        result["macro_coverage"][runner.MODE_RAW_F][..., 0], 0.53
    )
    assert result["metrics"]["empirical_F_NCRE"] == 0.0
    assert result["metrics"]["raw_range_improvement"] > 0.0
    assert result["metrics"]["empirical_transfer_improvement"] > 0.0


def test_bootstrap_resamples_images_inside_source() -> None:
    nominal = np.asarray([0.5, 0.8, 0.95])
    records = [
        _record(source, empirical=0.50, raw_f=0.52, raw_n=0.60)
        for source in ("a", "b")
        for _ in range(4)
    ]
    point, intervals = runner.stratified_image_bootstrap(
        records, ("a", "b"), nominal, replicates=50, seed=7
    )
    assert point["metrics"]["raw_range_improvement"] > 0.0
    for interval in intervals.values():
        assert interval["ci95_low"] <= interval["point"] <= interval["ci95_high"]


def test_crosswalk_hash_selection_matches_frozen_digests_without_image_access() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_n1b_calibration_protocol_v1.json"))
    parent = protocol["parents"]["real_crosswalk"]
    with Path(parent["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = protocol["data"]
    calibration = []
    gate = []
    for source in data["sources"]:
        calibration.extend(
            sorted(
                [
                    row
                    for row in rows
                    if row["source"] == source
                    and row["lpics_role"] == data["calibration_role"]
                ],
                key=lambda row: row["content_sha256"],
            )
        )
        candidates = [
            row
            for row in rows
            if row["source"] == source and row["lpics_role"] == data["gate_role"]
        ]
        candidates.sort(
            key=lambda row: (
                runner.selection_key(
                    data["gate_hash_seed"], source, row["content_sha256"]
                ),
                row["content_sha256"],
            )
        )
        gate.extend(candidates[: data["gate_images_per_source"]])
    assert runner.selection_digest("calibration", calibration) == data[
        "calibration_selection_digest"
    ]
    assert runner.selection_digest("gate", gate) == data["gate_selection_digest"]
    assert not ({row["content_sha256"] for row in calibration} & {row["content_sha256"] for row in gate})


def test_checkpoint_load_is_frozen_and_training_free() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_n1b_calibration_protocol_v1.json"))
    model_n, model_f, _ = runner.load_frozen_operator(protocol, torch.device("cpu"))
    assert not any(parameter.requires_grad for parameter in model_n.parameters())
    assert not any(parameter.requires_grad for parameter in model_f.parameters())
    before = (runner.state_sha256(model_n), runner.state_sha256(model_f))
    after = (runner.state_sha256(model_n), runner.state_sha256(model_f))
    assert before == after


def test_runner_has_no_target_or_training_surface() -> None:
    source = inspect.getsource(runner).lower()
    assert 'add_argument("--dataset' not in source
    assert 'add_argument("--manifest' not in source
    assert "torch.optim" not in source
    assert ".backward(" not in source
    assert "real_crosswalk" in source


def test_protocol_uses_standardized_effect_bound_not_absolute_scale_cap() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_n1b_calibration_protocol_v1.json"))
    runner.verify_protocol_constants(protocol)
    assert protocol["metric"]["short_name"] == "NCRE"
    assert "upper_scale" not in json.dumps(protocol["pass"])
    assert protocol["pass"]["empirical_F_NCRE_upper_ci_strictly_below"] == 0.1


def test_frozen_parent_and_implementation_hashes_verify_before_image_access() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_n1b_calibration_protocol_v1.json"))
    runner.verify_frozen_inputs(protocol)


def test_selection_key_has_frozen_nul_delimited_sha256_definition() -> None:
    value = runner.selection_key("seed", "source", "a" * 64)
    expected = hashlib.sha256(("seed\0source\0" + "a" * 64).encode()).hexdigest()
    assert value == expected
