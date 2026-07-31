"""Image-free runner and information-boundary tests for CIMC-D0-v1.1."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_realonly_cimc_d0_v1_1 as runner


def test_current_parent_manifest_maps_to_exact_revised_roles_without_overlap() -> None:
    parent = pd.read_csv(
        Path(__file__).parent / "outputs" / "realonly_cits" / "real_manifest.csv"
    )
    revised, audit = runner.build_revised_real_manifest(parent)
    assert len(revised) == 5 * sum(runner.ROLE_COUNTS.values())
    assert set(revised["source"]) == set(runner.SOURCES)
    assert set(revised["role"]) == set(runner.REVISED_ROLES)
    assert not revised["content_sha256"].duplicated().any()
    assert audit["cross_role_phash_distance_at_most_2_overlap"] == 0
    for source in runner.SOURCES:
        for role, count in runner.ROLE_COUNTS.items():
            assert len(
                revised.loc[
                    revised["source"].eq(source) & revised["role"].eq(role)
                ]
            ) == count
        density = revised.loc[
            revised["source"].eq(source)
            & revised["parent_role"].eq("density_reference")
        ]
        assert density.loc[density["role"].eq("scale_fit"), "role_rank"].tolist() == list(range(64))
        assert density.loc[density["role"].eq("direction_fit"), "role_rank"].tolist() == list(range(64))
        assert density.loc[density["role"].eq("intervention_gate"), "role_rank"].tolist() == list(range(32))


def test_cross_role_phash_near_duplicate_is_detected() -> None:
    frame = pd.DataFrame(
        {
            "role": ["a", "b", "a"],
            "phash64": ["0000000000000000", "0000000000000001", "ffffffffffffffff"],
        }
    )
    assert runner._cross_role_near_duplicate_count(frame, maximum_distance=2) == 1


def test_protocol_lock_state_is_enforced_before_image_access() -> None:
    protocol = json.loads(
        (Path(__file__).parent / "cimc_d0_protocol_v1_1.json").read_text(encoding="utf-8")
    )
    protocol["locked"] = False
    with pytest.raises(runner.ProtocolViolation, match="must be locked"):
        runner.validate_locked_protocol(protocol)
    protocol["locked"] = True
    implementation = protocol["implementation"]
    implementation["feature_module_sha256"] = runner.sha256_file(
        Path(__file__).parent / implementation["feature_module"]
    )
    implementation["intervention_module_sha256"] = runner.sha256_file(
        Path(__file__).parent / implementation["intervention_module"]
    )
    implementation["runner_sha256"] = runner.sha256_file(
        Path(__file__).parent / implementation["runner"]
    )
    implementation["protocol_markdown_sha256"] = runner.sha256_file(
        Path(__file__).parent / implementation["protocol_markdown"]
    )
    implementation["runtime_dependencies"] = {
        relative: runner.sha256_file(Path(__file__).parent / relative)
        for relative in runner.EXPECTED_RUNTIME_DEPENDENCY_PATHS
    }
    implementation["tests_sha256"] = runner.canonical_file_set_sha256(
        implementation["tests"], Path(__file__).parent
    )[0]
    implementation["protocol_canonical_sha256_excluding_self"] = (
        runner.canonical_protocol_sha256(protocol)
    )
    runner.validate_locked_protocol(protocol)

    tampered = json.loads(json.dumps(protocol))
    tampered["real_only_gates"]["threshold"]["tie_role"] = "anomalous"
    with pytest.raises(runner.ProtocolViolation, match="tie rule|canonical SHA256"):
        runner.validate_locked_protocol(tampered)


def test_canonical_test_set_hash_and_locked_implementation_verification() -> None:
    root = Path(__file__).parent
    protocol = json.loads((root / "cimc_d0_protocol_v1_1.json").read_text(encoding="utf-8"))
    implementation = protocol["implementation"]
    implementation["feature_module_sha256"] = runner.sha256_file(
        root / implementation["feature_module"]
    )
    implementation["intervention_module_sha256"] = runner.sha256_file(
        root / implementation["intervention_module"]
    )
    implementation["runner_sha256"] = runner.sha256_file(root / implementation["runner"])
    implementation["protocol_markdown_sha256"] = runner.sha256_file(
        root / implementation["protocol_markdown"]
    )
    implementation["runtime_dependencies"] = {
        relative: runner.sha256_file(root / relative)
        for relative in runner.EXPECTED_RUNTIME_DEPENDENCY_PATHS
    }
    expected, entries = runner.canonical_file_set_sha256(implementation["tests"], root)
    implementation["tests_sha256"] = expected
    ledger = runner.AccessLedger()
    audit = runner.verify_implementation_parents(protocol, ledger, root)
    assert audit["tests_canonical_sha256"] == expected
    assert list(audit["test_files"]) == sorted(entries)
    assert len(ledger.events) == 11  # four primary files, four dependencies, three tests
    implementation["runner_sha256"] = "0" * 64
    with pytest.raises(runner.ProtocolViolation, match="runner SHA256 mismatch"):
        runner.verify_implementation_parents(protocol, runner.AccessLedger(), root)


def test_raw_inference_reuses_registered_ccsig_path_and_captures_mu_scale_target_q() -> None:
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        receptive_radius = 1

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("target_mean", torch.linspace(-0.2, 0.2, 9))
            self.register_buffer("target_scale", torch.linspace(0.8, 1.2, 9))

        def forward(self, contexts, bands):
            mean = 0.25 * contexts[:, 0]
            scale = torch.ones_like(mean) * 1.75
            return mean, scale

    class Predictor:
        model = Model()
        device = torch.device("cpu")

    rng = np.random.default_rng(4)
    contexts = rng.normal(size=(9, 194, 194)).astype(np.float32)
    targets = rng.normal(size=(9, 194, 194)).astype(np.float32)
    result = runner.infer_raw_batch([(contexts, targets)], Predictor(), 4)
    assert len(result) == 1
    artifact = result[0]
    assert set(artifact) == {
        "mu", "scale", "target", "q", "unconditional_q", "target_mean", "target_scale"
    }
    assert artifact["q"].shape == (9, 192, 192)
    np.testing.assert_allclose(
        artifact["q"],
        (artifact["target"] - artifact["mu"]) / artifact["scale"],
        rtol=3e-6,
        atol=3e-6,
    )


def test_hash_locked_synthetic_phase_audit_covers_both_candidate_mechanisms() -> None:
    protocol = json.loads(
        (Path(__file__).parent / "cimc_d0_protocol_v1_1.json").read_text(encoding="utf-8")
    )
    audit = runner.synthetic_numeric_audit(protocol)
    assert audit["probe"]["output_sha256_float64"] == runner.EXPECTED_SYNTHETIC_PROBE_SHA256
    assert set(audit["candidates"]) == {"fine_detail_loss", "cross_scale_rotation"}
    assert audit["maximum_bounded_period2_phase_peak"] < 0.03
    assert audit["maximum_translation_phase_relative_l2"] < 2e-12
    assert audit["passed"] is True


def test_raw_cache_roundtrip_binds_fingerprint_and_variant_report(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    target = rng.normal(size=(9, 192, 192)).astype(np.float32)
    mean = rng.normal(size=(9, 192, 192)).astype(np.float32)
    scale = np.full((9, 192, 192), 1.5, dtype=np.float32)
    artifact = {
        "mu": mean,
        "scale": scale,
        "target": target,
        "q": (target - mean) / scale,
        "unconditional_q": rng.normal(size=(9, 192, 192)).astype(np.float32),
        "target_mean": np.zeros(9, dtype=np.float32),
        "target_scale": np.ones(9, dtype=np.float32),
    }
    report = {
        "identity_reconstruction": {"max_abs_error": 1e-16},
        "clipping": {"fraction": 0.0},
    }
    path = tmp_path / "artifact.npz"
    runner.write_raw_artifact(path, "f" * 64, artifact, report)
    loaded = runner.load_raw_artifact(path, "f" * 64)
    assert loaded["variant_report"] == report
    np.testing.assert_array_equal(loaded["target"], target)
    with pytest.raises(runner.ProtocolViolation, match="fingerprint"):
        runner.load_raw_artifact(path, "0" * 64)


def test_wilson_interval_and_fpr_reporting_include_zero_event_uncertainty() -> None:
    interval = runner.wilson_interval(0, 56)
    assert interval[0] == pytest.approx(0.0)
    assert interval[1] == pytest.approx(0.06419394, abs=2e-8)
    scores = pd.DataFrame(
        {
            "source": ["a"] * 56 + ["b"] * 56,
            "score": np.concatenate((np.zeros(56), np.r_[np.ones(3), np.zeros(53)])),
        }
    )
    result = runner.fpr_summary(scores, threshold=0.5)
    assert result["source_balanced_fpr"] == pytest.approx((0.0 + 3 / 56) / 2)
    assert len(result["pooled_wilson_ci95"]) == 2
    assert len(result["by_source"]["a"]["wilson_ci95"]) == 2


def test_fixed_threshold_ties_are_frozen_as_normal() -> None:
    scores = pd.DataFrame(
        {"source": ["a", "a", "b", "b"], "score": [0.5, 0.6, 0.5, 0.4]}
    )
    result = runner.fpr_summary(scores, threshold=0.5)
    assert result["by_source"]["a"]["false_positives"] == 1
    assert result["by_source"]["b"]["false_positives"] == 0


def test_source_balanced_bootstrap_does_not_weight_large_source_more() -> None:
    result = runner.source_balanced_bootstrap(
        [0.0, 0.0, 10.0, 10.0, 10.0, 10.0],
        ["small", "small", "large", "large", "large", "large"],
        ["small", "large"],
        replicates=50,
        seed=7,
    )
    assert result["source_balanced_mean"] == pytest.approx(5.0)
    assert result["source_means"] == {"small": 0.0, "large": 10.0}


def test_source_balanced_bootstrap_ci_matches_frozen_seeded_oracle() -> None:
    values = np.asarray([-2.0, 0.0, 1.0, 4.0, 7.0, 9.0])
    labels = np.asarray(["a", "a", "a", "b", "b", "b"])
    replicates = 23
    seed = 314159
    result = runner.source_balanced_bootstrap(
        values, labels, ["a", "b"], replicates=replicates, seed=seed
    )
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == source) for source in ("a", "b")]
    expected = np.asarray(
        [
            np.mean(
                [np.mean(values[rng.choice(group, len(group), replace=True)]) for group in groups]
            )
            for _ in range(replicates)
        ]
    )
    np.testing.assert_allclose(
        result["ci95"], np.quantile(expected, (0.025, 0.975), method="linear")
    )


@pytest.mark.parametrize(
    ("real_pass", "unlock"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_genimage_manifest_is_never_parsed_by_real_only_runner(
    monkeypatch: pytest.MonkeyPatch,
    real_pass: bool,
    unlock: bool,
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("deferred manifest was touched")

    monkeypatch.setattr(pd, "read_csv", forbidden)
    ledger = runner.AccessLedger()
    with pytest.raises(runner.ProtocolViolation, match="disabled"):
        runner.maybe_load_genimage_manifest(
            r"Z:\tripwire\fake.csv",
            real_gate_passed=real_pass,
            unlock_genimage=unlock,
            ledger=ledger,
        )
    assert not ledger.events


def test_access_ledger_denies_every_deferred_kind_even_after_real_pass() -> None:
    ledger = runner.AccessLedger()
    ledger.authorize_downstream(real_gate_passed=True, unlock=True)
    for kind in ("genimage", "fake", "chameleon"):
        with pytest.raises(runner.ProtocolViolation, match="forbidden"):
            ledger.register(
                rf"Z:\tripwire\{kind}.csv",
                operation="read_csv",
                kind=kind,
                purpose="forbidden in real-only runner",
            )
        assert ledger.events[-1].allowed is False
        assert ledger.events[-1].path_literal_sha256 == "not-computed-before-authorization"
        assert ledger.events[-1].path_basename == "<deferred-redacted>"


def test_cli_has_no_deferred_dataset_arguments() -> None:
    with pytest.raises(SystemExit):
        runner.parse_args(["--genimage-manifest", r"Z:\tripwire\fake.csv"])


def test_aggregate_requires_exactly_all_eight_registered_gates() -> None:
    passing = {name: {"passed": True} for name in runner.REAL_GATE_NAMES}
    result = runner.aggregate_real_gates(passing)
    assert result == {
        "gate_order": list(runner.REAL_GATE_NAMES),
        "passed_count": 8,
        "required_count": 8,
        "passed": True,
    }
    passing[runner.REAL_GATE_NAMES[-1]] = {"passed": False}
    assert runner.aggregate_real_gates(passing)["passed"] is False
    with pytest.raises(runner.ProtocolViolation, match="gate set changed"):
        runner.aggregate_real_gates({name: {"passed": True} for name in runner.REAL_GATE_NAMES[:-1]})


def _synthetic_loso_indices() -> dict[str, pd.DataFrame]:
    keys = (
        "scale_original",
        "reference_original",
        "reference_jpeg95",
        "reference_resize0875",
        "direction_original",
        "direction_fine_fit",
        "direction_rotation_fit",
        "direction_excess_fit",
        "intervention_original",
        "intervention_fine_gate",
        "intervention_rotation_gate",
        "threshold_original",
        "heldout_original",
    )
    result: dict[str, pd.DataFrame] = {}
    for key_index, key in enumerate(keys):
        result[key] = pd.DataFrame(
            {
                "source": list(runner.SOURCES),
                "score_payload": [
                    10.0 * key_index + source_index
                    for source_index in range(len(runner.SOURCES))
                ],
            }
        )
    return result


@pytest.mark.parametrize("heldout_source", runner.SOURCES)
def test_controlled_loso_fold_builder_has_five_to_four_poison_isolation(
    heldout_source: str,
) -> None:
    def fit_operator(indices, *, fit_sources, protocol):
        observed = {
            str(source)
            for frame in indices.values()
            for source in frame["source"].astype(str).unique()
        }
        assert observed == set(fit_sources)
        signature = float(
            sum(frame["score_payload"].to_numpy(np.float64).sum() for frame in indices.values())
        )
        state = SimpleNamespace(
            signature=signature,
            calibrator=SimpleNamespace(signature=signature),
            geometry=SimpleNamespace(signature=signature),
            ray_matrix=np.asarray([[1.0]], dtype=np.float64),
        )
        return state, {"ray_set": {"admitted": True}, "test_signature": signature}, {}

    def extract_features(index, calibrator):
        return index.copy()

    def score_features(features, geometry, ray_matrix):
        result = features[["source"]].copy()
        result["score"] = (
            features["score_payload"].to_numpy(np.float64) + float(geometry.signature)
        )
        return result

    fit_sources = tuple(source for source in runner.SOURCES if source != heldout_source)

    def build(indices):
        return runner.build_complete_refit_fold(
            indices,
            heldout_source=heldout_source,
            fit_sources=fit_sources,
            protocol={},
            fit_operator_fn=fit_operator,
            extract_feature_fn=extract_features,
            score_feature_fn=score_features,
        )

    baseline_indices = _synthetic_loso_indices()
    baseline = build(baseline_indices)

    heldout_poison = {key: frame.copy() for key, frame in baseline_indices.items()}
    heldout_mask = heldout_poison["direction_original"]["source"].eq(heldout_source)
    heldout_poison["direction_original"].loc[heldout_mask, "score_payload"] += 1e6
    heldout_changed = build(heldout_poison)
    assert heldout_changed.operator_state.signature == baseline.operator_state.signature
    assert heldout_changed.diagnostics["threshold"] == baseline.diagnostics["threshold"]

    retained_poison = {key: frame.copy() for key, frame in baseline_indices.items()}
    retained_mask = retained_poison["direction_original"]["source"].eq(fit_sources[0])
    retained_poison["direction_original"].loc[retained_mask, "score_payload"] += 1e6
    retained_changed = build(retained_poison)
    assert retained_changed.operator_state.signature != baseline.operator_state.signature
    assert retained_changed.diagnostics["threshold"] != baseline.diagnostics["threshold"]

    assert baseline.diagnostics["source_partition_applied_before_fit"] is True
    assert baseline.diagnostics["heldout_source_absent_from_every_fit_index"] is True
    for observed_sources in baseline.diagnostics["fit_index_sources"].values():
        assert set(observed_sources) == set(fit_sources)
