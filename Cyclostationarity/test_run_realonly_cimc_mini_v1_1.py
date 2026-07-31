"""Image-free tests for the exploratory CIMC mini preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mini_v1_1 as mini


ROOT = Path(__file__).resolve().parent


def _digest(value: str, length: int = 64) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _synthetic_revised_manifest() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    selection_order = 0
    for source in full.SOURCES:
        for role in full.REVISED_ROLES:
            for rank in range(full.ROLE_COUNTS[role]):
                identity = f"{source}|{role}|{rank}"
                rows.append(
                    {
                        "path": rf"Z:\real-only-tripwire\{source}\{role}\{rank:03d}.png",
                        "source": source,
                        "role": role,
                        "role_rank": rank,
                        "parent_role": "synthetic_parent",
                        "label": "real",
                        "selection_order": selection_order,
                        "content_sha256": _digest("content|" + identity),
                        "phash64": _digest("phash|" + identity, 16),
                    }
                )
                selection_order += 1
    return pd.DataFrame(rows)


def _protocol() -> dict[str, object]:
    return json.loads((ROOT / "cimc_d0_protocol_v1_1.json").read_text(encoding="utf-8"))


def _locked_protocol() -> dict[str, object]:
    protocol = _protocol()
    protocol["locked"] = True
    implementation = protocol["implementation"]
    implementation["feature_module_sha256"] = full.sha256_file(
        ROOT / implementation["feature_module"]
    )
    implementation["intervention_module_sha256"] = full.sha256_file(
        ROOT / implementation["intervention_module"]
    )
    implementation["runner_sha256"] = full.sha256_file(ROOT / implementation["runner"])
    implementation["protocol_markdown_sha256"] = full.sha256_file(
        ROOT / implementation["protocol_markdown"]
    )
    implementation["runtime_dependencies"] = {
        relative: full.sha256_file(ROOT / relative)
        for relative in full.EXPECTED_RUNTIME_DEPENDENCY_PATHS
    }
    implementation["tests_sha256"] = full.canonical_file_set_sha256(
        implementation["tests"], ROOT
    )[0]
    implementation["protocol_canonical_sha256_excluding_self"] = (
        full.canonical_protocol_sha256(protocol)
    )
    return protocol


def test_budget_is_exactly_240_real_images_and_600_variant_forwards() -> None:
    budget = mini.mini_inference_budget()
    assert budget["mini"]["unique_real_images"] == 240
    assert budget["mini"]["maximum_image_variant_inferences"] == 600
    assert budget["formal_full_reference"]["unique_real_images"] == 1920
    assert budget["formal_full_reference"]["maximum_image_variant_inferences"] == 4840
    assert budget["maximum_forward_fraction_of_formal"] == pytest.approx(600 / 4840)
    assert 0.10 <= budget["maximum_forward_fraction_of_formal"] <= 0.15
    assert mini.DEFAULT_CACHE != full.DEFAULT_CACHE


def test_extraction_plan_uses_only_registered_real_roles_and_formal_variants() -> None:
    assert {stage.role for stage in mini.EXTRACTION_PLAN} == set(full.REVISED_ROLES)
    assert len({stage.key for stage in mini.EXTRACTION_PLAN}) == len(mini.EXTRACTION_PLAN)
    assert all(isinstance(stage.variant, full.VariantSpec) for stage in mini.EXTRACTION_PLAN)
    assert not any(
        token in stage.key.casefold()
        for stage in mini.EXTRACTION_PLAN
        for token in ("fake", "genimage", "chameleon")
    )


def test_prefix_selection_is_exact_content_isolated_and_order_invariant() -> None:
    revised = _synthetic_revised_manifest()
    selected, audit = mini.build_mini_manifest(revised.sample(frac=1.0, random_state=19))
    selected_again, _ = mini.build_mini_manifest(revised.sample(frac=1.0, random_state=23))
    assert len(selected) == 240
    assert audit["content_sha256_duplicates"] == 0
    assert audit["cross_role_phash_distance_at_most_2_overlap"] == 0
    assert not selected["content_sha256"].duplicated().any()
    assert set(selected["content_sha256"]) == set(selected_again["content_sha256"])
    for source in full.SOURCES:
        for role, count in mini.MINI_ROLE_COUNTS.items():
            group = selected.loc[
                selected["source"].eq(source) & selected["role"].eq(role)
            ]
            assert group["role_rank"].tolist() == list(range(count))


def test_prefix_selection_rejects_noncontiguous_or_underfull_formal_role() -> None:
    revised = _synthetic_revised_manifest()
    target = revised.index[
        revised["source"].eq(full.SOURCES[0])
        & revised["role"].eq("scale_fit")
        & revised["role_rank"].eq(0)
    ][0]
    noncontiguous = revised.copy()
    noncontiguous.loc[target, "role_rank"] = 999
    with pytest.raises(full.ProtocolViolation, match="role_rank"):
        mini.build_mini_manifest(noncontiguous)
    underfull = revised.drop(index=target)
    with pytest.raises(full.ProtocolViolation, match="Formal role metadata changed"):
        mini.build_mini_manifest(underfull)


def test_only_selected_prefix_paths_are_hashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revised = _synthetic_revised_manifest()
    selected, _ = mini.build_mini_manifest(revised)
    claimed = dict(zip(selected["path"].astype(str), selected["content_sha256"].astype(str)))
    touched: list[str] = []

    monkeypatch.setattr(full, "ledger_read_csv", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(
        full,
        "build_revised_real_manifest",
        lambda _parent: (revised, {"synthetic": True}),
    )

    def fake_hash(path, ledger, *, kind, purpose):
        literal = str(path)
        touched.append(literal)
        assert kind == "real"
        return claimed[literal]

    monkeypatch.setattr(full, "ledger_sha256_file", fake_hash)
    observed, audit = mini.load_and_verify_mini_manifest(
        r"Z:\metadata-only\real_manifest.csv", full.AccessLedger()
    )
    assert len(observed) == 240
    assert audit["verified_selected_file_count"] == 240
    assert set(touched) == set(claimed)
    assert len(touched) == 240
    unselected = set(revised["path"].astype(str)) - set(claimed)
    assert not (set(touched) & unselected)


def test_exploratory_semantic_validation_does_not_fabricate_or_mutate_lock() -> None:
    protocol = _protocol()
    before = json.dumps(protocol, sort_keys=True)
    result = mini.validate_exploratory_protocol_snapshot(protocol)
    assert json.dumps(protocol, sort_keys=True) == before
    assert result["lock_fields_ignored_not_fabricated"] is True
    assert result["formal_lock_or_provenance_claimed"] is False
    assert result["formal_pass_eligible"] is False
    assert result["source_protocol_locked"] is bool(protocol["locked"])


def test_exploratory_semantic_validation_rejects_scientific_drift() -> None:
    protocol = _protocol()
    protocol["real_only_gates"]["threshold"]["decision_operator"] = ">="
    with pytest.raises(full.ProtocolViolation, match="decision operator"):
        mini.validate_exploratory_protocol_snapshot(protocol)


def test_unlocked_protocol_fails_before_any_real_ledger_event(tmp_path: Path) -> None:
    protocol = _protocol()
    protocol["locked"] = False
    path = tmp_path / "unlocked.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    ledger = full.AccessLedger()
    with pytest.raises(full.ProtocolViolation, match="must be locked"):
        mini.load_formally_authorized_protocol(path, ledger)
    assert ledger.events
    assert all(event.kind == "implementation" for event in ledger.events)
    assert not any(event.kind == "real" for event in ledger.events)


def test_implementation_hash_drift_fails_before_any_real_ledger_event(
    tmp_path: Path,
) -> None:
    protocol = _locked_protocol()
    protocol["implementation"]["runner_sha256"] = "0" * 64
    protocol["implementation"]["protocol_canonical_sha256_excluding_self"] = (
        full.canonical_protocol_sha256(protocol)
    )
    path = tmp_path / "hash-drift.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    ledger = full.AccessLedger()
    with pytest.raises(full.ProtocolViolation, match="runner SHA256 mismatch"):
        mini.load_formally_authorized_protocol(path, ledger)
    assert ledger.events
    assert all(event.kind == "implementation" for event in ledger.events)
    assert not any(event.kind == "real" for event in ledger.events)


def test_predictor_diagnostic_fail_fast_stops_all_later_extraction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    revised = _synthetic_revised_manifest()
    selected, _ = mini.build_mini_manifest(revised)
    extracted: list[str] = []

    monkeypatch.setattr(full, "validate_locked_protocol", lambda _protocol: None)
    monkeypatch.setattr(
        mini,
        "validate_exploratory_protocol_snapshot",
        lambda _protocol: {"formal_pass_eligible": False},
    )
    monkeypatch.setattr(
        mini,
        "exploratory_implementation_snapshot",
        lambda protocol, ledger: {"registered_as_formal_protocol_implementation": False},
    )
    monkeypatch.setattr(full, "synthetic_numeric_audit", lambda protocol: {})
    monkeypatch.setattr(
        full,
        "verify_real_parents",
        lambda protocol, ledger, root: {
            "real_manifest_path": "metadata.csv",
            "predictor_path": "predictor.pt",
            "predictor_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        mini,
        "load_and_verify_mini_manifest",
        lambda parent, ledger: (selected, {"verified_selected_file_count": 240}),
    )
    monkeypatch.setattr(full, "load_predictor", lambda path, device: object())

    def fake_extract(metadata, variant, **kwargs):
        extracted.append(str(kwargs["stage"]))
        frame = metadata.copy()
        frame["variant"] = variant.name
        return frame, {"stage": kwargs["stage"]}

    monkeypatch.setattr(full, "ensure_variant_artifacts", fake_extract)
    monkeypatch.setattr(full, "fit_affine_calibrator", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        full,
        "predictor_affine_gate",
        lambda *args, **kwargs: (
            {"passed": False, "diagnostic": "synthetic fail-fast"},
            pd.DataFrame({"source": list(full.SOURCES)}),
        ),
    )
    monkeypatch.setattr(
        full,
        "fit_operator_state",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("operator fit must not run after predictor failure")
        ),
    )
    monkeypatch.setattr(full, "environment_audit", lambda: {})
    monkeypatch.setattr(full, "sha256_file", lambda path: "b" * 64)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}", encoding="utf-8")
    result = mini.run_mini_preflight(
        {},
        protocol_path=protocol_path,
        output=tmp_path / "out",
        cache_root=tmp_path / "cache",
        device="cpu",
        image_chunk_size=2,
        inference_batch_size=2,
        ledger=full.AccessLedger(),
        formal_implementation_audit={"verified": True},
    )
    assert extracted == ["scale_original", "predictor_original"]
    assert result["fail_fast"] is True
    assert result["summary"]["formal_d0_pass"] is None
    assert result["diagnostics"]["numerics_locality"]["computed"] is False


@pytest.mark.parametrize(
    "argument",
    (
        "--genimage-manifest",
        "--fake-manifest",
        "--chameleon-manifest",
        "--unlock-genimage",
    ),
)
def test_cli_has_no_deferred_dataset_or_unlock_argument(argument: str) -> None:
    with pytest.raises(SystemExit):
        mini.parse_args([argument, r"Z:\tripwire\must-not-be-touched.csv"])


def test_mini_summary_can_never_encode_formal_pass() -> None:
    diagnostics = {
        name: {
            "full_criterion_met_on_mini_sample": True,
            "formal_pass_eligible": False,
        }
        for name in full.REAL_GATE_NAMES
    }
    summary = mini._criterion_summary(diagnostics)
    assert summary["criterion_met_count"] == 8
    assert summary["formal_d0_pass"] is None
    assert summary["formal_d0_pass_eligible"] is False
    assert "passed" not in summary


def test_mini_threshold_ties_remain_normal_under_strict_greater_than() -> None:
    scores = pd.DataFrame(
        {"source": ["a", "a", "b", "b"], "score": [0.5, 0.6, 0.5, 0.4]}
    )
    result = full.fpr_summary(scores, threshold=0.5)
    assert result["comparison"] == ">"
    assert result["by_source"]["a"]["false_positives"] == 1
    assert result["by_source"]["b"]["false_positives"] == 0


def test_report_marks_fpr_and_loso_as_diagnostic_only(tmp_path: Path) -> None:
    metrics = {
        "summary": {
            "computed_count": 8,
            "required_diagnostic_count": 8,
            "formal_d0_pass": None,
        },
        "inference_budget": mini.mini_inference_budget(),
        "diagnostics": {
            "untouched_real": {
                "fpr": {"source_balanced_fpr": 0.0},
                "zero_false_positive_wilson_upper95_per_source": full.wilson_interval(0, 8)[1],
            },
            "complete_post_predictor_calibration_loso": {"computed": True},
        },
    }
    path = tmp_path / "report.md"
    mini.write_report(path, metrics)
    text = path.read_text(encoding="utf-8")
    assert "not a formal D0 PASS/FAIL" in text
    assert "cannot unlock downstream" in text
    assert "0.324408" in text
    assert "descriptive only" in text
    assert "wiring/stability diagnostic" in text


def test_failure_and_success_contracts_have_no_formal_aggregate_pass() -> None:
    record = mini._diagnostic_record({"passed": True, "value": 1})
    assert "passed" not in record
    assert record["full_criterion_met_on_mini_sample"] is True
    assert record["formal_pass_eligible"] is False
    missing = mini._not_computable("synthetic")
    assert missing["full_criterion_met_on_mini_sample"] is None
    assert missing["formal_pass_eligible"] is False
