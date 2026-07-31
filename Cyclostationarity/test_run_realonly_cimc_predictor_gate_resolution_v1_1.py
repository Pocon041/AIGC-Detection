from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mini_v1_1 as mini
import run_realonly_cimc_predictor_gate_resolution_v1_1 as audit


def _digest(value: str, length: int = 64) -> str:
    return full.sha256_text(value)[:length]


def _synthetic_revised_manifest() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for source in full.SOURCES:
        for role in full.REVISED_ROLES:
            for rank in range(full.ROLE_COUNTS[role]):
                token = f"{source}|{role}|{rank}"
                rows.append(
                    {
                        "path": rf"Z:\metadata-only\{source}\{role}\{rank:04d}.png",
                        "source": source,
                        "role": role,
                        "role_rank": rank,
                        "content_sha256": _digest(f"content|{token}"),
                        "phash64": _digest(f"phash|{token}", 16),
                    }
                )
    return pd.DataFrame(rows)


def _locked_protocol() -> dict[str, object]:
    return json.loads(audit.DEFAULT_PROTOCOL.read_text(encoding="utf-8"))


def test_budget_is_hard_capped_at_480_forwards_and_two_formal_roles() -> None:
    budget = audit.inference_budget()
    assert budget["unique_real_images"] == 480
    assert budget["maximum_image_variant_forwards"] == 480
    assert budget["stage_image_variant_forwards"] == {
        "scale_original": 320,
        "predictor_original": 160,
    }
    assert budget["role_counts_per_source"] == {
        "scale_fit": 64,
        "predictor_gate": 32,
    }
    assert budget["hard_stop_after_stage"] == "predictor_original"


def test_extraction_plan_has_only_original_scale_and_predictor_stages() -> None:
    assert [(item.key, item.role, item.variant.name) for item in audit.EXTRACTION_PLAN] == [
        ("scale_original", "scale_fit", "original"),
        ("predictor_original", "predictor_gate", "original"),
    ]
    assert audit.DEFAULT_CACHE == mini.DEFAULT_CACHE


def test_manifest_selects_only_exact_full_formal_prefixes_order_invariant() -> None:
    revised = _synthetic_revised_manifest()
    selected, selection_audit = audit.build_resolution_manifest(revised)
    shuffled, _ = audit.build_resolution_manifest(
        revised.sample(frac=1.0, random_state=20260731).reset_index(drop=True)
    )
    assert len(selected) == 480
    assert set(selected["role"].astype(str)) == {"scale_fit", "predictor_gate"}
    assert set(selected["content_sha256"]) == set(shuffled["content_sha256"])
    for source in full.SOURCES:
        for role, count in audit.AUDIT_ROLE_COUNTS.items():
            group = selected.loc[
                selected["source"].astype(str).eq(source)
                & selected["role"].astype(str).eq(role)
            ]
            assert group["role_rank"].tolist() == list(range(count))
    assert selection_audit["selected_unique_real_images"] == 480


@pytest.mark.parametrize("failure", ["underfull", "noncontiguous"])
def test_manifest_rejects_any_formal_prefix_drift(failure: str) -> None:
    revised = _synthetic_revised_manifest()
    mask = revised["source"].eq(full.SOURCES[0]) & revised["role"].eq("scale_fit")
    target = revised.index[mask][-1]
    if failure == "underfull":
        revised = revised.drop(index=target)
    else:
        revised.loc[target, "role_rank"] = 64
    with pytest.raises(full.ProtocolViolation):
        audit.build_resolution_manifest(revised)


def test_loader_hashes_every_selected_byte_source_and_no_unselected_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revised = _synthetic_revised_manifest()
    selected, _ = audit.build_resolution_manifest(revised)
    claimed = dict(
        zip(selected["path"].astype(str), selected["content_sha256"].astype(str), strict=True)
    )
    observed: list[str] = []
    monkeypatch.setattr(full, "ledger_read_csv", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(
        full,
        "build_revised_real_manifest",
        lambda _parent: (revised, {"formal_metadata": True}),
    )

    def fake_sha(path: str | Path, *args: object, **kwargs: object) -> str:
        literal = str(path)
        observed.append(literal)
        return claimed[literal]

    monkeypatch.setattr(full, "ledger_sha256_file", fake_sha)
    loaded, manifest_audit = audit.load_and_verify_resolution_manifest(
        r"Z:\metadata-only\real_manifest.csv", full.AccessLedger()
    )
    assert len(observed) == 480
    assert set(observed) == set(claimed)
    assert set(loaded["role"].astype(str)) == {"scale_fit", "predictor_gate"}
    assert manifest_audit["verified_selected_file_count"] == 480


def test_unlocked_protocol_is_rejected_before_any_real_event() -> None:
    protocol = _locked_protocol()
    protocol["locked"] = False
    ledger = full.AccessLedger()
    with pytest.raises(full.ProtocolViolation):
        audit.verify_pre_real_authorization(protocol, ledger)
    assert ledger.events == []


def test_registered_implementation_hash_drift_is_rejected_before_real(
    tmp_path: Path,
) -> None:
    protocol = _locked_protocol()
    protocol["implementation"]["runner_sha256"] = "0" * 64
    protocol["implementation"]["protocol_canonical_sha256_excluding_self"] = None
    protocol["implementation"][
        "protocol_canonical_sha256_excluding_self"
    ] = full.canonical_protocol_sha256(protocol)
    path = tmp_path / "hash_drift.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    ledger = full.AccessLedger()
    with pytest.raises(full.ProtocolViolation, match="runner SHA256 mismatch"):
        mini.load_formally_authorized_protocol(path, ledger)
    assert ledger.events
    assert all(event.kind.casefold() == "implementation" for event in ledger.events)
    assert not any(event.kind.casefold() == "real" for event in ledger.events)


def test_extractor_invokes_exactly_two_stages_with_frozen_counts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected, _ = audit.build_resolution_manifest(_synthetic_revised_manifest())
    calls: list[tuple[str, str, int, set[str]]] = []

    def fake_ensure(
        metadata: pd.DataFrame,
        variant: object,
        **kwargs: object,
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        calls.append(
            (
                str(kwargs["stage"]),
                str(variant.name),
                len(metadata),
                set(metadata["role"].astype(str)),
            )
        )
        return metadata.copy(), {"created": len(metadata), "reused": 0, "repaired": 0}

    monkeypatch.setattr(full, "ensure_variant_artifacts", fake_ensure)
    indices, extraction = audit.extract_two_registered_stages(
        selected,
        predictor=object(),
        checkpoint_sha256="a" * 64,
        cache_root=tmp_path / "cache",
        output=tmp_path / "output",
        image_chunk_size=4,
        inference_batch_size=18,
        ledger=full.AccessLedger(),
    )
    assert calls == [
        ("scale_original", "original", 320, {"scale_fit"}),
        ("predictor_original", "original", 160, {"predictor_gate"}),
    ]
    assert tuple(indices) == ("scale_original", "predictor_original")
    assert set(extraction) == {"scale_original|original", "predictor_original|original"}


def test_postmortem_uses_only_discovery_excluded_ranks_and_no_forwards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: list[dict[str, object]] = []
    for source in full.SOURCES:
        for rank in range(32):
            rows.append(
                {
                    "path": f"{source}-{rank}",
                    "source": source,
                    "role": "predictor_gate",
                    "role_rank": rank,
                    "artifact_path": f"artifact-{source}-{rank}",
                }
            )
    index = pd.DataFrame(rows)
    accessed: list[int] = []

    def fake_artifact(record: dict[str, object]) -> dict[str, np.ndarray]:
        rank = int(record["role_rank"])
        accessed.append(rank)
        q = np.full((9, 2, 2), 0.25 + rank / 100.0, dtype=np.float64)
        return {
            "q": q,
            "unconditional_q": q + 0.5,
            "scale": np.full_like(q, 0.8),
            "target_scale": np.full(9, 1.1, dtype=np.float64),
        }

    monkeypatch.setattr(full, "_artifact_from_index_row", fake_artifact)
    calibrator = SimpleNamespace(
        center=np.linspace(-0.10, 0.10, 9),
        scale=np.linspace(0.90, 1.10, 9),
    )
    result, row_frame = audit.mechanism_postmortem_replication(
        index, calibrator, {"seeds": {"bootstrap": 2026073101}}
    )
    assert len(row_frame) == 140
    assert set(accessed) == set(range(4, 32))
    assert len(accessed) == 140
    assert result["discovery_excluded_rank_interval"] == [0, 4]
    assert result["replication_rank_interval"] == [4, 32]
    assert result["additional_model_forwards"] == 0
    assert result["decision_role"] == "report_only_never_gate_pass_or_tuning"
    assert result["affects_frozen_predictor_decision"] is False
    assert set(result["nll_delta_calibrated_minus_raw"]) == {
        "full_affine",
        "center_only",
        "scale_only",
    }
    assert set(result["conditional_vs_registered_marginal_nll_delta"]) == {
        "raw_conditional",
        "calibrated_conditional",
    }
    assert np.allclose(
        row_frame["calibrated_conditional_minus_marginal_nll_delta"],
        row_frame["raw_conditional_minus_marginal_nll_delta"]
        + row_frame["full_affine_nll_delta"],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "argument",
    [
        "--genimage-manifest",
        "--unlock-genimage",
        "--fake-manifest",
        "--chameleon-manifest",
        "--direction-count",
        "--reference-count",
        "--threshold-count",
        "--heldout-count",
    ],
)
def test_cli_has_no_deferred_or_later_role_api(argument: str) -> None:
    with pytest.raises(SystemExit):
        audit.parse_args([argument, "forbidden"])


def test_resolution_record_can_never_encode_formal_pass_or_unlock() -> None:
    record = audit.predictor_resolution_record(
        {"passed": True, "calibrated_minus_raw_nll": {"ci95": [-0.2, -0.1]}}
    )
    assert record["full_frozen_predictor_criterion_met"] is True
    assert record["formal_d0_pass"] is None
    assert record["formal_d0_pass_eligible"] is False
    assert record["downstream_unlock"] is False
    assert "passed" not in record


def test_run_output_forces_stop_and_postmortem_cannot_change_decision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}", encoding="utf-8")
    selected = pd.DataFrame(
        {
            "path": ["placeholder"],
            "source": [full.SOURCES[0]],
            "role": ["predictor_gate"],
            "role_rank": [0],
        }
    )
    scale_index = pd.DataFrame({"source": list(full.SOURCES)})
    predictor_index = pd.DataFrame({"source": list(full.SOURCES)})
    monkeypatch.setattr(
        audit,
        "verify_pre_real_authorization",
        lambda protocol, ledger: {"verified": True},
    )
    monkeypatch.setattr(
        audit,
        "exploratory_implementation_snapshot",
        lambda ledger: {"registered_as_formal_protocol_implementation": False},
    )
    monkeypatch.setattr(
        full,
        "verify_real_parents",
        lambda protocol, ledger, root: {
            "real_manifest_path": "manifest.csv",
            "predictor_path": "predictor.pt",
            "predictor_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        audit,
        "load_and_verify_resolution_manifest",
        lambda path, ledger: (selected, {"verified_selected_file_count": 480}),
    )
    monkeypatch.setattr(full, "load_predictor", lambda path, device: object())
    monkeypatch.setattr(
        audit,
        "extract_two_registered_stages",
        lambda *args, **kwargs: (
            {
                "scale_original": scale_index,
                "predictor_original": predictor_index,
            },
            {
                "scale_original|original": {"created": 0, "reused": 320},
                "predictor_original|original": {"created": 0, "reused": 160},
            },
        ),
    )
    monkeypatch.setattr(full, "fit_affine_calibrator", lambda *args: object())
    monkeypatch.setattr(
        full,
        "predictor_affine_gate",
        lambda *args: (
            {"passed": True, "calibrated_minus_raw_nll": {"ci95": [-0.2, -0.1]}},
            pd.DataFrame({"source": list(full.SOURCES)}),
        ),
    )
    monkeypatch.setattr(
        audit,
        "mechanism_postmortem_replication",
        lambda *args: (
            {
                "analysis_kind": "mechanism_postmortem_replication",
                "affects_frozen_predictor_decision": False,
                "nll_delta_calibrated_minus_raw": {
                    "full_affine": {"source_balanced_mean": 999.0}
                },
            },
            pd.DataFrame({"source": list(full.SOURCES)}),
        ),
    )
    result = audit.run_resolution_audit(
        {},
        protocol_path=protocol_path,
        output=tmp_path / "output",
        cache_root=tmp_path / "cache",
        device="cpu",
        image_chunk_size=1,
        inference_batch_size=1,
        ledger=full.AccessLedger(),
    )
    assert result["status"] == "forced_stop_after_predictor_gate"
    assert result["summary"]["full_frozen_predictor_criterion_met"] is True
    assert result["summary"]["formal_d0_pass"] is None
    assert result["summary"]["formal_d0_pass_eligible"] is False
    assert result["summary"]["downstream_unlock"] is False
    assert result["summary"]["next_stage_executed"] is False
    assert result["mechanism_postmortem_replication"][
        "affects_frozen_predictor_decision"
    ] is False


def test_report_is_explicitly_exploratory_and_never_unlocks(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    audit.write_report(
        path,
        {
            "inference_budget": audit.inference_budget(),
            "extraction": {},
            "predictor_gate_resolution": {
                "full_frozen_predictor_criterion_met": True,
                "calibrated_minus_raw_nll": {"ci95": [-0.1, -0.01]},
            },
            "mechanism_postmortem_replication": {
                "nll_delta_calibrated_minus_raw": {}
            },
        },
    )
    text = path.read_text(encoding="utf-8")
    assert "never a formal D0 PASS" in text
    assert "Downstream unlock: `False`" in text
    assert "Ranks `0:4` per source are discovery-excluded" in text
    assert "zero extra model forwards" in text
