"""Image-free tests for the bounded CIMC mechanism-ray screen."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mechanism_screen_v1_1 as screen


ROOT = Path(__file__).resolve().parent


def _digest(value: str, length: int = 64) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _synthetic_revised_manifest() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    order = 0
    for source in full.SOURCES:
        for role in full.REVISED_ROLES:
            for rank in range(full.ROLE_COUNTS[role]):
                identity = f"{source}|{role}|{rank}"
                rows.append(
                    {
                        "path": rf"Z:\real-tripwire\{source}\{role}\{rank:03d}.png",
                        "source": source,
                        "role": role,
                        "role_rank": rank,
                        "parent_role": "synthetic_parent",
                        "label": "real",
                        "selection_order": order,
                        "content_sha256": _digest("content|" + identity),
                        "phash64": _digest("phash|" + identity, 16),
                    }
                )
                order += 1
    return pd.DataFrame(rows)


def _fake_operator_result():
    first = np.zeros(19, dtype=np.float64)
    second = np.zeros(19, dtype=np.float64)
    first[0] = 1.0
    second[1] = 1.0
    rays = {
        "fine_detail_loss": SimpleNamespace(direction=first),
        "cross_scale_rotation": SimpleNamespace(direction=second),
    }
    state = SimpleNamespace(
        ray_names=("fine_detail_loss", "cross_scale_rotation"), rays=rays
    )
    stability = {
        name: {
            "retained_norm_fraction": 0.8,
            "minimum_cross_source_cosine": 0.7,
            "pairwise_source_cosines": {"a__b": 0.7},
            "squared_benign_nuisance_projection": 0.1,
            "retained_norm_passed": True,
            "cross_source_cosine_passed": True,
            "benign_projection_passed": True,
        }
        for name in rays
    }
    sensitivity = {
        name: {
            "intervention_auroc": 0.9,
            "per_source_paired_median_score_change": {
                source: 0.2 for source in full.SOURCES
            },
            "admitted": True,
            "exclusion_reasons": [],
        }
        for name in rays
    }
    audit = {
        "geometry": {
            "source_order": list(full.SOURCES),
            "source_nuisance_rank": 4,
            "benign_nuisance_rank": 2,
            "combined_nuisance_rank": 6,
            "within_source_covariance_eigenvalue_min": 0.02,
        },
        "candidate_stability": stability,
        "stability_eligible": {name: True for name in rays},
        "fine_loss_vs_excess_direction_report_only": {
            "defined": True,
            "direction_cosine": -0.4,
        },
        "intervention_sensitivity": sensitivity,
        "admitted_ray_names": list(rays),
        "ray_set": {
            "admitted": True,
            "reasons": [],
            "gram_condition": 1.0,
            "effective_rank": 2.0,
        },
    }
    return state, audit, {}


def _patch_image_free_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    predictor_passed: bool,
) -> tuple[pd.DataFrame, list[str]]:
    revised = _synthetic_revised_manifest()
    selected, _ = screen.build_screen_manifest(revised)
    stages: list[str] = []
    monkeypatch.setattr(full, "validate_locked_protocol", lambda protocol: None)
    monkeypatch.setattr(
        full,
        "verify_implementation_parents",
        lambda protocol, ledger, root: {"all_formal_hashes_verified": True},
    )
    monkeypatch.setattr(
        screen,
        "exploratory_implementation_snapshot",
        lambda ledger: {"registered_in_formal_protocol": False},
    )
    monkeypatch.setattr(
        full,
        "verify_real_parents",
        lambda protocol, ledger, root: {
            "predictor_path": "predictor.pt",
            "predictor_sha256": "a" * 64,
            "real_manifest_path": "real.csv",
        },
    )
    monkeypatch.setattr(
        screen,
        "load_and_verify_screen_manifest",
        lambda path, ledger: (
            selected,
            {"verified_selected_file_count": len(selected)},
        ),
    )
    monkeypatch.setattr(full, "load_predictor", lambda path, device: object())
    monkeypatch.setattr(full, "environment_audit", lambda: {"image_free": True})

    def fake_extract(metadata, variant, **kwargs):
        stages.append(str(kwargs["stage"]))
        frame = metadata.copy()
        frame["variant"] = variant.name
        return frame, {
            "stage": kwargs["stage"],
            "variant": variant.name,
            "range_by_source": {},
        }

    monkeypatch.setattr(full, "ensure_variant_artifacts", fake_extract)
    monkeypatch.setattr(full, "fit_affine_calibrator", lambda *args: object())
    monkeypatch.setattr(
        full,
        "predictor_affine_gate",
        lambda *args: (
            {"passed": predictor_passed, "synthetic_gate": True},
            pd.DataFrame({"source": list(full.SOURCES)}),
        ),
    )
    return selected, stages


def test_fixed_profile_budget_is_720_images_and_1280_artifact_accesses() -> None:
    budget = screen.mechanism_screen_budget()
    assert budget["selected_unique_real_images"] == 720
    assert budget["maximum_artifact_accesses"] == 1280
    assert budget["formal_predictor_stage_artifact_accesses"] == 480
    assert budget["post_predictor_incremental_maximum_artifact_accesses"] == 800
    assert screen.SCREEN_ROLE_COUNTS == {
        "scale_fit": 64,
        "predictor_gate": 32,
        "reference_fit": 16,
        "direction_fit": 16,
        "intervention_gate": 16,
    }
    assert screen.DEFAULT_CACHE == (
        ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"
    )


@pytest.mark.parametrize(
    "argument",
    (
        "--threshold-manifest",
        "--heldout-manifest",
        "--genimage-manifest",
        "--chameleon-manifest",
        "--unlock-genimage",
    ),
)
def test_stage_whitelist_excludes_threshold_heldout_loso_and_deferred_data(
    argument: str,
) -> None:
    assert [stage.key for stage in screen.PRE_GATE_PLAN] == [
        "scale_original",
        "predictor_original",
    ]
    assert len(screen.EXTRACTION_PLAN) == 12
    assert {stage.role for stage in screen.EXTRACTION_PLAN} == set(
        screen.SCREEN_ROLE_COUNTS
    )
    forbidden = ("threshold", "heldout", "loso", "fake", "genimage", "chameleon")
    assert not any(
        token in stage.key.casefold()
        for stage in screen.EXTRACTION_PLAN
        for token in forbidden
    )
    with pytest.raises(SystemExit):
        screen.parse_args([argument, "tripwire"])


def test_complete_formal_manifest_is_checked_before_exact_prefix_selection() -> None:
    revised = _synthetic_revised_manifest()
    selected, audit = screen.build_screen_manifest(
        revised.sample(frac=1.0, random_state=17)
    )
    assert len(selected) == 720
    assert audit["selected_unique_real_images"] == 720
    assert set(selected["role"]) == set(screen.SCREEN_ROLE_COUNTS)
    for source in full.SOURCES:
        for role, count in screen.SCREEN_ROLE_COUNTS.items():
            block = selected.loc[
                selected["source"].eq(source) & selected["role"].eq(role)
            ]
            assert block["role_rank"].tolist() == list(range(count))
    missing_unselected_role_row = revised.drop(
        revised.index[
            revised["source"].eq(full.SOURCES[0])
            & revised["role"].eq("heldout_real_gate")
        ][0]
    )
    with pytest.raises(full.ProtocolViolation, match="Formal role metadata changed"):
        screen.build_screen_manifest(missing_unselected_role_row)


def test_all_720_selected_image_bytes_are_verified_before_runner_cache_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revised = _synthetic_revised_manifest()
    selected, _ = screen.build_screen_manifest(revised)
    claimed = dict(
        zip(selected["path"].astype(str), selected["content_sha256"].astype(str))
    )
    touched: list[str] = []
    monkeypatch.setattr(full, "ledger_read_csv", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(
        full,
        "build_revised_real_manifest",
        lambda parent: (revised, {"complete_formal_manifest": True}),
    )

    def fake_hash(path, ledger, *, kind, purpose):
        assert kind == "real"
        touched.append(str(path))
        return claimed[str(path)]

    monkeypatch.setattr(full, "ledger_sha256_file", fake_hash)
    observed, audit = screen.load_and_verify_screen_manifest(
        r"Z:\metadata-only\real.csv", full.AccessLedger()
    )
    assert len(observed) == 720
    assert audit["verified_selected_file_count"] == 720
    assert touched == observed["path"].astype(str).tolist()


def test_formal_implementation_verification_precedes_every_real_parent_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        full,
        "validate_locked_protocol",
        lambda protocol: order.append("validate_lock"),
    )
    monkeypatch.setattr(
        full,
        "verify_implementation_parents",
        lambda protocol, ledger, root: order.append("verify_all_formal_hashes") or {},
    )
    monkeypatch.setattr(
        screen,
        "exploratory_implementation_snapshot",
        lambda ledger: order.append("snapshot_screen") or {},
    )

    def tripwire(*args, **kwargs):
        assert order == [
            "validate_lock",
            "verify_all_formal_hashes",
            "snapshot_screen",
        ]
        raise RuntimeError("real-parent-tripwire")

    monkeypatch.setattr(full, "verify_real_parents", tripwire)
    with pytest.raises(RuntimeError, match="real-parent-tripwire"):
        screen.run_mechanism_screen(
            {},
            protocol_path=tmp_path / "protocol.json",
            output=tmp_path / "out",
            cache_root=tmp_path / "cache",
            device="cpu",
            image_chunk_size=1,
            inference_batch_size=1,
            ledger=full.AccessLedger(),
        )


def test_predictor_gate_fail_fast_never_starts_post_gate_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, stages = _patch_image_free_run(monkeypatch, predictor_passed=False)
    result = screen.run_mechanism_screen(
        {},
        protocol_path=screen.DEFAULT_PROTOCOL,
        output=tmp_path / "out",
        cache_root=tmp_path / "cache",
        device="cpu",
        image_chunk_size=1,
        inference_batch_size=1,
        ledger=full.AccessLedger(),
        fit_operator_fn=lambda *args, **kwargs: pytest.fail("operator fit was reached"),
    )
    assert stages == [stage.key for stage in screen.PRE_GATE_PLAN]
    assert result["post_predictor_stages_started"] is False
    assert result["mechanism_diagnostics"] is None
    assert result["claims"]["formal_d0_pass"] is None
    assert result["claims"]["downstream_unlock_available"] is False


def test_formal_gate_success_calls_operator_hook_and_emits_only_provisional_screen_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected, stages = _patch_image_free_run(monkeypatch, predictor_passed=True)
    calls: list[dict[str, object]] = []

    def fit_hook(indices, *, fit_sources, protocol):
        calls.append(
            {
                "keys": tuple(indices),
                "sources": tuple(fit_sources),
                "protocol": protocol,
            }
        )
        return _fake_operator_result()

    result = screen.run_mechanism_screen(
        {},
        protocol_path=screen.DEFAULT_PROTOCOL,
        output=tmp_path / "out",
        cache_root=tmp_path / "cache",
        device="cpu",
        image_chunk_size=1,
        inference_batch_size=1,
        ledger=full.AccessLedger(),
        fit_operator_fn=fit_hook,
    )
    assert len(selected) == 720
    assert stages == [stage.key for stage in screen.EXTRACTION_PLAN]
    assert len(result["extraction_range_audits"]) == len(screen.EXTRACTION_PLAN)
    assert calls == [
        {
            "keys": tuple(stage.key for stage in screen.EXTRACTION_PLAN),
            "sources": tuple(full.SOURCES),
            "protocol": {},
        }
    ]
    mechanism = result["mechanism_diagnostics"]
    assert mechanism["geometry"]["combined_nuisance_rank"] == 6
    assert mechanism["geometry"]["within_source_covariance_eigenvalue_min"] == 0.02
    assert (
        mechanism["between_candidate_consensus_direction_cosines"]
        ["cross_scale_rotation__fine_detail_loss"]
        == pytest.approx(0.0)
    )
    sensitivity = mechanism["intervention_sensitivity_selection_reuse_audit"]
    assert all(
        item["unbiased_performance_estimate"] is False
        and set(item["per_source_paired_median_score_change"]) == set(full.SOURCES)
        for item in sensitivity.values()
    )
    encoded = str(mechanism).casefold()
    assert "admitted" not in encoded
    assert "_passed" not in encoded
    assert result["claims"]["formal_d0_pass"] is None
    assert result["claims"]["formal_d0_pass_eligible"] is False
    assert result["claims"]["downstream_unlock_available"] is False


def test_zero_provisional_ray_is_normal_inconclusive_screen_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, stages = _patch_image_free_run(monkeypatch, predictor_passed=True)

    def no_candidate(*args, **kwargs):
        raise ValueError("no candidate ray satisfies the frozen criteria")

    result = screen.run_mechanism_screen(
        {},
        protocol_path=screen.DEFAULT_PROTOCOL,
        output=tmp_path / "out",
        cache_root=tmp_path / "cache",
        device="cpu",
        image_chunk_size=1,
        inference_batch_size=1,
        ledger=full.AccessLedger(),
        fit_operator_fn=no_candidate,
    )
    assert stages == [stage.key for stage in screen.EXTRACTION_PLAN]
    assert result["claims"]["status"] == (
        "mechanism_criteria_not_met_or_fit_inconclusive"
    )
    assert result["mechanism_diagnostics"]["computed"] is False
    assert "no candidate ray" in result["mechanism_diagnostics"]["error"]
    assert len(result["extraction_range_audits"]) == len(screen.EXTRACTION_PLAN)
    assert result["claims"]["formal_d0_pass"] is None
