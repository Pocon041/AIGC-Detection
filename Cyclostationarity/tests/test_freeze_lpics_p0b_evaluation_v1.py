import json
from pathlib import Path

import pytest

import freeze_lpics_p0b_evaluation_v1 as freeze


def test_cli_has_only_output_surface():
    parser = freeze.build_argument_parser()
    destinations = {action.dest for action in parser._actions}
    assert destinations == {"help", "output"}


def test_explicit_hard_anchors_cover_missing_dependency_and_every_formal_csv():
    assert freeze.LPICS_CONTRAST_SHA256 == (
        "9862320724f84103d340e23e10ac5bacf3c3c4cbf533d13f9d95bbfe5f14ed5a"
    )
    assert freeze.EXPECTED_ARTIFACT_SHA256["cyclo_pilot/lpics_contrast.py"] == (
        freeze.LPICS_CONTRAST_SHA256
    )
    assert set(freeze.FORMAL_CSV_SHA256) == {
        path.relative_to(freeze.PROJECT_ROOT).as_posix()
        for path in freeze.FORMAL_ROOT.glob("*.csv")
    }
    assert all(
        path in freeze.EXPECTED_ARTIFACT_SHA256
        for path in freeze.FORMAL_CSV_SHA256
    )


def test_source_has_no_external_dataset_name_or_dataset_argument_surface():
    source = Path(freeze.__file__).read_text(encoding="utf-8").casefold()
    assert "genimage" not in source
    assert "chameleon" not in source
    assert "dda-coco" not in source
    assert "--dataset" not in source


def test_hash_verifier_fails_closed_on_drift(tmp_path):
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"frozen")
    expected = {"artifact.bin": freeze.sha256_file(artifact)}
    observed = freeze.verify_artifact_hashes(tmp_path, expected)
    assert observed["artifact.bin"]["verified"] is True
    artifact.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        freeze.verify_artifact_hashes(tmp_path, expected)


def test_formal_preflight_reaggregates_all_five_roles_without_mutation(tmp_path):
    output = tmp_path / "evaluation_freeze_v1.json"
    payload = freeze.run(output)
    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload["passed"] is True
    assert payload["method_change"] is False
    assert payload["model_recomputed"] is False
    assert payload["threshold_recomputed"] is False
    assert payload["descriptor_recomputed"] is False
    assert payload["dataset_content_access_count"] == 0
    assert payload["formal_metrics_gate"]["passed"] is True
    assert payload["formal_metrics_gate"][
        "later_evaluation_unlock_allowed"
    ] is True
    assert payload["formal_metrics_gate"][
        "external_or_generator_access_count_zero"
    ] is True
    assert payload["model_protocol_binding"]["protocol_sha256_bound"] is True
    assert payload["model_protocol_binding"][
        "parent_p0_protocol_sha256_bound"
    ] is True
    assert set(payload["five_stage_numerical_audit"]) == set(freeze.ROLE_SPECS)
    assert all(
        stage["passed"] and stage["matches_formal_metrics"]
        for stage in payload["five_stage_numerical_audit"].values()
    )
    assert payload["aggregate_numerical_gate"]["passed"] is True
    assert payload["cache_inventory"]["count"] == 720
    assert payload["cache_inventory"][
        "all_identity_and_payload_fingerprints_verified"
    ] is True
    assert len(payload["cache_inventory"]["artifacts"]) == 720


def test_output_cannot_overwrite_a_frozen_input_or_cache():
    with pytest.raises(RuntimeError, match="may not overwrite"):
        freeze._safe_output_path(freeze.FORMAL_ROOT / "real_only_metrics.json")
    cache_target = freeze.CACHE_ROOT / "audit.json"
    with pytest.raises(RuntimeError, match="may not overwrite"):
        freeze._safe_output_path(cache_target)
