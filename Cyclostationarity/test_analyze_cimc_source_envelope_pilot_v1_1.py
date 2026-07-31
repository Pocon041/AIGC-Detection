"""Image-free tests for the cache-only CIMC source-envelope pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze_cimc_source_envelope_pilot_v1_1 as pilot
import run_realonly_cimc_d0_v1_1 as full
from cyclo_pilot import conditional_innovation_cone as cone


def _unit(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def test_required_cache_surface_excludes_predictor_and_unrelated_variants() -> None:
    assert tuple(stage.key for stage in pilot.REQUIRED_STAGES) == (
        "scale_original",
        "reference_original",
        "reference_jpeg95",
        "reference_resize0875",
        "direction_original",
        "direction_rotation_fit",
        "intervention_original",
        "intervention_rotation_gate",
    )
    assert all(stage.role != "predictor_gate" for stage in pilot.REQUIRED_STAGES)
    assert all("fine" not in stage.key for stage in pilot.REQUIRED_STAGES)


def test_source_direction_geometry_matches_independent_gram_oracle() -> None:
    rays = np.stack(
        (
            _unit(1.0, 0.0, 0.0),
            _unit(0.0, 1.0, 0.0),
            _unit(1.0, 1.0, 0.0),
            _unit(2.0, 1.0, 0.0),
            _unit(1.0, 2.0, 0.0),
        ),
        axis=1,
    )
    names = tuple(f"source_{index}" for index in range(5))
    result = pilot.direction_geometry(rays, names)
    gram = rays.T @ rays
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.0)[::-1]
    expected_effective_rank = float(
        np.sum(eigenvalues) ** 2 / np.sum(eigenvalues**2)
    )
    np.testing.assert_allclose(result["gram_matrix"], gram, atol=1e-12)
    np.testing.assert_allclose(
        result["gram_eigenvalues_descending"], eigenvalues, atol=1e-12
    )
    assert result["numerical_rank"] == 2
    assert result["top2_gram_energy_fraction"] == pytest.approx(1.0)
    assert result["effective_rank_participation_ratio"] == pytest.approx(
        expected_effective_rank
    )


def test_nnls_envelope_and_rank2_span_have_literal_known_scores() -> None:
    rays = np.eye(2, dtype=np.float64)
    representations = np.asarray(
        [[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
        dtype=np.float64,
    )
    envelope = pilot._cone_scores(representations, rays, cone)
    span = pilot._span_scores(representations, np.eye(2, dtype=np.float64))
    np.testing.assert_allclose(envelope, [0.0, 1.0, 4.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(span, [1.0, 1.0, 4.0, 4.0], atol=1e-12)


def test_leave_one_source_reports_cone_span_and_heldout_intervention() -> None:
    rays = np.stack(
        (
            _unit(1.0, 0.0, 0.0),
            _unit(0.0, 1.0, 0.0),
            _unit(1.0, 1.0, 0.0),
            _unit(2.0, 1.0, 0.0),
            _unit(1.0, 2.0, 0.0),
        ),
        axis=1,
    )
    names = tuple(f"source_{index}" for index in range(5))
    labels = np.repeat(np.asarray(names, dtype=object), 2)
    original = np.zeros((10, 3), dtype=np.float64)
    intervened = np.repeat(rays.T, 2, axis=0)
    result = pilot.leave_one_source_audit(
        ray_matrix=rays,
        source_order=names,
        original_representations=original,
        intervened_representations=intervened,
        intervention_sources=labels,
        module=cone,
    )
    assert set(result) == set(names)
    for record in result.values():
        assert len(record["training_sources"]) == 4
        assert 0.0 <= record["cone_reconstruction"]["explained_energy_fraction"] <= 1.0
        assert record["full_linear_span_reconstruction"][
            "explained_energy_fraction"
        ] == pytest.approx(1.0, abs=1e-12)
        assert record["rank2_linear_span_reconstruction"][
            "explained_energy_fraction"
        ] == pytest.approx(1.0, abs=1e-12)
        assert record["heldout_source_intervention_with_four_ray_cone"][
            "pooled_auroc"
        ] == pytest.approx(1.0)


def _operator_record(auc: float, positive_sources: int) -> dict[str, object]:
    return {
        "pooled_auroc": auc,
        "positive_source_paired_median_count": positive_sources,
    }


def _loso_records(*aurocs: float) -> dict[str, object]:
    return {
        f"source_{index}": {
            "heldout_source_intervention_with_four_ray_cone": {
                "pooled_auroc": auc
            }
        }
        for index, auc in enumerate(aurocs)
    }


def test_confirmation_heuristic_is_fixed_and_boundary_exact() -> None:
    decision = pilot.confirmation_recommendation(
        envelope=_operator_record(0.65, 4),
        consensus=_operator_record(0.62, 0),
        loso=_loso_records(0.50, 0.55, 0.55, 0.60, 0.70),
    )
    assert decision["worth_240_forward_confirmation"] is True
    assert decision["decision"] == "GO_240_FORWARD_FRESH_INTERVENTION_CONFIRMATION"

    failed = pilot.confirmation_recommendation(
        envelope=_operator_record(0.649999, 5),
        consensus=_operator_record(0.60, 0),
        loso=_loso_records(0.60, 0.60, 0.60, 0.60, 0.60),
    )
    assert failed["worth_240_forward_confirmation"] is False
    assert failed["criterion_results"]["source_envelope_pooled_auroc"] is False


def test_run_pilot_uses_only_validated_manifest_and_strict_cache_rebuilder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps({"locked": True, "parents": {"predictor_sha256": "a" * 64}}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text("opaque\n", encoding="utf-8")
    opaque_manifest = pd.DataFrame(
        [
            {
                "path": r"Z:\must-not-open\real.png",
                "source": "opaque",
                "role": "opaque",
                "content_sha256": "b" * 64,
            }
        ]
    )
    forbidden = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("forbidden image, predictor, or forward surface reached")
    )
    for name in (
        "load_predictor",
        "decode_path",
        "decode_luma",
        "infer_raw_batch",
        "ensure_variant_artifacts",
        "sha256_file",
    ):
        monkeypatch.setattr(full, name, forbidden)
    monkeypatch.setattr(full, "validate_locked_protocol", lambda value: None)
    monkeypatch.setattr(full, "canonical_protocol_sha256", lambda value: "c" * 64)
    monkeypatch.setattr(pilot.pd, "read_csv", lambda path: opaque_manifest.copy())
    monkeypatch.setattr(
        pilot.cache_replay,
        "_validate_manifest_for_cache_replay",
        lambda frame: frame,
    )

    rebuilt = {}

    def cache_builder(manifest, **kwargs):
        rebuilt["stages"] = tuple(stage.key for stage in kwargs["stages"])
        return (
            {key: pd.DataFrame() for key in pilot.REQUIRED_STAGE_KEYS},
            {
                "cache_only": True,
                "strict_artifact_load_count": 0,
                "source_images_opened_or_hashed": 0,
                "predictor_loads": 0,
                "model_forward_passes": 0,
            },
        )

    monkeypatch.setattr(pilot.cache_replay, "rebuild_cache_indices", cache_builder)
    monkeypatch.setattr(
        pilot,
        "analyze_indices",
        lambda indices, protocol: {"status": "synthetic-cache-only"},
    )
    result = pilot.run_pilot(
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        cache_root=tmp_path / "cache",
    )
    assert rebuilt["stages"] == pilot.REQUIRED_STAGE_KEYS
    assert result["analysis"]["status"] == "synthetic-cache-only"
    assert result["safety_boundary"]["model_forward_passes"] == 0
    assert result["safety_boundary"]["fake_genimage_chameleon_accesses"] == 0
    assert result["protocol"]["modified_by_this_pilot"] is False


@pytest.mark.parametrize(
    "argument",
    ("--fake", "--genimage", "--chameleon", "--source-image", "--predictor"),
)
def test_cli_has_no_external_or_forward_surface(argument: str) -> None:
    with pytest.raises(SystemExit):
        pilot.parse_args([argument, r"Z:\tripwire"])
