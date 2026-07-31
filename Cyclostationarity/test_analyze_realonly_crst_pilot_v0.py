"""Image-free tests for the cache-only CRST exploratory pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyze_realonly_crst_pilot_v0 as crst
import run_realonly_cimc_d0_v1_1 as full


def test_frozen_feature_schema_has_exact_28_coordinates() -> None:
    assert len(crst.FEATURE_NAMES) == 28
    assert len(set(crst.FEATURE_NAMES)) == 28
    assert sum(name.startswith("acf_") for name in crst.FEATURE_NAMES) == 12
    assert sum(name.startswith("align_") for name in crst.FEATURE_NAMES) == 4
    assert sum(name.startswith("crossdir_") for name in crst.FEATURE_NAMES) == 3
    assert sum(name.startswith("polyphase_") for name in crst.FEATURE_NAMES) == 9


@pytest.mark.parametrize("shift", ((1, 0), (0, 1), (7, -11), (191, 193)))
def test_structured_features_are_strictly_circular_shift_invariant(
    shift: tuple[int, int],
) -> None:
    rng = np.random.default_rng(20260731)
    q = rng.normal(size=(9, 192, 192))
    baseline = crst.extract_structured_features(q)
    shifted = crst.extract_structured_features(
        np.roll(q, shift=shift, axis=(-2, -1))
    )
    np.testing.assert_allclose(shifted, baseline, rtol=0.0, atol=1e-12)


def test_constant_maps_remain_finite_and_have_no_spurious_structure() -> None:
    features = crst.extract_structured_features(np.ones((9, 32, 32)))
    assert features.shape == (28,)
    assert np.all(np.isfinite(features))
    np.testing.assert_allclose(features, 0.0, atol=0.0)


def test_geometry_projects_source_center_span_without_dropping_coordinates() -> None:
    rng = np.random.default_rng(17)
    sources = np.repeat(np.asarray(["a", "b", "c", "d", "e"]), 24)
    offsets = {
        "a": np.asarray([4.0, 0.0] + [0.0] * 26),
        "b": np.asarray([-4.0, 0.0] + [0.0] * 26),
        "c": np.asarray([0.0, 3.0] + [0.0] * 26),
        "d": np.asarray([0.0, -3.0] + [0.0] * 26),
        "e": np.zeros(28),
    }
    values = np.stack(
        [offsets[str(source)] + rng.normal(scale=0.2, size=28) for source in sources]
    )
    geometry = crst.CRSTGeometry.fit(values, sources)
    assert geometry.coordinate_center.shape == (28,)
    assert geometry.coordinate_scale.shape == (28,)
    assert geometry.source_nuisance_rank <= 4
    assert geometry.effective_dimension == 28 - geometry.source_nuisance_rank
    assert geometry.effective_dimension >= 24
    scores = geometry.score(values)
    assert scores.shape == (120,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


def test_threshold_is_maximum_per_source_higher_quantile_and_strict() -> None:
    scores = np.concatenate((np.arange(20.0), np.arange(20.0) + 100.0))
    sources = np.asarray(["a"] * 20 + ["b"] * 20)
    result = crst.fit_real_threshold(scores, sources, ("a", "b"), probability=0.95)
    assert result["per_source_higher_quantile"] == {"a": 19.0, "b": 119.0}
    assert result["threshold"] == 119.0
    np.testing.assert_array_equal(
        crst.strict_exceedance(np.asarray([119.0, 119.0001]), 119.0),
        [False, True],
    )


def test_no_go_requires_every_frozen_criterion() -> None:
    passing = crst.evaluate_no_go(
        shift_max_error=1e-12,
        effective_dimension=24,
        heldout_overall_fpr=0.05,
        heldout_source_fpr={source: 0.10 for source in full.SOURCES},
        loso_fpr={source: 0.10 for source in full.SOURCES},
        rotation_auc=0.80,
        rotation_paired_medians={source: 1e-12 for source in full.SOURCES},
        jpeg95_fpr=0.15,
        resize0875_fpr=0.15,
    )
    assert passing["decision"] == "GO"
    failing = crst.evaluate_no_go(
        shift_max_error=1e-12,
        effective_dimension=24,
        heldout_overall_fpr=0.05,
        heldout_source_fpr={source: 0.10 for source in full.SOURCES},
        loso_fpr={source: 0.10 for source in full.SOURCES},
        rotation_auc=0.799999,
        rotation_paired_medians={source: 1e-12 for source in full.SOURCES},
        jpeg95_fpr=0.15,
        resize0875_fpr=0.15,
    )
    assert failing["decision"] == "NO_GO"
    assert failing["criteria"]["rotation_pooled_auc_at_least_0_80"] is False


def test_reproducibility_snapshot_is_three_file_nonformal_record() -> None:
    snapshot = crst.reproducibility_snapshot()
    assert set(snapshot["files_sha256"]) == set(crst.REPRODUCIBILITY_FILES)
    assert all(
        len(value) == 64 and set(value) <= set("0123456789abcdef")
        for value in snapshot["files_sha256"].values()
    )
    assert snapshot["registered_in_or_added_to_formal_CIMC_lock"] is False


def test_run_pilot_has_only_manifest_and_strict_cache_surface(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps({"locked": True, "parents": {"predictor_sha256": "a" * 64}}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text("opaque\n", encoding="utf-8")
    opaque = pd.DataFrame(
        [{"path": r"Z:\must-not-open.png", "source": "x", "role": "x", "content_sha256": "b" * 64}]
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
    monkeypatch.setattr(crst.pd, "read_csv", lambda path: opaque.copy())
    monkeypatch.setattr(crst, "validate_screen_manifest", lambda frame: frame)
    monkeypatch.setattr(
        crst,
        "build_cache_indices",
        lambda *args, **kwargs: (
            {key: pd.DataFrame() for key in crst.REQUIRED_STAGE_KEYS},
            {"strict_artifact_load_count": 0, "cache_artifact_count": 0},
        ),
    )
    monkeypatch.setattr(crst, "analyze_indices", lambda *args, **kwargs: {"decision": "synthetic"})
    result = crst.run_pilot(
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        cache_root=tmp_path / "cache",
    )
    assert result["analysis"]["decision"] == "synthetic"
    assert result["safety_boundary"]["source_images_opened_or_hashed"] == 0
    assert result["safety_boundary"]["predictor_loads"] == 0
    assert result["safety_boundary"]["model_forward_passes"] == 0
    assert result["safety_boundary"]["fake_genimage_chameleon_accesses"] == 0


@pytest.mark.parametrize(
    "argument", ("--fake", "--genimage", "--chameleon", "--source-image", "--predictor")
)
def test_cli_exposes_no_external_or_forward_surface(argument: str) -> None:
    with pytest.raises(SystemExit):
        crst.parse_args([argument, r"Z:\tripwire"])
