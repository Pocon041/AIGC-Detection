"""Minimal image-free tests for the cache-only CIMC screen post-mortem."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import analyze_cimc_mechanism_screen_failure_v1_1 as diagnostic
import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mechanism_screen_v1_1 as screen
from cyclo_pilot import conditional_innovation_cone as cone


def test_stage_mapping_rebuilds_indices_by_strict_cache_load_only(
    monkeypatch, tmp_path: Path
) -> None:
    stages = (
        screen.ExtractionStage("scale_original", "scale_fit", full.ORIGINAL),
        screen.ExtractionStage(
            "direction_fine_fit", "direction_fit", full.FINE_LOSS_FIT
        ),
    )
    manifest = pd.DataFrame(
        [
            {
                "path": r"Z:\must-not-open\scale.png",
                "source": "imagenet",
                "role": "scale_fit",
                "content_sha256": "a" * 64,
            },
            {
                "path": r"Z:\must-not-open\direction.png",
                "source": "imagenet",
                "role": "direction_fit",
                "content_sha256": "b" * 64,
            },
        ]
    )
    forbidden = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("forbidden non-cache surface reached")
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

    loaded: list[tuple[str, str]] = []

    def fingerprint(row, identity, checkpoint):
        return (str(row["content_sha256"])[0] + identity["name"][0]) * 32

    def cache_path(root, value):
        return root / f"{value}.npz"

    for stage, first in zip(stages, ("a", "b"), strict=True):
        value = (first + stage.variant.name[0]) * 32
        cache_path(tmp_path, value).write_bytes(b"strict-loader-tripwire")

    def strict_loader(path, value):
        loaded.append((path.name, value))
        return {"variant_report": {"validated": True}}

    indices, audit = diagnostic.rebuild_cache_indices(
        manifest,
        cache_root=tmp_path,
        checkpoint_sha256="c" * 64,
        stages=stages,
        runtime_identity_fn=lambda variant: {"name": variant.name},
        fingerprint_fn=fingerprint,
        artifact_path_fn=cache_path,
        artifact_loader=strict_loader,
    )
    assert list(indices) == ["scale_original", "direction_fine_fit"]
    assert indices["scale_original"].iloc[0]["variant"] == "original"
    assert (
        indices["direction_fine_fit"].iloc[0]["variant"]
        == "fine_loss_fit035"
    )
    assert len(loaded) == 2
    assert audit["strict_artifact_load_count"] == 2
    assert audit["source_images_opened_or_hashed"] == 0
    assert audit["predictor_loads"] == 0
    assert audit["model_forward_passes"] == 0


def test_zero_admission_still_serializes_all_candidate_evidence(monkeypatch) -> None:
    first = np.zeros(19, dtype=np.float64)
    second = np.zeros(19, dtype=np.float64)
    first[0] = 1.0
    second[0] = 0.1
    second[1] = np.sqrt(0.99)
    rays = {
        "fine_detail_loss": SimpleNamespace(direction=first),
        "cross_scale_rotation": SimpleNamespace(direction=second),
    }
    records = {
        "fine_detail_loss": {
            "weaker_intervention_pooled_auroc": 0.56,
            "per_source_paired_median_score_change": {"lsun": 0.0},
            "admission": {
                "admitted": False,
                "reasons": [
                    "cross_source_cosine_below_minimum",
                    "intervention_auroc_below_minimum",
                    "nonpositive_source_paired_median",
                ],
            },
        },
        "cross_scale_rotation": {
            "weaker_intervention_pooled_auroc": 0.68,
            "per_source_paired_median_score_change": {"lsun": 0.01},
            "admission": {
                "admitted": False,
                "reasons": [
                    "cross_source_cosine_below_minimum",
                    "intervention_auroc_below_minimum",
                ],
            },
        },
    }
    monkeypatch.setattr(
        cone,
        "admitted_ray_matrix",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("zero-unsafe helper must not be called")
        ),
    )
    summary = diagnostic.finalize_zero_safe_summary(
        rays=rays,
        candidate_records=records,
        fine_excess={"defined": True, "direction_cosine": -0.8},
        module=cone,
        ray_gates={
            "two_ray_maximum_gram_condition": 100.0,
            "two_ray_minimum_effective_rank": 1.25,
        },
    )
    assert summary["admitted_ray_count"] == 0
    assert summary["zero_admission_preserved_as_diagnostic"] is True
    assert summary["formal_admitted_ray_matrix_called"] is False
    assert set(summary["candidates"]) == set(rays)
    assert (
        summary["candidates"]["fine_detail_loss"]
        ["weaker_intervention_pooled_auroc"]
        == 0.56
    )
    assert summary["forced_all_fitted_ray_geometry"]["effective_rank"] > 1.0
    assert summary["candidate_direction_cosines"]

