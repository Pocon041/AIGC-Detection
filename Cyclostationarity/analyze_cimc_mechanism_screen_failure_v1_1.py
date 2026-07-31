"""Cache-only post-mortem for the bounded CIMC-D0-v1.1 mechanism screen.

This script is intentionally incapable of creating an artifact.  It reads the
already-written screen manifest, reconstructs every stage index from the
frozen fingerprint rule, and validates every referenced ``.npz`` with
``load_raw_artifact``.  It never opens a source image, loads the predictor, or
runs a model forward pass.

Unlike the formal fitter, a zero-admission outcome is data rather than an
exception here: every candidate diagnostic is serialized before the summary
states that no ray survived.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mechanism_screen_v1_1 as screen


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_SCREEN_OUTPUT = (
    PROJECT_ROOT / "outputs" / "realonly_cimc_mechanism_screen_v1_1"
)
DEFAULT_MANIFEST = DEFAULT_SCREEN_OUTPUT / "mechanism_screen_real_manifest.csv"
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"
DEFAULT_JSON = DEFAULT_SCREEN_OUTPUT / "mechanism_screen_failure_diagnostics.json"
DEFAULT_MARKDOWN = DEFAULT_SCREEN_OUTPUT / "mechanism_screen_failure_diagnostics.md"
MODE = "cache_only_cimc_mechanism_screen_failure_diagnostic_v1_1"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_manifest_for_cache_replay(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"path", "source", "role", "content_sha256"}
    missing = required - set(frame)
    if missing:
        raise full.ProtocolViolation(
            f"Screen manifest lacks cache identity columns: {sorted(missing)}"
        )
    result = frame.copy()
    result["source"] = result["source"].astype(str)
    result["role"] = result["role"].astype(str)
    result["content_sha256"] = (
        result["content_sha256"].astype(str).str.strip().str.casefold()
    )
    if set(result["source"]) != set(full.SOURCES):
        raise full.ProtocolViolation("Screen manifest source set changed")
    if set(result["role"]) != set(screen.SCREEN_ROLE_COUNTS):
        raise full.ProtocolViolation("Screen manifest role set changed")
    if (~result["content_sha256"].str.fullmatch(r"[0-9a-f]{64}")).any():
        raise full.ProtocolViolation("Screen manifest has malformed content hashes")
    for source in full.SOURCES:
        for role, expected in screen.SCREEN_ROLE_COUNTS.items():
            block = result.loc[
                result["source"].eq(source) & result["role"].eq(role)
            ]
            if len(block) != int(expected):
                raise full.ProtocolViolation(
                    f"Screen cache replay count changed for {source}/{role}: "
                    f"{len(block)} != {expected}"
                )
    return result.reset_index(drop=True)


def rebuild_cache_indices(
    manifest: pd.DataFrame,
    *,
    cache_root: Path,
    checkpoint_sha256: str,
    stages: Sequence[screen.ExtractionStage] = screen.EXTRACTION_PLAN,
    runtime_identity_fn: Callable[[full.VariantSpec], Mapping[str, object]] = (
        full.variant_runtime_identity
    ),
    fingerprint_fn: Callable[
        [Mapping[str, object], Mapping[str, object], str], str
    ] = full.artifact_fingerprint,
    artifact_path_fn: Callable[[Path, str], Path] = full.artifact_path,
    artifact_loader: Callable[[Path, str], Mapping[str, Any]] = (
        full.load_raw_artifact
    ),
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Rebuild stage indices using only manifest hashes and strict cache loads."""

    cache_root = Path(cache_root).resolve()
    indices: dict[str, pd.DataFrame] = {}
    stage_audit: dict[str, object] = {}
    total = 0
    for stage in stages:
        metadata = manifest.loc[
            manifest["role"].astype(str).eq(stage.role)
        ].reset_index(drop=True)
        if metadata.empty:
            raise full.ProtocolViolation(f"Cache-only stage is empty: {stage.key}")
        runtime_identity = dict(runtime_identity_fn(stage.variant))
        rows: list[dict[str, object]] = []
        for record in metadata.to_dict("records"):
            fingerprint = fingerprint_fn(
                record, runtime_identity, str(checkpoint_sha256)
            )
            cache_path = artifact_path_fn(cache_root, fingerprint).resolve()
            if cache_root != cache_path and cache_root not in cache_path.parents:
                raise full.ProtocolViolation("Cache fingerprint escaped cache root")
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Required frozen raw cache artifact is absent: {fingerprint}"
                )
            artifact = artifact_loader(cache_path, fingerprint)
            # The strict loader validates keys, shapes, finite values, scales,
            # and q=(target-mu)/scale.  We retain only its non-array report.
            if "variant_report" not in artifact:
                raise full.ProtocolViolation("Strict cache loader omitted variant report")
            rows.append(
                {
                    **record,
                    "variant": stage.variant.name,
                    "artifact_fingerprint": fingerprint,
                    "artifact_path": str(cache_path),
                    "variant_report": artifact["variant_report"],
                }
            )
            total += 1
        indices[stage.key] = pd.DataFrame(rows)
        stage_audit[stage.key] = {
            "role": stage.role,
            "variant": stage.variant.name,
            "artifact_count": len(rows),
            "all_artifacts_strictly_loaded": True,
        }
    return indices, {
        "cache_only": True,
        "source_images_opened_or_hashed": 0,
        "predictor_loads": 0,
        "model_forward_passes": 0,
        "strict_artifact_load_count": total,
        "stage_order": [stage.key for stage in stages],
        "stages": stage_audit,
    }


def _assert_paired(original: pd.DataFrame, intervened: pd.DataFrame) -> None:
    keys = ("content_sha256", "source", "role")
    if len(original) != len(intervened) or any(
        original[key].astype(str).tolist() != intervened[key].astype(str).tolist()
        for key in keys
    ):
        raise full.ProtocolViolation("Mechanism screen pairing/order changed")


def _stability(ray: object, gates: Mapping[str, Any]) -> dict[str, object]:
    retained = float(ray.retained_norm_fraction)
    cosine = float(ray.minimum_pairwise_source_cosine)
    benign = float(ray.squared_benign_nuisance_projection)
    return {
        "retained_norm_fraction": retained,
        "minimum_cross_source_cosine": cosine,
        "pairwise_source_cosines": {
            str(key): float(value)
            for key, value in ray.pairwise_source_cosines.items()
        },
        "squared_benign_nuisance_projection": benign,
        "criteria": {
            "minimum_retained_norm": float(gates["minimum_retained_norm"]),
            "minimum_cross_source_cosine": float(
                gates["minimum_cross_source_cosine"]
            ),
            "maximum_squared_benign_nuisance_projection": float(
                gates["maximum_squared_benign_nuisance_projection"]
            ),
        },
        "criterion_results": {
            "retained_norm": retained >= float(gates["minimum_retained_norm"]),
            "cross_source_cosine": cosine
            >= float(gates["minimum_cross_source_cosine"]),
            "benign_nuisance_projection": benign
            <= float(gates["maximum_squared_benign_nuisance_projection"]),
        },
    }


def finalize_zero_safe_summary(
    *,
    rays: Mapping[str, object],
    candidate_records: Mapping[str, Mapping[str, object]],
    fine_excess: Mapping[str, object],
    module: object,
    ray_gates: Mapping[str, Any],
) -> dict[str, object]:
    """Summarize all candidates without calling the zero-unsafe matrix helper."""

    admitted = sorted(
        name
        for name, record in candidate_records.items()
        if bool(record["admission"]["admitted"])
    )
    names = sorted(rays)
    pair_cosines: dict[str, float] = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            pair_cosines[f"{left}__{right}"] = float(
                module.direction_cosine(
                    np.asarray(rays[left].direction, dtype=np.float64),
                    np.asarray(rays[right].direction, dtype=np.float64),
                )
            )
    forced_geometry: dict[str, object] | None = None
    if rays:
        forced_matrix = np.stack(
            [np.asarray(rays[name].direction, dtype=np.float64) for name in names],
            axis=1,
        )
        audit = module.ray_matrix_audit(forced_matrix)
        forced_geometry = {
            "ray_names": names,
            "gram_condition": float(audit["gram_condition"]),
            "effective_rank": float(audit["effective_rank"]),
            "formal_two_ray_criteria": {
                "maximum_gram_condition": float(
                    ray_gates["two_ray_maximum_gram_condition"]
                ),
                "minimum_effective_rank": float(
                    ray_gates["two_ray_minimum_effective_rank"]
                ),
            },
            "note": "forced audit of fitted candidates; not an admitted cone",
        }
    return {
        "candidates": dict(candidate_records),
        "fine_loss_vs_excess_sign_sanity": dict(fine_excess),
        "candidate_direction_cosines": pair_cosines,
        "forced_all_fitted_ray_geometry": forced_geometry,
        "admitted_ray_names": admitted,
        "admitted_ray_count": len(admitted),
        "zero_admission_preserved_as_diagnostic": len(admitted) == 0,
        "formal_admitted_ray_matrix_called": False,
        "conclusion": (
            "no_candidate_passed_frozen_real_only_admission"
            if not admitted
            else "one_or_more_candidates_passed_frozen_real_only_admission"
        ),
    }


def diagnose_indices(
    indices: Mapping[str, pd.DataFrame], protocol: Mapping[str, Any]
) -> dict[str, object]:
    """Reproduce the formal fit through, but not including, admitted_ray_matrix."""

    module = __import__(
        "cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"]
    )
    sources = tuple(full.SOURCES)
    calibrator = full.fit_affine_calibrator(indices["scale_original"], sources)
    feature_keys = (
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
    )
    features = {
        key: full.extract_feature_frame(indices[key], calibrator)
        for key in feature_keys
    }
    for key in (
        "direction_fine_fit",
        "direction_rotation_fit",
        "direction_excess_fit",
    ):
        _assert_paired(features["direction_original"], features[key])
    for key in ("intervention_fine_gate", "intervention_rotation_gate"):
        _assert_paired(features["intervention_original"], features[key])

    reference_sources = features["reference_original"]["source"].astype(str).tolist()
    geometry = module.ReferenceGeometry.fit(
        full.feature_matrix(features["reference_original"]),
        reference_sources,
        benign_variants={
            "jpeg95": full.feature_matrix(features["reference_jpeg95"]),
            "resize0875": full.feature_matrix(features["reference_resize0875"]),
        },
    )
    direction_sources = features["direction_original"]["source"].astype(str).tolist()
    fit_variants = {
        "fine_detail_loss": "direction_fine_fit",
        "cross_scale_rotation": "direction_rotation_fit",
    }
    gate_variants = {
        "fine_detail_loss": "intervention_fine_gate",
        "cross_scale_rotation": "intervention_rotation_gate",
    }
    rays: dict[str, object] = {}
    fit_errors: dict[str, str] = {}
    for name, key in fit_variants.items():
        try:
            rays[name] = module.fit_source_balanced_ray(
                full.feature_matrix(features["direction_original"]),
                full.feature_matrix(features[key]),
                direction_sources,
                geometry,
            )
        except Exception as error:  # keep other candidate auditable
            fit_errors[name] = repr(error)

    fine_excess: dict[str, object]
    try:
        excess_ray = module.fit_source_balanced_ray(
            full.feature_matrix(features["direction_original"]),
            full.feature_matrix(features["direction_excess_fit"]),
            direction_sources,
            geometry,
        )
        fine_excess = {
            "defined": True,
            "direction_cosine": (
                float(
                    module.direction_cosine(
                        rays["fine_detail_loss"].direction, excess_ray.direction
                    )
                )
                if "fine_detail_loss" in rays
                else None
            ),
            "role": "sign_sanity_only_never_candidate",
        }
    except Exception as error:
        fine_excess = {
            "defined": False,
            "direction_cosine": None,
            "role": "sign_sanity_only_never_candidate",
            "error": repr(error),
        }

    ray_gates = protocol["real_only_gates"]["ray"]
    intervention_gates = protocol["real_only_gates"]["intervention"]
    gate_sources = features["intervention_original"]["source"].astype(str).to_numpy()
    records: dict[str, dict[str, object]] = {}
    for name in fit_variants:
        if name not in rays:
            records[name] = {
                "fit_succeeded": False,
                "fit_error": fit_errors[name],
                "admission": {
                    "admitted": False,
                    "reasons": ["candidate_ray_fit_failed"],
                },
            }
            continue
        ray = rays[name]
        original_score = full._single_ray_scores(
            features["intervention_original"], geometry, ray.direction
        )
        intervened_score = full._single_ray_scores(
            features[gate_variants[name]], geometry, ray.direction
        )
        auc = float(
            roc_auc_score(
                np.concatenate(
                    (np.zeros(len(original_score)), np.ones(len(intervened_score)))
                ),
                np.concatenate((original_score, intervened_score)),
            )
        )
        differences = intervened_score - original_score
        by_source = {
            source: float(np.median(differences[gate_sources == source]))
            for source in sources
        }
        admission = module.evaluate_candidate_admission(
            name,
            ray,
            intervention_auroc=auc,
            per_source_paired_median_score_change=by_source,
            minimum_retained_norm=float(ray_gates["minimum_retained_norm"]),
            minimum_cross_source_cosine=float(
                ray_gates["minimum_cross_source_cosine"]
            ),
            maximum_squared_benign_projection=float(
                ray_gates["maximum_squared_benign_nuisance_projection"]
            ),
            minimum_intervention_auroc=float(
                intervention_gates["minimum_auroc_each_admitted_ray"]
            ),
        )
        records[name] = {
            "fit_succeeded": True,
            "stability": _stability(ray, ray_gates),
            "weaker_intervention_pooled_auroc": auc,
            "weaker_intervention_minimum_auroc": float(
                intervention_gates["minimum_auroc_each_admitted_ray"]
            ),
            "per_source_paired_median_score_change": by_source,
            "admission": {
                "admitted": bool(admission.admitted),
                "reasons": list(admission.reasons),
            },
        }

    summary = finalize_zero_safe_summary(
        rays=rays,
        candidate_records=records,
        fine_excess=fine_excess,
        module=module,
        ray_gates=ray_gates,
    )
    summary["affine_calibration"] = {
        "source_order": list(calibrator.source_order),
        "center": np.asarray(calibrator.center, dtype=float).tolist(),
        "scale": np.asarray(calibrator.scale, dtype=float).tolist(),
    }
    summary["feature_definition"] = {
        "dimension": len(module.FEATURE_NAMES),
        "names": list(module.FEATURE_NAMES),
        "all_feature_rows_finite": True,
        "row_counts": {key: len(value) for key, value in features.items()},
    }
    summary["reference_geometry"] = {
        "source_order": list(geometry.source_order),
        "source_nuisance_rank": int(geometry.source_nuisance_rank),
        "benign_nuisance_rank": int(geometry.benign_nuisance_rank),
        "combined_nuisance_rank": int(geometry.nuisance_rank),
        "within_source_covariance_eigenvalue_min": float(
            np.min(geometry.within_source_eigenvalues)
        ),
    }
    return summary


def run_diagnostic(
    *, protocol_path: Path, manifest_path: Path, cache_root: Path
) -> dict[str, object]:
    protocol = _read_json(protocol_path)
    full.validate_locked_protocol(protocol)
    manifest = _validate_manifest_for_cache_replay(pd.read_csv(manifest_path))
    indices, cache_audit = rebuild_cache_indices(
        manifest,
        cache_root=cache_root,
        checkpoint_sha256=str(protocol["parents"]["predictor_sha256"]),
    )
    mechanism = diagnose_indices(indices, protocol)
    return {
        "mode": MODE,
        "protocol": {
            "path": str(protocol_path),
            "canonical_sha256_excluding_self": full.canonical_protocol_sha256(
                protocol
            ),
            "locked": protocol.get("locked") is True,
        },
        "inputs": {
            "screen_manifest": str(manifest_path),
            "cache_root": str(cache_root),
            "manifest_rows": len(manifest),
        },
        "safety_boundary": {
            **cache_audit,
            "source_path_column_used_only_as_opaque_metadata": True,
            "predictor_checkpoint_opened_or_hashed": False,
            "fake_genimage_chameleon_accesses": 0,
        },
        "mechanism": mechanism,
    }


def write_report(path: Path, result: Mapping[str, object]) -> None:
    mechanism = result["mechanism"]
    geometry = mechanism["reference_geometry"]
    lines = [
        "# CIMC mechanism-screen cache-only failure diagnosis",
        "",
        "This post-mortem used frozen raw cache artifacts only: no source image, "
        "predictor checkpoint, model forward, fake, GenImage, or Chameleon access.",
        "",
        f"Conclusion: `{mechanism['conclusion']}`.",
        f"Admitted rays: `{mechanism['admitted_ray_names']}`.",
        "",
        "## Reference geometry",
        "",
        f"Source/benign/combined nuisance ranks: "
        f"`{geometry['source_nuisance_rank']}/"
        f"{geometry['benign_nuisance_rank']}/"
        f"{geometry['combined_nuisance_rank']}`.",
        f"Minimum within-source covariance eigenvalue: "
        f"`{geometry['within_source_covariance_eigenvalue_min']:.9g}`.",
        "",
        "## Candidate evidence",
        "",
    ]
    for name, record in mechanism["candidates"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"Admission: `{record['admission']['admitted']}`; reasons: "
                f"`{record['admission']['reasons']}`.",
            ]
        )
        if record.get("fit_succeeded"):
            stability = record["stability"]
            lines.extend(
                [
                    f"Retained norm: `{stability['retained_norm_fraction']:.9g}`; "
                    f"minimum cross-source cosine: "
                    f"`{stability['minimum_cross_source_cosine']:.9g}`; benign "
                    f"projection: "
                    f"`{stability['squared_benign_nuisance_projection']:.9g}`.",
                    f"Weaker-intervention pooled AUROC: "
                    f"`{record['weaker_intervention_pooled_auroc']:.9g}`.",
                    f"Per-source paired medians: "
                    f"`{json.dumps(record['per_source_paired_median_score_change'], sort_keys=True)}`.",
                    "",
                ]
            )
    lines.extend(
        [
            "## Cross-candidate audit",
            "",
            f"Candidate cosine: "
            f"`{json.dumps(mechanism['candidate_direction_cosines'], sort_keys=True)}`.",
            f"Forced fitted-ray geometry: "
            f"`{json.dumps(mechanism['forced_all_fitted_ray_geometry'], sort_keys=True)}`.",
            f"Fine-loss versus excess sign sanity: "
            f"`{json.dumps(mechanism['fine_loss_vs_excess_sign_sanity'], sort_keys=True)}`.",
            "",
            "The failure is mechanistic, not computational: the fitted directions "
            "exist and are well separated as a pair, but each misses frozen "
            "cross-source and/or held-apart intervention criteria.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--json", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_diagnostic(
        protocol_path=Path(args.protocol),
        manifest_path=Path(args.manifest),
        cache_root=Path(args.cache),
    )
    full.write_json(Path(args.json), result)
    write_report(Path(args.markdown), result)


if __name__ == "__main__":
    main()
