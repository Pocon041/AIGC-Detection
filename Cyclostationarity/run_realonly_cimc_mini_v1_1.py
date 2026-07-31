"""Exploratory real-only mini preflight for CIMC-D0-v1.1.

This executable is intentionally *not* a shortened confirmatory D0 run.  It
uses frozen prefixes of the registered real-only roles to exercise the same
decoder, raw-cache format, feature extractor, operator fit, threshold rule and
LOSO wiring at roughly one eighth of the full image-variant inference cost.

The output can diagnose implementation failures and gross mechanism failures.
It can never emit, imply, or unlock a formal CIMC-D0 PASS.  In particular,
small-sample held-out FPR and LOSO FPR are descriptive diagnostics only.
There is no command-line or code path for fake, GenImage, or Chameleon data.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import run_realonly_cimc_d0_v1_1 as full


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_cimc_mini_v1_1"
# Keep exploratory writes separate from the formal cache.  The bytes and
# fingerprint contract still come directly from the formal runner, so a caller
# may explicitly point ``--cache`` at an existing compatible raw cache.
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"

MODE = "exploratory_real_only_mini_preflight"
MINI_ROLE_COUNTS = {
    "predictor_gate": 4,
    "scale_fit": 8,
    "direction_fit": 8,
    "intervention_gate": 4,
    "reference_fit": 8,
    "threshold_calibration": 8,
    "heldout_real_gate": 8,
}


@dataclass(frozen=True)
class ExtractionStage:
    key: str
    role: str
    variant: full.VariantSpec


EXTRACTION_PLAN = (
    ExtractionStage("scale_original", "scale_fit", full.ORIGINAL),
    ExtractionStage("predictor_original", "predictor_gate", full.ORIGINAL),
    ExtractionStage("reference_original", "reference_fit", full.ORIGINAL),
    ExtractionStage("reference_jpeg95", "reference_fit", full.JPEG95),
    ExtractionStage("reference_resize0875", "reference_fit", full.RESIZE0875),
    ExtractionStage("direction_original", "direction_fit", full.ORIGINAL),
    ExtractionStage("direction_fine_fit", "direction_fit", full.FINE_LOSS_FIT),
    ExtractionStage("direction_rotation_fit", "direction_fit", full.ROTATION_FIT),
    ExtractionStage("direction_excess_fit", "direction_fit", full.FINE_EXCESS_FIT),
    ExtractionStage("intervention_original", "intervention_gate", full.ORIGINAL),
    ExtractionStage("intervention_fine_gate", "intervention_gate", full.FINE_LOSS_GATE),
    ExtractionStage(
        "intervention_rotation_gate", "intervention_gate", full.ROTATION_GATE
    ),
    ExtractionStage("threshold_original", "threshold_calibration", full.ORIGINAL),
    ExtractionStage("heldout_original", "heldout_real_gate", full.ORIGINAL),
    ExtractionStage("heldout_jpeg95", "heldout_real_gate", full.JPEG95),
    ExtractionStage("heldout_resize0875", "heldout_real_gate", full.RESIZE0875),
    ExtractionStage("heldout_jpeg75", "heldout_real_gate", full.JPEG75),
)


def inference_budget(
    role_counts: Mapping[str, int],
    *,
    sources: Sequence[str] = full.SOURCES,
) -> dict[str, object]:
    """Return exact image and image-variant counts for the frozen stage plan."""

    normalized = {str(key): int(value) for key, value in role_counts.items()}
    if set(normalized) != set(full.ROLE_COUNTS):
        raise ValueError("Inference budget requires every registered real role exactly once")
    if any(value <= 0 for value in normalized.values()):
        raise ValueError("Every real-only role count must be positive")
    source_count = len(tuple(sources))
    stage_counts = {
        stage.key: source_count * normalized[stage.role] for stage in EXTRACTION_PLAN
    }
    return {
        "source_count": source_count,
        "unique_real_images": source_count * sum(normalized.values()),
        "maximum_image_variant_inferences": int(sum(stage_counts.values())),
        "stage_image_variant_inferences": stage_counts,
        "cache_note": (
            "actual model forwards equal cache misses and can be lower; every cache entry "
            f"uses the unchanged {full.CACHE_VERSION} format"
        ),
        "cache_safety_boundary": (
            "selected source bytes are SHA-verified before cache lookup; the independent "
            "default cache prevents concurrent formal/mini writes; variant_report is "
            "structurally validated by the formal loader but has no separate payload hash"
        ),
    }


def mini_inference_budget() -> dict[str, object]:
    mini = inference_budget(MINI_ROLE_COUNTS)
    formal = inference_budget(full.ROLE_COUNTS)
    mini_forwards = int(mini["maximum_image_variant_inferences"])
    formal_forwards = int(formal["maximum_image_variant_inferences"])
    mini_images = int(mini["unique_real_images"])
    formal_images = int(formal["unique_real_images"])
    return {
        "mini": mini,
        "formal_full_reference": formal,
        "maximum_forward_fraction_of_formal": mini_forwards / formal_forwards,
        "unique_image_fraction_of_formal": mini_images / formal_images,
    }


def validate_exploratory_protocol_snapshot(
    protocol: Mapping[str, Any],
) -> dict[str, object]:
    """Validate the scientific snapshot without fabricating a formal lock.

    The formal runner remains the only authority that may validate lock and
    registered implementation hashes.  This independent check covers the
    definitions consumed by the mini executor and deliberately ignores every
    formal-lock field.
    """

    def equal(actual: object, expected: object, name: str) -> None:
        if actual != expected:
            raise full.ProtocolViolation(f"Exploratory protocol drifted at {name}")

    def close(actual: object, expected: float, name: str) -> None:
        if not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12):
            raise full.ProtocolViolation(f"Exploratory protocol drifted at {name}")

    equal(protocol.get("short_name"), "CIMC-D0-v1.1", "short_name")
    claim = protocol.get("claim_boundary", {})
    equal(claim.get("fake_access_before_real_gate"), False, "fake access boundary")
    equal(claim.get("dda_coco"), "disabled", "DDA-COCO boundary")
    equal(
        {str(key): int(value) for key, value in protocol["data_roles_per_source"].items()},
        {str(key): int(value) for key, value in full.ROLE_COUNTS.items()},
        "formal role counts",
    )
    preprocessing = protocol["preprocessing"]
    equal(int(preprocessing["image_size"]), 256, "image size")
    swt = preprocessing["detector_swt"]
    equal(swt.get("family"), "sym4", "SWT family")
    equal(int(swt.get("levels", -1)), 3, "SWT levels")
    equal(swt.get("norm"), True, "SWT norm")
    equal(int(swt.get("boundary_exclusion", -1)), 32, "SWT boundary")
    equal(tuple(map(int, swt.get("map_shape", ()))), (9, 192, 192), "map shape")
    features = protocol["features"]
    equal(int(features["dimension"]), 19, "feature dimension")
    close(features["residual_square_clip"], 16.0, "residual clip")
    equal(int(features["local_window"]), 16, "local window")
    equal(int(features["local_window_stride"]), 1, "local stride")
    close(features["scale_tail_threshold"], 2.5, "tail threshold")
    equal(
        tuple(tuple(map(int, shift)) for shift in features["cross_scale_control_shifts_yx"]),
        (
            (-24, 0),
            (24, 0),
            (0, -24),
            (0, 24),
            (-24, -24),
            (-24, 24),
            (24, -24),
            (24, 24),
        ),
        "cross-scale shifts",
    )
    interventions = protocol["input_domain_interventions"]
    equal(interventions.get("detector_independent"), True, "intervention independence")
    equal(interventions.get("perfect_reconstruction"), True, "perfect reconstruction")
    equal(interventions.get("boundary"), "reflect", "intervention boundary")
    equal(interventions.get("critical_sampling"), False, "critical sampling")
    if "undecimated Gaussian-Laplacian" not in str(interventions.get("basis", "")):
        raise full.ProtocolViolation("Exploratory intervention basis drifted")
    gamut = interventions["gamut_composition"]
    equal(gamut.get("mode"), "smooth bounded residual composition", "gamut mode")
    equal(gamut.get("hard_clipping_for_mechanism_rays"), False, "mechanism clipping")
    close(gamut["epsilon"], 1.0 / 255.0, "gamut epsilon")
    close(interventions["fine_detail_loss"]["fit_strength"], 0.35, "fine fit")
    close(interventions["fine_detail_loss"]["gate_strength"], 0.20, "fine gate")
    close(
        interventions["cross_scale_rotation"]["fit_rotation_sine_squared"],
        0.25,
        "rotation fit",
    )
    close(
        interventions["cross_scale_rotation"]["gate_rotation_sine_squared"],
        0.125,
        "rotation gate",
    )
    equal(
        tuple(protocol["reference_geometry"]["candidate_rays"]),
        ("fine_detail_loss", "cross_scale_rotation"),
        "candidate rays",
    )
    gates = protocol["real_only_gates"]
    frozen_gates = {
        ("numerics", "identity_reconstruction_max_error"): 1e-10,
        ("numerics", "invalid_feature_rate"): 0.0,
        ("numerics", "maximum_hard_clipping_fraction"): 0.0,
        ("numerics", "maximum_synthetic_period2_phase_peak"): 0.03,
        ("numerics", "maximum_translation_phase_relative_l2"): 2e-12,
        ("numerics", "minimum_source_balanced_median_response_norm_retention"): 0.85,
        ("numerics", "maximum_source_balanced_q95_relative_response_distortion"): 0.40,
        ("numerics", "minimum_valid_crop_score_spearman"): 0.90,
        ("ray", "minimum_retained_norm"): 0.25,
        ("ray", "minimum_cross_source_cosine"): 0.50,
        ("ray", "maximum_squared_benign_nuisance_projection"): 0.90,
        ("ray", "two_ray_maximum_gram_condition"): 100.0,
        ("ray", "two_ray_minimum_effective_rank"): 1.25,
        ("intervention", "minimum_auroc_each_admitted_ray"): 0.80,
        ("threshold", "source_quantile"): 0.95,
        ("heldout", "maximum_source_balanced_overall_fpr"): 0.05,
        ("heldout", "maximum_each_source_fpr"): 0.10,
        ("full_refit_post_predictor_calibration_loso", "maximum_each_heldout_source_fpr"): 0.10,
        ("benign_stress", "maximum_jpeg95_fpr"): 0.15,
        ("benign_stress", "maximum_resize0875_fpr"): 0.15,
    }
    for (section, key), expected in frozen_gates.items():
        close(gates[section][key], expected, f"gate {section}.{key}")
    equal(gates["numerics"].get("real_image_period2_phase_peak"), "report only", "period2 role")
    equal(gates["threshold"].get("quantile_method"), "higher", "quantile method")
    equal(gates["threshold"].get("decision_operator"), ">", "decision operator")
    equal(gates["threshold"].get("tie_role"), "normal", "threshold tie role")
    equal(int(gates["intervention"].get("minimum_admitted_rays", -1)), 1, "ray count")
    return {
        "scientific_semantics_match_exploratory_contract": True,
        "source_protocol_locked": protocol.get("locked") is True,
        "lock_fields_ignored_not_fabricated": True,
        "formal_lock_or_provenance_claimed": False,
        "formal_pass_eligible": False,
    }


def build_mini_manifest(
    revised: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Take each registered role's exact ``role_rank`` prefix per source."""

    required = {
        "path",
        "source",
        "role",
        "role_rank",
        "content_sha256",
        "phash64",
    }
    missing = required - set(revised)
    if missing:
        raise full.ProtocolViolation(f"Revised real manifest lacks columns: {sorted(missing)}")
    frame = revised.copy()
    if set(frame["source"].astype(str)) != set(full.SOURCES):
        raise full.ProtocolViolation("Mini manifest source set differs from formal real registry")
    if set(frame["role"].astype(str)) != set(full.REVISED_ROLES):
        raise full.ProtocolViolation("Mini manifest role set differs from formal real registry")
    blocks: list[pd.DataFrame] = []
    prefix_audit: dict[str, object] = {}
    for source in full.SOURCES:
        for role in full.REVISED_ROLES:
            group = frame.loc[
                frame["source"].astype(str).eq(source)
                & frame["role"].astype(str).eq(role)
            ].copy()
            formal_count = int(full.ROLE_COUNTS[role])
            if len(group) != formal_count:
                raise full.ProtocolViolation(
                    f"Formal role metadata changed for {source}/{role}: "
                    f"{len(group)} != {formal_count}"
                )
            group["role_rank"] = pd.to_numeric(group["role_rank"], errors="raise").astype(int)
            group = group.sort_values("role_rank", kind="mergesort")
            if group["role_rank"].tolist() != list(range(formal_count)):
                raise full.ProtocolViolation(
                    f"Formal role_rank is not the frozen contiguous prefix for {source}/{role}"
                )
            mini_count = int(MINI_ROLE_COUNTS[role])
            selected = group.iloc[:mini_count].copy()
            if selected["role_rank"].tolist() != list(range(mini_count)):
                raise full.ProtocolViolation(f"Mini selection is not a frozen prefix: {source}/{role}")
            blocks.append(selected)
            prefix_audit[f"{source}|{role}"] = {
                "formal_count": formal_count,
                "mini_count": mini_count,
                "selected_role_ranks": list(range(mini_count)),
            }
    mini = pd.concat(blocks, ignore_index=True)
    normalized_paths = mini["path"].astype(str).map(full.canonical_path)
    if normalized_paths.duplicated().any():
        raise full.ProtocolViolation("Mini roles repeat a normalized real path")
    hashes = mini["content_sha256"].astype(str).str.strip().str.casefold()
    if hashes.duplicated().any() or (~hashes.str.fullmatch(r"[0-9a-f]{64}")).any():
        raise full.ProtocolViolation("Mini roles are not content-hash isolated")
    phashes = mini["phash64"].astype(str).str.strip().str.casefold()
    if (~phashes.str.fullmatch(r"[0-9a-f]{16}")).any():
        raise full.ProtocolViolation("Mini role pHash64 is malformed")
    mini["content_sha256"] = hashes
    mini["phash64"] = phashes
    near = full._cross_role_near_duplicate_count(mini, maximum_distance=2)
    if near:
        raise full.ProtocolViolation(
            f"Mini role prefixes contain {near} cross-role pHash pairs at distance <=2"
        )
    mini = mini.reset_index(drop=True)
    expected_rows = len(full.SOURCES) * sum(MINI_ROLE_COUNTS.values())
    if len(mini) != expected_rows:
        raise AssertionError(f"Internal mini row-count error: {len(mini)} != {expected_rows}")
    audit = {
        "selection_rule": (
            "for every formal source and revised role, select frozen role_rank prefix "
            "[0, mini_count); no replacement and no cross-role reuse"
        ),
        "sources": list(full.SOURCES),
        "roles": list(full.REVISED_ROLES),
        "role_counts_per_source": dict(MINI_ROLE_COUNTS),
        "selected_unique_real_images": int(len(mini)),
        "path_duplicates": 0,
        "content_sha256_duplicates": 0,
        "cross_role_phash_distance_at_most_2_overlap": 0,
        "prefixes": prefix_audit,
    }
    return mini, audit


def load_and_verify_mini_manifest(
    parent_path: str | Path,
    ledger: full.AccessLedger,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Read the registered real manifest and hash only selected mini images."""

    parent = full.ledger_read_csv(
        parent_path, ledger, kind="real", purpose="real manifest rows for mini prefixes"
    )
    revised, formal_metadata_audit = full.build_revised_real_manifest(parent)
    mini, mini_audit = build_mini_manifest(revised)
    mismatches: list[str] = []
    for row in mini.to_dict("records"):
        literal = str(row["path"])
        observed = full.ledger_sha256_file(
            literal,
            ledger,
            kind="real",
            purpose=f"verify mini prefix {row['source']}/{row['role']}",
        )
        if observed.casefold() != str(row["content_sha256"]).casefold():
            mismatches.append(full.sha256_text(literal))
            if len(mismatches) >= 5:
                break
    if mismatches:
        raise full.ProtocolViolation(
            f"Stale selected mini real content hashes (path digests only): {mismatches}"
        )
    mini_audit["verified_selected_file_count"] = int(len(mini))
    mini_audit["formal_manifest_metadata_audit"] = formal_metadata_audit
    return mini, mini_audit


def exploratory_implementation_snapshot(
    protocol: Mapping[str, Any], ledger: full.AccessLedger
) -> dict[str, object]:
    """Hash current real-only code for reproducibility, not formal locking."""

    implementation = protocol["implementation"]
    relative_paths = {
        "formal_runner": str(implementation["runner"]),
        "feature_module": str(implementation["feature_module"]),
        "intervention_module": str(implementation["intervention_module"]),
        "mini_runner": Path(__file__).name,
        "mini_runner_test": "test_run_realonly_cimc_mini_v1_1.py",
    }
    relative_paths.update(
        {f"runtime::{relative}": relative for relative in full.EXPECTED_RUNTIME_DEPENDENCY_PATHS}
    )
    digests: dict[str, str] = {}
    for name, relative in relative_paths.items():
        path = PROJECT_ROOT / relative
        digests[name] = full.ledger_sha256_file(
            path,
            ledger,
            kind="implementation",
            purpose="exploratory mini reproducibility snapshot",
        )
    return {
        "registered_as_formal_protocol_implementation": False,
        "current_file_sha256": digests,
        "raw_cache_version_reused_verbatim": full.CACHE_VERSION,
    }


def load_formally_authorized_protocol(
    protocol_path: Path,
    ledger: full.AccessLedger,
) -> tuple[dict[str, Any], dict[str, object]]:
    """Finish protocol lock and implementation hashes before any real event."""

    protocol = full.read_locked_protocol(protocol_path, ledger)
    implementation = full.verify_implementation_parents(protocol, ledger, PROJECT_ROOT)
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise AssertionError("Formal authorization unexpectedly touched real data")
    return protocol, implementation


def _diagnostic_record(payload: Mapping[str, object]) -> dict[str, object]:
    """Rename a full-sample pass bit so mini output cannot look confirmatory."""

    result = dict(payload)
    criterion = result.pop("passed", None)
    result["full_criterion_met_on_mini_sample"] = (
        bool(criterion) if criterion is not None else None
    )
    result["formal_pass_eligible"] = False
    return result


def _not_computable(reason: str) -> dict[str, object]:
    return {
        "computed": False,
        "reason": str(reason),
        "full_criterion_met_on_mini_sample": None,
        "formal_pass_eligible": False,
    }


def _mechanism_numeric_diagnostic(
    *,
    indices: Mapping[str, pd.DataFrame],
    extraction_audits: Mapping[str, Mapping[str, object]],
    state: full.OperatorState,
    threshold_scores: pd.DataFrame,
    synthetic_audit: Mapping[str, object],
    protocol: Mapping[str, Any],
) -> dict[str, object]:
    crop_features = full.extract_feature_frame(
        indices["threshold_original"], state.calibrator, crop=8
    )
    crop_scores = full.score_feature_frame(
        crop_features, state.geometry, state.ray_matrix
    )
    crop_spearman = float(
        spearmanr(threshold_scores["score"], crop_scores["score"]).statistic
    )
    mechanism_keys = (
        "direction_fine_fit|fine_loss_fit035",
        "direction_rotation_fit|cross_scale_rotation_fit025",
        "direction_excess_fit|fine_excess_fit035",
        "intervention_fine_gate|fine_loss_gate020",
        "intervention_rotation_gate|cross_scale_rotation_gate0125",
    )
    mechanism_audits = [extraction_audits[key] for key in mechanism_keys]
    identity_max = max(
        float(item["identity_reconstruction_max_abs_error"])
        for item in mechanism_audits
    )
    hard_clip_max = max(
        float(item["maximum_hard_clipping_fraction"]) for item in mechanism_audits
    )
    real_period2_max = max(
        float(item["maximum_period2_phase_peak"]) for item in mechanism_audits
    )
    numeric = protocol["real_only_gates"]["numerics"]
    candidate_audits = {
        "fine_detail_loss": (
            extraction_audits["direction_fine_fit|fine_loss_fit035"],
            extraction_audits["intervention_fine_gate|fine_loss_gate020"],
        ),
        "cross_scale_rotation": (
            extraction_audits["direction_rotation_fit|cross_scale_rotation_fit025"],
            extraction_audits[
                "intervention_rotation_gate|cross_scale_rotation_gate0125"
            ],
        ),
    }
    response_pass = True
    response_records: dict[str, object] = {}
    for name, audits in candidate_audits.items():
        strengths: list[dict[str, object]] = []
        for audit in audits:
            retention = audit["source_balanced_median_response_norm_retention"]
            distortion = audit["source_balanced_q95_relative_response_distortion"]
            met = bool(
                audit["all_mechanism_ray_eligible"]
                and retention is not None
                and float(retention)
                >= float(
                    numeric[
                        "minimum_source_balanced_median_response_norm_retention"
                    ]
                )
                and distortion is not None
                and float(distortion)
                <= float(
                    numeric[
                        "maximum_source_balanced_q95_relative_response_distortion"
                    ]
                )
            )
            response_pass = response_pass and met
            strengths.append(
                {
                    "variant": audit["variant"],
                    "source_balanced_median_response_norm_retention": retention,
                    "source_balanced_q95_relative_response_distortion": distortion,
                    "range_by_source": audit["range_by_source"],
                    "full_criterion_met_on_mini_sample": met,
                }
            )
        response_records[name] = strengths
    synthetic_period2 = float(synthetic_audit["maximum_bounded_period2_phase_peak"])
    translation = float(synthetic_audit["maximum_translation_phase_relative_l2"])
    met = bool(
        identity_max <= float(numeric["identity_reconstruction_max_error"])
        and hard_clip_max <= float(numeric["maximum_hard_clipping_fraction"])
        and synthetic_period2 < float(numeric["maximum_synthetic_period2_phase_peak"])
        and translation < float(numeric["maximum_translation_phase_relative_l2"])
        and response_pass
        and np.isfinite(crop_spearman)
        and crop_spearman >= float(numeric["minimum_valid_crop_score_spearman"])
    )
    return {
        "computed": True,
        "identity_reconstruction_max_abs_error": identity_max,
        "identity_maximum": numeric["identity_reconstruction_max_error"],
        "invalid_feature_rate": 0.0,
        "maximum_hard_clipping_fraction": hard_clip_max,
        "hard_clipping_maximum": numeric["maximum_hard_clipping_fraction"],
        "synthetic_phase_audit": synthetic_audit,
        "maximum_real_image_period2_phase_peak_report_only": real_period2_max,
        "mechanism_response_audit": response_records,
        "valid_center_crop_pixels_each_side": 8,
        "original_vs_crop_score_spearman": crop_spearman,
        "minimum_crop_spearman": numeric["minimum_valid_crop_score_spearman"],
        "full_criterion_met_on_mini_sample": met,
        "formal_pass_eligible": False,
    }


def _run_mini_loso(
    indices: Mapping[str, pd.DataFrame],
    protocol: Mapping[str, Any],
) -> dict[str, object]:
    core = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    fold_diagnostics: dict[str, object] = {}

    def refit_fold(heldout_source: str, fit_sources: tuple[str, ...]) -> object:
        # Prefer the formal runner's controlled builder once available.  The
        # fallback is source-subset explicit and exists for import compatibility
        # with an immediately preceding runner revision.
        builder = getattr(full, "build_complete_refit_fold", None)
        if builder is not None:
            built = builder(
                indices,
                heldout_source=heldout_source,
                fit_sources=fit_sources,
                protocol=protocol,
            )
            fold_diagnostics[heldout_source] = built.diagnostics
            return built.fold
        fit_indices = {
            key: full._subset(frame, fit_sources) for key, frame in indices.items()
        }
        fold_state, fold_audit, _ = full.fit_operator_state(
            fit_indices, fit_sources=fit_sources, protocol=protocol
        )
        calibration_features = full.extract_feature_frame(
            fit_indices["threshold_original"], fold_state.calibrator
        )
        calibration_scores = full.score_feature_frame(
            calibration_features, fold_state.geometry, fold_state.ray_matrix
        )
        heldout_index = indices["heldout_original"].loc[
            indices["heldout_original"]["source"].astype(str).eq(heldout_source)
        ].reset_index(drop=True)
        held_features = full.extract_feature_frame(heldout_index, fold_state.calibrator)
        held_scores = full.score_feature_frame(
            held_features, fold_state.geometry, fold_state.ray_matrix
        )
        fold_diagnostics[heldout_source] = {
            "fit_sources": list(fit_sources),
            "operator": fold_audit,
            "controlled_builder_available": False,
        }
        return core.CompleteRefitFold(
            heldout_source=heldout_source,
            fit_sources=fit_sources,
            calibration_scores_by_source={
                source: calibration_scores.loc[
                    calibration_scores["source"].astype(str).eq(source), "score"
                ].to_numpy(np.float64)
                for source in fit_sources
            },
            heldout_scores=held_scores["score"].to_numpy(np.float64),
            refit_components=core.REQUIRED_LOSO_REFIT_COMPONENTS,
        )

    try:
        loso = core.complete_refit_loso(full.SOURCES, refit_fold, quantile=0.95)
        maximum = float(
            protocol["real_only_gates"]["full_refit_post_predictor_calibration_loso"]
            ["maximum_each_heldout_source_fpr"]
        )
        met = bool(
            len(loso) == len(full.SOURCES)
            and all(float(item["fpr"]) <= maximum for item in loso.values())
        )
        return {
            "computed": True,
            "folds": loso,
            "fold_diagnostics": fold_diagnostics,
            "maximum_each_heldout_source_fpr": maximum,
            "completed_fold_count": len(loso),
            "full_criterion_met_on_mini_sample": met,
            "formal_pass_eligible": False,
            "interpretation": (
                "diagnostic only: n=8 held-out images per source gives FPR resolution "
                "1/8 and cannot certify the formal source-level FPR requirement"
            ),
        }
    except Exception as error:
        return {
            "computed": False,
            "error": repr(error),
            "fold_diagnostics": fold_diagnostics,
            "completed_fold_count": len(fold_diagnostics),
            "full_criterion_met_on_mini_sample": None,
            "formal_pass_eligible": False,
        }


def _criterion_summary(diagnostics: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    values = [item.get("full_criterion_met_on_mini_sample") for item in diagnostics.values()]
    computed = [value for value in values if value is not None]
    return {
        "diagnostic_order": list(full.REAL_GATE_NAMES),
        "computed_count": len(computed),
        "criterion_met_count": int(sum(value is True for value in computed)),
        "required_diagnostic_count": len(full.REAL_GATE_NAMES),
        "formal_d0_pass": None,
        "formal_d0_pass_eligible": False,
        "status": "complete" if len(computed) == len(values) else "partial",
    }


def run_mini_preflight(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    output: Path,
    cache_root: Path,
    device: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: full.AccessLedger,
    formal_implementation_audit: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run all-real exploratory plumbing without any downstream data surface."""

    output.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    # Direct callers cannot bypass formal lock semantics.  Main normally passes
    # the already verified implementation audit produced by
    # load_formally_authorized_protocol; a direct call repeats verification.
    full.validate_locked_protocol(protocol)
    if formal_implementation_audit is None:
        formal_implementation_audit = full.verify_implementation_parents(
            protocol, ledger, PROJECT_ROOT
        )
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise full.ProtocolViolation(
            "Mini real I/O was attempted before formal implementation authorization"
        )
    semantics = validate_exploratory_protocol_snapshot(protocol)
    exploratory_implementation = exploratory_implementation_snapshot(protocol, ledger)
    synthetic = full.synthetic_numeric_audit(protocol)
    parents = full.verify_real_parents(protocol, ledger, PROJECT_ROOT)
    mini_manifest, manifest_audit = load_and_verify_mini_manifest(
        parents["real_manifest_path"], ledger
    )
    mini_manifest.to_csv(output / "mini_real_manifest.csv", index=False)
    manifest_audit["output_manifest_sha256"] = full.sha256_file(
        output / "mini_real_manifest.csv"
    )
    full.write_json(output / "mini_manifest_audit.json", manifest_audit)

    predictor = full.load_predictor(Path(parents["predictor_path"]), device)
    indices: dict[str, pd.DataFrame] = {}
    extraction_audits: dict[str, Mapping[str, object]] = {}
    def extract(stage: ExtractionStage) -> None:
        metadata = mini_manifest.loc[
            mini_manifest["role"].astype(str).eq(stage.role)
        ].reset_index(drop=True)
        index, audit = full.ensure_variant_artifacts(
            metadata,
            stage.variant,
            predictor=predictor,
            checkpoint_sha256=str(parents["predictor_sha256"]),
            cache_root=cache_root,
            output=output,
            stage=stage.key,
            image_chunk_size=image_chunk_size,
            inference_batch_size=inference_batch_size,
            ledger=ledger,
            access_kind="real",
        )
        indices[stage.key] = index
        extraction_audits[f"{stage.key}|{stage.variant.name}"] = audit

    # Predictor/affine diagnostics are the registered fail-fast prerequisite.
    # If they fail, no reference, direction, intervention, threshold or heldout
    # map is decoded or inferred.
    for stage in EXTRACTION_PLAN[:2]:
        extract(stage)

    diagnostics: dict[str, Mapping[str, object]] = {}
    scale_calibrator = full.fit_affine_calibrator(indices["scale_original"], full.SOURCES)
    predictor_gate, predictor_rows = full.predictor_affine_gate(
        indices["predictor_original"], scale_calibrator, protocol
    )
    predictor_rows.to_csv(output / "mini_predictor_affine_diagnostic.csv", index=False)
    predictor_diagnostic = _diagnostic_record(predictor_gate)
    predictor_diagnostic["sample_size_per_source"] = MINI_ROLE_COUNTS["predictor_gate"]
    predictor_diagnostic["bootstrap_precision_warning"] = (
        "2000 bootstrap resamples do not create information beyond four images per source"
    )
    diagnostics["predictor_affine_calibration"] = predictor_diagnostic

    if predictor_gate.get("passed") is not True:
        reason = (
            "mini predictor/affine full criterion was not met; all later real-map "
            "extraction stopped by fail-fast policy"
        )
        for name in full.REAL_GATE_NAMES[1:]:
            diagnostics[name] = _not_computable(reason)
        summary = _criterion_summary(diagnostics)
        return {
            "mode": MODE,
            "claim_boundary": {
                "real_only": True,
                "fake_genimage_chameleon_access": "not implemented and forbidden",
                "formal_d0_pass_eligible": False,
            },
            "protocol_path": str(protocol_path),
            "protocol_sha256": full.sha256_file(protocol_path),
            "protocol_semantics": semantics,
            "implementation": {
                "formal_lock_verification": dict(formal_implementation_audit),
                "exploratory_snapshot": exploratory_implementation,
            },
            "parents": parents,
            "manifest_audit": manifest_audit,
            "inference_budget": mini_inference_budget(),
            "environment": full.environment_audit(),
            "synthetic_numeric_audit": synthetic,
            "extraction": extraction_audits,
            "fail_fast": True,
            "diagnostics": diagnostics,
            "summary": summary,
        }

    for stage in EXTRACTION_PLAN[2:]:
        extract(stage)

    try:
        state, operator_audit, _ = full.fit_operator_state(
            indices, fit_sources=full.SOURCES, protocol=protocol
        )
    except Exception as error:
        reason = f"mini operator fit was not computable: {error!r}"
        for name in full.REAL_GATE_NAMES[1:]:
            diagnostics[name] = _not_computable(reason)
        summary = _criterion_summary(diagnostics)
        return {
            "mode": MODE,
            "claim_boundary": {
                "real_only": True,
                "fake_genimage_chameleon_access": "not implemented and forbidden",
                "formal_d0_pass_eligible": False,
            },
            "protocol_path": str(protocol_path),
            "protocol_sha256": full.sha256_file(protocol_path),
            "protocol_semantics": semantics,
            "implementation": {
                "formal_lock_verification": dict(formal_implementation_audit),
                "exploratory_snapshot": exploratory_implementation,
            },
            "parents": parents,
            "manifest_audit": manifest_audit,
            "inference_budget": mini_inference_budget(),
            "environment": full.environment_audit(),
            "synthetic_numeric_audit": synthetic,
            "extraction": extraction_audits,
            "operator_fit_error": repr(error),
            "diagnostics": diagnostics,
            "summary": summary,
        }

    ray_set_met = bool(operator_audit["ray_set"]["admitted"])
    stability_met = bool(
        any(operator_audit["stability_eligible"].values()) and ray_set_met
    )
    diagnostics["candidate_ray_stability"] = {
        "candidates": operator_audit["candidate_stability"],
        "at_least_one_stability_eligible": bool(
            any(operator_audit["stability_eligible"].values())
        ),
        "fine_loss_vs_excess_direction_report_only": operator_audit[
            "fine_loss_vs_excess_direction_report_only"
        ],
        "final_admitted_ray_names": list(state.ray_names),
        "ray_set": operator_audit["ray_set"],
        "full_criterion_met_on_mini_sample": stability_met,
        "formal_pass_eligible": False,
    }
    sensitivity_met = bool(len(state.ray_names) >= 1 and ray_set_met)
    diagnostics["held_apart_intervention_sensitivity"] = {
        "candidates": operator_audit["intervention_sensitivity"],
        "admitted_ray_names": list(state.ray_names),
        "full_criterion_met_on_mini_sample": sensitivity_met,
        "formal_pass_eligible": False,
    }

    threshold_features = full.extract_feature_frame(
        indices["threshold_original"], state.calibrator
    )
    threshold_scores = full.score_feature_frame(
        threshold_features, state.geometry, state.ray_matrix
    )
    threshold, source_thresholds = full.freeze_threshold(threshold_scores, full.SOURCES)
    state.threshold = threshold
    state.source_thresholds = source_thresholds
    state.registered_real_hashes = frozenset(
        mini_manifest["content_sha256"].astype(str).str.casefold().tolist()
    )
    threshold_scores.to_csv(output / "mini_threshold_scores.csv", index=False)
    diagnostics["fixed_threshold"] = {
        "source_quantile": 0.95,
        "quantile_method": "higher",
        "source_thresholds": source_thresholds,
        "fixed_threshold": threshold,
        "sample_size_per_source": MINI_ROLE_COUNTS["threshold_calibration"],
        "finite_sample_note": (
            "with n=8, numpy higher q95 is the per-source sample maximum; this is a "
            "plumbing diagnostic, not a stable formal threshold"
        ),
        "full_criterion_met_on_mini_sample": bool(
            set(source_thresholds) == set(full.SOURCES) and np.isfinite(threshold)
        ),
        "formal_pass_eligible": False,
    }

    heldout_features = full.extract_feature_frame(
        indices["heldout_original"], state.calibrator
    )
    heldout_scores = full.score_feature_frame(
        heldout_features, state.geometry, state.ray_matrix
    )
    heldout_scores.to_csv(output / "mini_heldout_real_scores.csv", index=False)
    heldout_fpr = full.fpr_summary(heldout_scores, threshold)
    heldout_config = protocol["real_only_gates"]["heldout"]
    heldout_met = bool(
        heldout_fpr["source_balanced_fpr"]
        <= float(heldout_config["maximum_source_balanced_overall_fpr"])
        and all(
            float(item["fpr"]) <= float(heldout_config["maximum_each_source_fpr"])
            for item in heldout_fpr["by_source"].values()
        )
    )
    diagnostics["untouched_real"] = {
        "fpr": heldout_fpr,
        "sample_size_per_source": MINI_ROLE_COUNTS["heldout_real_gate"],
        "fpr_resolution_per_source": 1.0 / MINI_ROLE_COUNTS["heldout_real_gate"],
        "zero_false_positive_wilson_upper95_per_source": full.wilson_interval(
            0, MINI_ROLE_COUNTS["heldout_real_gate"]
        )[1],
        "interpretation": (
            "descriptive diagnostic only; even zero false positives has a wide source-level "
            "Wilson interval and cannot establish formal D0 FPR control"
        ),
        "full_criterion_met_on_mini_sample": heldout_met,
        "formal_pass_eligible": False,
    }

    diagnostics["numerics_locality"] = _mechanism_numeric_diagnostic(
        indices=indices,
        extraction_audits=extraction_audits,
        state=state,
        threshold_scores=threshold_scores,
        synthetic_audit=synthetic,
        protocol=protocol,
    )
    diagnostics["complete_post_predictor_calibration_loso"] = _run_mini_loso(
        indices, protocol
    )

    stress_records: dict[str, object] = {}
    for name, index in (
        ("jpeg95", indices["heldout_jpeg95"]),
        ("resize0875", indices["heldout_resize0875"]),
        ("jpeg75_report_only", indices["heldout_jpeg75"]),
    ):
        features = full.extract_feature_frame(index, state.calibrator)
        scores = full.score_feature_frame(features, state.geometry, state.ray_matrix)
        scores.to_csv(output / f"mini_heldout_{name}_scores.csv", index=False)
        stress_records[name] = full.fpr_summary(scores, threshold)
    stress_gate = protocol["real_only_gates"]["benign_stress"]
    stress_met = bool(
        stress_records["jpeg95"]["source_balanced_fpr"]
        <= float(stress_gate["maximum_jpeg95_fpr"])
        and stress_records["resize0875"]["source_balanced_fpr"]
        <= float(stress_gate["maximum_resize0875_fpr"])
    )
    diagnostics["benign_stress"] = {
        **stress_records,
        "sample_size_per_source": MINI_ROLE_COUNTS["heldout_real_gate"],
        "full_criterion_met_on_mini_sample": stress_met,
        "formal_pass_eligible": False,
    }

    # Preserve the formal order in every public summary.
    diagnostics = {name: diagnostics[name] for name in full.REAL_GATE_NAMES}
    summary = _criterion_summary(diagnostics)
    full.save_operator_state(output / "exploratory_mini_operator_state.npz", state)
    full.write_json(
        output / "exploratory_mini_operator_state.metadata.json",
        {
            "mode": MODE,
            "deployment_eligible": False,
            "formal_d0_operator": False,
            "warning": (
                "NON_DEPLOYABLE_EXPLORATORY_MINI; refit with all formal role counts"
            ),
        },
    )
    return {
        "mode": MODE,
        "claim_boundary": {
            "real_only": True,
            "fake_genimage_chameleon_access": "not implemented and forbidden",
            "formal_d0_pass_eligible": False,
            "small_sample_fpr_and_loso": "diagnostic only",
        },
        "protocol_path": str(protocol_path),
        "protocol_sha256": full.sha256_file(protocol_path),
        "protocol_semantics": semantics,
        "implementation": {
            "formal_lock_verification": dict(formal_implementation_audit),
            "exploratory_snapshot": exploratory_implementation,
        },
        "parents": parents,
        "manifest_audit": manifest_audit,
        "inference_budget": mini_inference_budget(),
        "environment": full.environment_audit(),
        "synthetic_numeric_audit": synthetic,
        "extraction": extraction_audits,
        "operator_audit": operator_audit,
        "exploratory_operator_state_sha256": full.sha256_file(
            output / "exploratory_mini_operator_state.npz"
        ),
        "diagnostics": diagnostics,
        "summary": summary,
    }


def write_report(path: Path, metrics: Mapping[str, object]) -> None:
    summary = metrics.get("summary", {})
    budget = metrics.get("inference_budget", {})
    mini = budget.get("mini", {}) if isinstance(budget, Mapping) else {}
    diagnostics = metrics.get("diagnostics", {})
    lines = [
        "# CIMC-D0-v1.1 exploratory mini preflight",
        "",
        "**This is not a formal D0 PASS/FAIL and cannot unlock downstream evaluation.**",
        "",
        "Only frozen-prefix real images are in scope. Fake, GenImage, and Chameleon data "
        "have no argument or access path in this executable.",
        "",
        "## Work budget",
        "",
        f"- Unique real images: `{mini.get('unique_real_images')}`.",
        f"- Maximum image-variant forwards: `{mini.get('maximum_image_variant_inferences')}`.",
        f"- Fraction of formal full forwards: "
        f"`{float(budget.get('maximum_forward_fraction_of_formal', math.nan)):.4%}`.",
        "- Actual forwards may be lower when registered raw-cache entries are reused.",
        "",
        "## Diagnostic completion",
        "",
        f"Computed `{summary.get('computed_count', 0)}` of "
        f"`{summary.get('required_diagnostic_count', 8)}` diagnostic blocks; "
        f"formal D0 pass remains `{summary.get('formal_d0_pass')}`.",
        "",
    ]
    if isinstance(diagnostics, Mapping):
        heldout = diagnostics.get("untouched_real", {})
        lines.extend(["## Small-sample held-out FPR", ""])
        if isinstance(heldout, Mapping) and "fpr" in heldout:
            fpr = heldout["fpr"]
            lines.append(
                f"Source-balanced point estimate: `{float(fpr['source_balanced_fpr']):.6f}`. "
                f"With n=8 per source, FPR resolution is `0.125`, and even zero errors has "
                f"Wilson upper 95% `{float(heldout['zero_false_positive_wilson_upper95_per_source']):.6f}`."
            )
        else:
            lines.append("Not computable in this preflight run.")
        lines.extend(
            [
                "",
                "This FPR is descriptive only; it cannot establish formal source-level FPR control.",
                "",
                "## LOSO",
                "",
            ]
        )
        loso = diagnostics.get("complete_post_predictor_calibration_loso", {})
        if isinstance(loso, Mapping) and loso.get("computed") is True:
            lines.append(
                "Five 4-source refits were exercised, but each held-out source has only eight "
                "images. LOSO FPR is therefore a wiring/stability diagnostic, not formal evidence."
            )
        else:
            lines.append("LOSO was not fully computable; inspect the structured diagnostic error.")
    lines.extend(
        [
            "",
            "## Required next step",
            "",
            "Only the unchanged, locked full D0 runner with formal role counts may issue a D0 result.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clear_stale_results(output: Path) -> None:
    for name in (
        "mini_preflight_metrics.json",
        "mini_preflight_failure.json",
        "mini_report.md",
        "mini_access_ledger.json",
        "exploratory_mini_operator_state.npz",
        "exploratory_mini_operator_state.metadata.json",
    ):
        (output / name).unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exploratory real-only frozen-prefix CIMC mini preflight"
    )
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-chunk-size", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=18)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    clear_stale_results(output)
    ledger = full.AccessLedger()
    try:
        protocol_path = Path(args.protocol)
        protocol, formal_implementation_audit = load_formally_authorized_protocol(
            protocol_path, ledger
        )
        result = run_mini_preflight(
            protocol,
            protocol_path=protocol_path,
            output=output,
            cache_root=Path(args.cache),
            device=str(args.device),
            image_chunk_size=int(args.image_chunk_size),
            inference_batch_size=int(args.inference_batch_size),
            ledger=ledger,
            formal_implementation_audit=formal_implementation_audit,
        )
        full.write_json(output / "mini_preflight_metrics.json", result)
        write_report(output / "mini_report.md", result)
    except Exception as error:
        failure = {
            "mode": MODE,
            "formal_d0_pass": None,
            "formal_d0_pass_eligible": False,
            "fake_genimage_chameleon_access": "not implemented and forbidden",
            "error": repr(error),
        }
        full.write_json(output / "mini_preflight_failure.json", failure)
        raise
    finally:
        full.write_json(output / "mini_access_ledger.json", ledger.to_dict())


if __name__ == "__main__":
    main()
