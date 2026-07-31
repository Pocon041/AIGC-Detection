"""Bounded real-only mechanism-ray screen for locked CIMC-D0-v1.1.

This executable is deliberately narrower than the formal D0 runner.  It
recomputes the *formal* predictor/affine gate on its full registered sample,
then (and only then) fits the two frozen mechanism-ray candidates on fixed
real-image prefixes.  It has no threshold, held-out, LOSO, fake, GenImage, or
Chameleon surface and can never emit or unlock a formal D0 result.

The post-predictor sample is exploratory.  Candidate cutoffs are reported as
screen-sample diagnostics; satisfying them is not a formal gate PASS.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

import run_realonly_cimc_d0_v1_1 as full


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_cimc_mechanism_screen_v1_1"
# Deliberately reuse the compatible exploratory raw cache.  Cache fingerprints
# still bind image content, variant parameters, checkpoint, and cache version.
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"

MODE = "bounded_real_only_cimc_mechanism_ray_screen_v1_1"
SCREEN_ROLE_COUNTS = {
    "scale_fit": 64,
    "predictor_gate": 32,
    "reference_fit": 16,
    "direction_fit": 16,
    "intervention_gate": 16,
}


@dataclass(frozen=True)
class ExtractionStage:
    key: str
    role: str
    variant: full.VariantSpec


PRE_GATE_PLAN = (
    ExtractionStage("scale_original", "scale_fit", full.ORIGINAL),
    ExtractionStage("predictor_original", "predictor_gate", full.ORIGINAL),
)
POST_GATE_PLAN = (
    ExtractionStage("reference_original", "reference_fit", full.ORIGINAL),
    ExtractionStage("reference_jpeg95", "reference_fit", full.JPEG95),
    ExtractionStage("reference_resize0875", "reference_fit", full.RESIZE0875),
    ExtractionStage("direction_original", "direction_fit", full.ORIGINAL),
    ExtractionStage("direction_fine_fit", "direction_fit", full.FINE_LOSS_FIT),
    ExtractionStage(
        "direction_rotation_fit", "direction_fit", full.ROTATION_FIT
    ),
    ExtractionStage(
        "direction_excess_fit", "direction_fit", full.FINE_EXCESS_FIT
    ),
    ExtractionStage(
        "intervention_original", "intervention_gate", full.ORIGINAL
    ),
    ExtractionStage(
        "intervention_fine_gate", "intervention_gate", full.FINE_LOSS_GATE
    ),
    ExtractionStage(
        "intervention_rotation_gate", "intervention_gate", full.ROTATION_GATE
    ),
)
EXTRACTION_PLAN = PRE_GATE_PLAN + POST_GATE_PLAN


def mechanism_screen_budget(
    *, sources: Sequence[str] = full.SOURCES
) -> dict[str, object]:
    """Return exact fixed-prefix and artifact-access bounds."""

    source_count = len(tuple(sources))
    if source_count <= 0:
        raise ValueError("Mechanism screen requires at least one source")
    stage_counts = {
        stage.key: source_count * int(SCREEN_ROLE_COUNTS[stage.role])
        for stage in EXTRACTION_PLAN
    }
    pre_gate = sum(stage_counts[stage.key] for stage in PRE_GATE_PLAN)
    post_gate = sum(stage_counts[stage.key] for stage in POST_GATE_PLAN)
    unique = source_count * sum(SCREEN_ROLE_COUNTS.values())
    return {
        "source_count": source_count,
        "selected_unique_real_images": int(unique),
        "maximum_artifact_accesses": int(pre_gate + post_gate),
        "formal_predictor_stage_artifact_accesses": int(pre_gate),
        "post_predictor_incremental_maximum_artifact_accesses": int(post_gate),
        "stage_artifact_accesses": stage_counts,
        "cache_reuse_note": (
            "if the first 480 original artifacts already exist in the compatible "
            "cache, they are validated and reused; the predictor gate is still "
            "recomputed from frozen raw artifacts"
        ),
    }


def _validate_complete_formal_revised_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "path",
        "source",
        "role",
        "role_rank",
        "content_sha256",
        "phash64",
    }
    missing = required - set(frame)
    if missing:
        raise full.ProtocolViolation(
            f"Revised real manifest lacks columns: {sorted(missing)}"
        )
    normalized = frame.copy()
    if set(normalized["source"].astype(str)) != set(full.SOURCES):
        raise full.ProtocolViolation("Formal revised manifest source set drifted")
    if set(normalized["role"].astype(str)) != set(full.REVISED_ROLES):
        raise full.ProtocolViolation("Formal revised manifest role set drifted")
    normalized["role_rank"] = pd.to_numeric(
        normalized["role_rank"], errors="raise"
    ).astype(int)
    for source in full.SOURCES:
        for role in full.REVISED_ROLES:
            group = normalized.loc[
                normalized["source"].astype(str).eq(source)
                & normalized["role"].astype(str).eq(role)
            ].sort_values("role_rank", kind="mergesort")
            expected = int(full.ROLE_COUNTS[role])
            if len(group) != expected:
                raise full.ProtocolViolation(
                    f"Formal role metadata changed for {source}/{role}: "
                    f"{len(group)} != {expected}"
                )
            if group["role_rank"].tolist() != list(range(expected)):
                raise full.ProtocolViolation(
                    f"Formal role_rank is not contiguous for {source}/{role}"
                )
    return normalized


def build_screen_manifest(
    revised: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select registered role-rank prefixes after validating the full registry."""

    frame = _validate_complete_formal_revised_manifest(revised)
    blocks: list[pd.DataFrame] = []
    prefixes: dict[str, object] = {}
    for source in full.SOURCES:
        for role, count in SCREEN_ROLE_COUNTS.items():
            group = frame.loc[
                frame["source"].astype(str).eq(source)
                & frame["role"].astype(str).eq(role)
            ].sort_values("role_rank", kind="mergesort")
            selected = group.iloc[: int(count)].copy()
            if selected["role_rank"].tolist() != list(range(int(count))):
                raise full.ProtocolViolation(
                    f"Mechanism screen is not a frozen prefix: {source}/{role}"
                )
            blocks.append(selected)
            prefixes[f"{source}|{role}"] = {
                "formal_count": int(full.ROLE_COUNTS[role]),
                "screen_count": int(count),
                "selected_role_ranks": list(range(int(count))),
            }
    selected = pd.concat(blocks, ignore_index=True)
    selected["content_sha256"] = (
        selected["content_sha256"].astype(str).str.strip().str.casefold()
    )
    selected["phash64"] = selected["phash64"].astype(str).str.strip().str.casefold()
    normalized_paths = selected["path"].astype(str).map(full.canonical_path)
    if normalized_paths.duplicated().any():
        raise full.ProtocolViolation("Mechanism screen repeats a normalized path")
    if selected["content_sha256"].duplicated().any() or (
        ~selected["content_sha256"].str.fullmatch(r"[0-9a-f]{64}")
    ).any():
        raise full.ProtocolViolation(
            "Mechanism screen is not exact-content isolated"
        )
    if (~selected["phash64"].str.fullmatch(r"[0-9a-f]{16}")).any():
        raise full.ProtocolViolation("Mechanism screen pHash64 is malformed")
    near = full._cross_role_near_duplicate_count(selected, maximum_distance=2)
    if near:
        raise full.ProtocolViolation(
            f"Mechanism prefixes contain {near} cross-role pHash pairs at distance <=2"
        )
    expected_rows = len(full.SOURCES) * sum(SCREEN_ROLE_COUNTS.values())
    if len(selected) != expected_rows:
        raise AssertionError(
            f"Internal screen row-count error: {len(selected)} != {expected_rows}"
        )
    return selected.reset_index(drop=True), {
        "selection_rule": (
            "validate the complete formal revised manifest, then take role_rank "
            "prefix [0, screen_count) for each registered source and screen role"
        ),
        "sources": list(full.SOURCES),
        "role_counts_per_source": dict(SCREEN_ROLE_COUNTS),
        "selected_unique_real_images": int(len(selected)),
        "path_duplicates": 0,
        "content_sha256_duplicates": 0,
        "cross_role_phash_distance_at_most_2_overlap": 0,
        "prefixes": prefixes,
    }


def load_and_verify_screen_manifest(
    parent_path: str | Path, ledger: full.AccessLedger
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Hash every selected image byte before any cache lookup or model load."""

    parent = full.ledger_read_csv(
        parent_path,
        ledger,
        kind="real",
        purpose="formal real manifest rows for bounded mechanism screen",
    )
    revised, formal_audit = full.build_revised_real_manifest(parent)
    selected, audit = build_screen_manifest(revised)
    mismatches: list[str] = []
    for row in selected.to_dict("records"):
        literal = str(row["path"])
        observed = full.ledger_sha256_file(
            literal,
            ledger,
            kind="real",
            purpose=f"verify mechanism prefix {row['source']}/{row['role']}",
        )
        if observed.casefold() != str(row["content_sha256"]).casefold():
            mismatches.append(full.sha256_text(literal))
            if len(mismatches) >= 5:
                break
    if mismatches:
        raise full.ProtocolViolation(
            "Stale selected mechanism-screen content hashes "
            f"(path digests only): {mismatches}"
        )
    audit["verified_selected_file_count"] = int(len(selected))
    audit["formal_manifest_metadata_audit"] = formal_audit
    return selected, audit


def load_formally_authorized_protocol(
    path: Path, ledger: full.AccessLedger
) -> tuple[dict[str, Any], dict[str, object]]:
    """Verify lock and every registered implementation hash before real I/O."""

    protocol = full.read_locked_protocol(path, ledger)
    implementation = full.verify_implementation_parents(
        protocol, ledger, PROJECT_ROOT
    )
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise AssertionError("Formal implementation authorization touched real data")
    return protocol, implementation


def exploratory_implementation_snapshot(
    ledger: full.AccessLedger,
) -> dict[str, object]:
    """Bind this unregistered screen for reproducibility without changing D0."""

    files = (
        Path(__file__).name,
        "test_run_realonly_cimc_mechanism_screen_v1_1.py",
    )
    observed: dict[str, str] = {}
    for relative in files:
        observed[relative] = full.ledger_sha256_file(
            PROJECT_ROOT / relative,
            ledger,
            kind="implementation",
            purpose="unregistered mechanism-screen reproducibility snapshot",
        )
    return {
        "registered_in_formal_protocol": False,
        "files_sha256": observed,
        "formal_protocol_was_not_modified": True,
    }


def _claims(status: str) -> dict[str, object]:
    return {
        "status": str(status),
        "real_only": True,
        "formal_predictor_gate_uses_registered_full_sample": True,
        "post_predictor_mechanism_sample": "bounded exploratory prefixes",
        "formal_d0_pass": None,
        "formal_d0_pass_eligible": False,
        "deployment_eligible": False,
        "downstream_unlock_available": False,
        "fake_genimage_chameleon_api": "absent",
        "threshold_heldout_loso": "not run and not implemented",
    }


def _screen_operator_diagnostics(
    state: object, audit: Mapping[str, object]
) -> dict[str, object]:
    stability: dict[str, object] = {}
    for name, raw_value in audit["candidate_stability"].items():
        value = dict(raw_value)
        stability[str(name)] = {
            "retained_norm_fraction": value.get("retained_norm_fraction"),
            "minimum_cross_source_direction_cosine": value.get(
                "minimum_cross_source_cosine"
            ),
            "pairwise_source_direction_cosines": value.get(
                "pairwise_source_cosines", {}
            ),
            "squared_benign_nuisance_projection": value.get(
                "squared_benign_nuisance_projection"
            ),
            "retained_norm_criterion_met_on_screen": value.get(
                "retained_norm_passed", False
            ),
            "cross_source_cosine_criterion_met_on_screen": value.get(
                "cross_source_cosine_passed", False
            ),
            "benign_projection_criterion_met_on_screen": value.get(
                "benign_projection_passed", False
            ),
            **(
                {"fit_error": value["fit_error"]}
                if "fit_error" in value
                else {}
            ),
        }
    sensitivity: dict[str, object] = {}
    for name, raw_value in audit["intervention_sensitivity"].items():
        value = dict(raw_value)
        sensitivity[str(name)] = {
            "pooled_original_vs_intervened_auroc_reused_for_selection": value.get(
                "intervention_auroc"
            ),
            "per_source_paired_median_score_change": value.get(
                "per_source_paired_median_score_change", {}
            ),
            "selection_criterion_met_on_screen": value.get("admitted", False),
            "selection_reasons": value.get("exclusion_reasons", []),
            "unbiased_performance_estimate": False,
            **(
                {"fit_error": value["fit_error"]}
                if "fit_error" in value
                else {}
            ),
        }
    ray_set = dict(audit["ray_set"])
    provisional_ray_set = {
        "criterion_met_on_screen": ray_set.get("admitted", False),
        "criterion_reasons": ray_set.get("reasons", []),
        "gram_condition": ray_set.get("gram_condition"),
        "effective_rank": ray_set.get("effective_rank"),
    }
    ray_names = sorted(str(name) for name in state.rays)
    between_candidate_cosines: dict[str, float] = {}
    for index, left in enumerate(ray_names):
        for right in ray_names[index + 1 :]:
            first = np.asarray(state.rays[left].direction, dtype=np.float64)
            second = np.asarray(state.rays[right].direction, dtype=np.float64)
            between_candidate_cosines[f"{left}__{right}"] = float(
                np.dot(first, second)
                / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-15)
            )
    return {
        "geometry": audit["geometry"],
        "candidate_direction_stability": stability,
        "stability_criteria_met_on_screen": audit["stability_eligible"],
        "between_candidate_consensus_direction_cosines": between_candidate_cosines,
        "fine_loss_vs_excess_direction_report_only": audit[
            "fine_loss_vs_excess_direction_report_only"
        ],
        "intervention_sensitivity_selection_reuse_audit": sensitivity,
        "provisionally_retained_ray_names_on_screen_sample": list(state.ray_names),
        "provisional_ray_set": provisional_ray_set,
        "interpretation": (
            "frozen cutoff values were evaluated on reduced mechanism samples; "
            "intervention AUROC is reused for candidate selection and is not an "
            "unbiased performance estimate; no result is a formal D0 gate conclusion"
        ),
    }


def run_mechanism_screen(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    output: Path,
    cache_root: Path,
    device: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: full.AccessLedger,
    fit_operator_fn: Callable[..., tuple[object, Mapping[str, object], object]] | None = None,
) -> dict[str, object]:
    """Run the registered predictor gate, then the bounded ray screen."""

    output.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    full.validate_locked_protocol(protocol)
    # Always repeat the registered hash verification here.  This makes direct
    # Python callers as fail-closed as the CLI instead of trusting a caller-
    # supplied audit mapping.
    formal_implementation_audit = full.verify_implementation_parents(
        protocol, ledger, PROJECT_ROOT
    )
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise full.ProtocolViolation(
            "Real I/O was attempted before formal implementation authorization"
        )
    screen_implementation = exploratory_implementation_snapshot(ledger)
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise AssertionError("Screen implementation snapshot touched real data")

    parents = full.verify_real_parents(protocol, ledger, PROJECT_ROOT)
    selected, manifest_audit = load_and_verify_screen_manifest(
        parents["real_manifest_path"], ledger
    )
    # The 720 byte hashes above are complete before any cache path is examined.
    selected.to_csv(output / "mechanism_screen_real_manifest.csv", index=False)
    full.write_json(output / "mechanism_screen_manifest_audit.json", manifest_audit)
    predictor = full.load_predictor(Path(parents["predictor_path"]), device)

    indices: dict[str, pd.DataFrame] = {}
    extraction_audits: dict[str, Mapping[str, object]] = {}

    def extract(stage: ExtractionStage) -> None:
        metadata = selected.loc[
            selected["role"].astype(str).eq(stage.role)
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

    for stage in PRE_GATE_PLAN:
        extract(stage)
    calibrator = full.fit_affine_calibrator(indices["scale_original"], full.SOURCES)
    predictor_gate, predictor_rows = full.predictor_affine_gate(
        indices["predictor_original"], calibrator, protocol
    )
    predictor_rows.to_csv(
        output / "formal_predictor_affine_gate_rows.csv", index=False
    )
    predictor_result = dict(predictor_gate)
    predictor_result["registered_images_per_source"] = {
        "scale_fit": SCREEN_ROLE_COUNTS["scale_fit"],
        "predictor_gate": SCREEN_ROLE_COUNTS["predictor_gate"],
    }
    predictor_result["formal_registered_gate"] = True

    common = {
        "mode": MODE,
        "protocol_path": str(protocol_path),
        "protocol_sha256": full.sha256_file(protocol_path),
        "implementation": {
            "formal_lock_verification": dict(formal_implementation_audit),
            "exploratory_screen_snapshot": screen_implementation,
        },
        "parents": parents,
        "manifest_audit": manifest_audit,
        "budget": mechanism_screen_budget(),
        "environment": full.environment_audit(),
        "formal_predictor_affine_gate": predictor_result,
    }
    if predictor_gate.get("passed") is not True:
        return {
            **common,
            "claims": _claims("formal_predictor_gate_failed_fail_fast"),
            "post_predictor_stages_started": False,
            "extraction_range_audits": extraction_audits,
            "mechanism_diagnostics": None,
        }

    for stage in POST_GATE_PLAN:
        extract(stage)
    fit = full.fit_operator_state if fit_operator_fn is None else fit_operator_fn
    try:
        state, operator_audit, _ = fit(
            indices, fit_sources=full.SOURCES, protocol=protocol
        )
    except Exception as error:
        # In particular, the formal fitter raises when no candidate satisfies
        # the frozen screen criteria.  That is a legitimate negative or
        # inconclusive scientific screen, not an orchestration failure.
        return {
            **common,
            "claims": _claims("mechanism_criteria_not_met_or_fit_inconclusive"),
            "post_predictor_stages_started": True,
            "extraction_range_audits": extraction_audits,
            "mechanism_diagnostics": {
                "computed": False,
                "error": repr(error),
                "interpretation": (
                    "no deployable conclusion; inspect cached extraction range audits "
                    "and candidate fit diagnostics before changing the frozen method"
                ),
            },
        }
    diagnostics = _screen_operator_diagnostics(state, operator_audit)
    diagnostics["computed"] = True
    return {
        **common,
        "claims": _claims("bounded_mechanism_screen_complete"),
        "post_predictor_stages_started": True,
        "extraction_range_audits": extraction_audits,
        "mechanism_diagnostics": diagnostics,
    }


def write_report(path: Path, result: Mapping[str, object]) -> None:
    gate = result.get("formal_predictor_affine_gate", {})
    claims = result.get("claims", {})
    budget = result.get("budget", {})
    mechanism = result.get("mechanism_diagnostics")
    lines = [
        "# CIMC-D0-v1.1 bounded real-only mechanism screen",
        "",
        "**This screen cannot produce a formal D0 PASS or unlock downstream data.**",
        "",
        f"Status: `{claims.get('status')}`.",
        f"Formal registered predictor/affine gate: "
        f"`{'criterion met' if gate.get('passed') is True else 'criterion not met'}`.",
        "",
        "## Fixed work bound",
        "",
        f"- Selected unique real images: `{budget.get('selected_unique_real_images')}`.",
        f"- Maximum artifact accesses: `{budget.get('maximum_artifact_accesses')}`.",
        f"- Predictor-stage accesses: "
        f"`{budget.get('formal_predictor_stage_artifact_accesses')}`.",
        f"- Post-gate incremental maximum: "
        f"`{budget.get('post_predictor_incremental_maximum_artifact_accesses')}`.",
        "",
    ]
    if isinstance(mechanism, Mapping) and mechanism.get("computed") is False:
        lines.extend(
            [
                "## Exploratory ray diagnostics",
                "",
                "Mechanism fitting was negative or inconclusive on the bounded sample. "
                "This is a scientific screen result, not an execution failure.",
                f"Diagnostic error: `{mechanism.get('error')}`.",
            ]
        )
    elif isinstance(mechanism, Mapping):
        lines.extend(
            [
                "## Exploratory ray diagnostics",
                "",
                f"Provisionally retained names on screen sample: "
                f"`{mechanism.get('provisionally_retained_ray_names_on_screen_sample')}`.",
                f"Provisional ray-set record: "
                f"`{json.dumps(mechanism.get('provisional_ray_set'), sort_keys=True)}`.",
                "",
                "Frozen cutoffs were evaluated on reduced prefixes only; these are "
                "mechanism diagnostics, not formal gate results.",
            ]
        )
    else:
        lines.extend(
            [
                "## Fail-fast",
                "",
                "The registered predictor/affine gate failed; no reference, direction, "
                "or intervention stage was accessed.",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clear_stale_results(output: Path) -> None:
    for name in (
        "mechanism_screen_metrics.json",
        "mechanism_screen_failure.json",
        "mechanism_screen_report.md",
        "mechanism_screen_access_ledger.json",
    ):
        (output / name).unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run bounded real-only CIMC mechanism-ray screen"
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
        protocol, _ = load_formally_authorized_protocol(
            protocol_path, ledger
        )
        result = run_mechanism_screen(
            protocol,
            protocol_path=protocol_path,
            output=output,
            cache_root=Path(args.cache),
            device=str(args.device),
            image_chunk_size=int(args.image_chunk_size),
            inference_batch_size=int(args.inference_batch_size),
            ledger=ledger,
        )
        full.write_json(output / "mechanism_screen_metrics.json", result)
        write_report(output / "mechanism_screen_report.md", result)
        if result["formal_predictor_affine_gate"].get("passed") is not True:
            raise full.RealGateFailure(
                "Formal predictor/affine gate failed; mechanism screen stopped"
            )
    except Exception as error:
        full.write_json(
            output / "mechanism_screen_failure.json",
            {
                "mode": MODE,
                "formal_d0_pass": None,
                "formal_d0_pass_eligible": False,
                "downstream_unlock_available": False,
                "error": repr(error),
            },
        )
        raise
    finally:
        full.write_json(
            output / "mechanism_screen_access_ledger.json", ledger.to_dict()
        )


if __name__ == "__main__":
    main()
