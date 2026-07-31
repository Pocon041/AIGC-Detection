"""Exploratory full-resolution predictor-gate audit for CIMC-D0-v1.1.

This executable answers one narrow question before any expensive full D0 run:
does the frozen conditional predictor pass its registered real-only gate when
the *formal* ``scale_fit`` and ``predictor_gate`` sample counts are used?

Only two original-image stages exist here.  They contain 64 ``scale_fit`` and
32 ``predictor_gate`` images per frozen real source, for at most 480 model
forwards.  The executable then stops unconditionally.  Its output is an
exploratory resolution audit, never a formal D0 PASS and never an unlock for
any downstream dataset.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mini_v1_1 as mini


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_cimc_predictor_gate_resolution_v1_1"
# Deliberately reuse the mini cache.  The stage names, variants, checkpoint,
# source content hashes and CACHE_VERSION are identical, so the first 60
# prefix artifacts can be reused without weakening cache identity.
DEFAULT_CACHE = mini.DEFAULT_CACHE

MODE = "exploratory_real_only_predictor_gate_resolution_audit"
AUDIT_ROLE_COUNTS = {
    "scale_fit": full.ROLE_COUNTS["scale_fit"],
    "predictor_gate": full.ROLE_COUNTS["predictor_gate"],
}
DISCOVERY_PREFIX_COUNT = 4
REPLICATION_RANK_START = DISCOVERY_PREFIX_COUNT
REPLICATION_RANK_STOP = full.ROLE_COUNTS["predictor_gate"]


@dataclass(frozen=True)
class ExtractionStage:
    key: str
    role: str
    variant: full.VariantSpec


EXTRACTION_PLAN = (
    ExtractionStage("scale_original", "scale_fit", full.ORIGINAL),
    ExtractionStage("predictor_original", "predictor_gate", full.ORIGINAL),
)


def inference_budget() -> dict[str, object]:
    """Return the exact immutable information/forward budget."""

    stage_counts = {
        stage.key: len(full.SOURCES) * int(AUDIT_ROLE_COUNTS[stage.role])
        for stage in EXTRACTION_PLAN
    }
    maximum = int(sum(stage_counts.values()))
    if maximum != 480:
        raise AssertionError(f"Predictor-gate audit budget drifted: {maximum} != 480")
    return {
        "source_count": len(full.SOURCES),
        "roles": list(AUDIT_ROLE_COUNTS),
        "role_counts_per_source": dict(AUDIT_ROLE_COUNTS),
        "variants": [stage.variant.name for stage in EXTRACTION_PLAN],
        "unique_real_images": maximum,
        "maximum_image_variant_forwards": maximum,
        "stage_image_variant_forwards": stage_counts,
        "hard_stop_after_stage": "predictor_original",
        "cache_note": (
            "actual forwards equal cache misses and may be lower; selected source bytes "
            "are SHA-verified before any raw-cache lookup"
        ),
    }


def build_resolution_manifest(
    revised: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select exactly the formal prefixes for the two registered gate roles."""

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
        raise full.ProtocolViolation(
            f"Revised real manifest lacks columns: {sorted(missing)}"
        )
    frame = revised.copy()
    if set(frame["source"].astype(str)) != set(full.SOURCES):
        raise full.ProtocolViolation(
            "Resolution-audit manifest source set differs from the formal registry"
        )
    if set(frame["role"].astype(str)) != set(full.REVISED_ROLES):
        raise full.ProtocolViolation(
            "Resolution-audit input does not contain every formal real role"
        )

    blocks: list[pd.DataFrame] = []
    prefixes: dict[str, object] = {}
    for source in full.SOURCES:
        for role in AUDIT_ROLE_COUNTS:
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
            group["role_rank"] = pd.to_numeric(
                group["role_rank"], errors="raise"
            ).astype(int)
            group = group.sort_values("role_rank", kind="mergesort")
            expected_ranks = list(range(formal_count))
            if group["role_rank"].tolist() != expected_ranks:
                raise full.ProtocolViolation(
                    f"Formal role_rank is not contiguous for {source}/{role}"
                )
            # The selected prefix is the entire frozen role.  Keeping this as
            # an explicit prefix operation makes the relationship to the mini
            # preflight auditable and prevents accidental random resampling.
            selected = group.iloc[: int(AUDIT_ROLE_COUNTS[role])].copy()
            if selected["role_rank"].tolist() != expected_ranks:
                raise full.ProtocolViolation(
                    f"Resolution audit is not the frozen prefix for {source}/{role}"
                )
            blocks.append(selected)
            prefixes[f"{source}|{role}"] = {
                "formal_count": formal_count,
                "selected_count": len(selected),
                "selected_role_rank_interval": [0, formal_count],
            }

    selected = pd.concat(blocks, ignore_index=True)
    normalized_paths = selected["path"].astype(str).map(full.canonical_path)
    if normalized_paths.duplicated().any():
        raise full.ProtocolViolation("Resolution-audit roles repeat a normalized path")
    hashes = selected["content_sha256"].astype(str).str.strip().str.casefold()
    if hashes.duplicated().any() or (~hashes.str.fullmatch(r"[0-9a-f]{64}")).any():
        raise full.ProtocolViolation(
            "Resolution-audit roles are not exact-content isolated"
        )
    phashes = selected["phash64"].astype(str).str.strip().str.casefold()
    if (~phashes.str.fullmatch(r"[0-9a-f]{16}")).any():
        raise full.ProtocolViolation("Resolution-audit pHash64 is malformed")
    selected["content_sha256"] = hashes
    selected["phash64"] = phashes
    near = full._cross_role_near_duplicate_count(selected, maximum_distance=2)
    if near:
        raise full.ProtocolViolation(
            f"Resolution-audit roles contain {near} cross-role pHash pairs at distance <=2"
        )
    selected = selected.reset_index(drop=True)
    expected_rows = int(inference_budget()["unique_real_images"])
    if len(selected) != expected_rows:
        raise AssertionError(
            f"Internal resolution-audit row-count error: {len(selected)} != {expected_rows}"
        )
    return selected, {
        "selection_rule": (
            "select exactly role_rank [0, frozen formal count) for scale_fit and "
            "predictor_gate in every frozen source; no replacement"
        ),
        "sources": list(full.SOURCES),
        "roles": list(AUDIT_ROLE_COUNTS),
        "role_counts_per_source": dict(AUDIT_ROLE_COUNTS),
        "selected_unique_real_images": len(selected),
        "path_duplicates": 0,
        "content_sha256_duplicates": 0,
        "cross_role_phash_distance_at_most_2_overlap": 0,
        "prefixes": prefixes,
    }


def load_and_verify_resolution_manifest(
    parent_path: str | Path,
    ledger: full.AccessLedger,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build formal metadata, select two prefixes, then hash every selected byte source."""

    parent = full.ledger_read_csv(
        parent_path,
        ledger,
        kind="real",
        purpose="formal real manifest rows for predictor-gate resolution audit",
    )
    revised, formal_metadata_audit = full.build_revised_real_manifest(parent)
    selected, audit = build_resolution_manifest(revised)
    mismatches: list[str] = []
    for row in selected.to_dict("records"):
        literal = str(row["path"])
        observed = full.ledger_sha256_file(
            literal,
            ledger,
            kind="real",
            purpose=f"verify formal prefix {row['source']}/{row['role']}",
        )
        if observed.casefold() != str(row["content_sha256"]).casefold():
            mismatches.append(full.sha256_text(literal))
            if len(mismatches) >= 5:
                break
    if mismatches:
        raise full.ProtocolViolation(
            "Stale selected real content hashes (path digests only): "
            f"{mismatches}"
        )
    audit["verified_selected_file_count"] = len(selected)
    audit["formal_manifest_metadata_audit"] = formal_metadata_audit
    return selected, audit


def verify_pre_real_authorization(
    protocol: Mapping[str, Any], ledger: full.AccessLedger
) -> dict[str, object]:
    """Recheck the formal lock and all registered implementation hashes."""

    full.validate_locked_protocol(protocol)
    implementation = full.verify_implementation_parents(protocol, ledger, PROJECT_ROOT)
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise AssertionError("Formal authorization unexpectedly touched real data")
    return implementation


def exploratory_implementation_snapshot(ledger: full.AccessLedger) -> dict[str, object]:
    """Bind this unregistered audit executable without modifying the protocol."""

    paths = (
        Path(__file__).name,
        "test_run_realonly_cimc_predictor_gate_resolution_v1_1.py",
        Path(mini.__file__).name,
    )
    observed: dict[str, str] = {}
    for relative in paths:
        observed[relative] = full.ledger_sha256_file(
            PROJECT_ROOT / relative,
            ledger,
            kind="implementation",
            purpose="exploratory predictor-gate resolution audit snapshot",
        )
    return {
        "registered_as_formal_protocol_implementation": False,
        "files": observed,
        "formal_protocol_or_registry_modified": False,
        "raw_cache_version_reused_verbatim": full.CACHE_VERSION,
    }


def extract_two_registered_stages(
    selected: pd.DataFrame,
    *,
    predictor: object,
    checkpoint_sha256: str,
    cache_root: Path,
    output: Path,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: full.AccessLedger,
) -> tuple[dict[str, pd.DataFrame], dict[str, Mapping[str, object]]]:
    """Extract exactly scale-original and predictor-original, then return."""

    indices: dict[str, pd.DataFrame] = {}
    audits: dict[str, Mapping[str, object]] = {}
    for stage in EXTRACTION_PLAN:
        metadata = selected.loc[
            selected["role"].astype(str).eq(stage.role)
        ].reset_index(drop=True)
        expected = len(full.SOURCES) * int(AUDIT_ROLE_COUNTS[stage.role])
        if len(metadata) != expected:
            raise full.ProtocolViolation(
                f"Resolution extraction count drifted for {stage.role}: "
                f"{len(metadata)} != {expected}"
            )
        index, audit = full.ensure_variant_artifacts(
            metadata,
            stage.variant,
            predictor=predictor,
            checkpoint_sha256=checkpoint_sha256,
            cache_root=cache_root,
            output=output,
            stage=stage.key,
            image_chunk_size=image_chunk_size,
            inference_batch_size=inference_batch_size,
            ledger=ledger,
            access_kind="real",
        )
        indices[stage.key] = index
        audits[f"{stage.key}|{stage.variant.name}"] = audit
    if tuple(indices) != tuple(stage.key for stage in EXTRACTION_PLAN):
        raise AssertionError("Resolution audit extracted an unregistered stage")
    return indices, audits


def predictor_resolution_record(payload: Mapping[str, object]) -> dict[str, object]:
    """Remove confirmatory-looking pass vocabulary from the exploratory output."""

    result = dict(payload)
    criterion = result.pop("passed", None)
    result["full_frozen_predictor_criterion_met"] = (
        bool(criterion) if criterion is not None else None
    )
    result["formal_d0_pass"] = None
    result["formal_d0_pass_eligible"] = False
    result["downstream_unlock"] = False
    return result


def mechanism_postmortem_replication(
    predictor_index: pd.DataFrame,
    calibrator: object,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, object], pd.DataFrame]:
    """Replicate the mini affine decomposition on discovery-excluded ranks.

    This is a preregistered postmortem of *why* the affine gate behaves as it
    does.  It is computed from already decoded artifacts and is structurally
    unable to change the frozen all-32-image predictor decision.
    """

    required = {"source", "role", "role_rank", "path", "artifact_path"}
    missing = required - set(predictor_index)
    if missing:
        raise full.ProtocolViolation(
            f"Predictor postmortem index lacks columns: {sorted(missing)}"
        )
    frame = predictor_index.copy()
    if set(frame["source"].astype(str)) != set(full.SOURCES):
        raise full.ProtocolViolation("Predictor postmortem source set drifted")
    if set(frame["role"].astype(str)) != {"predictor_gate"}:
        raise full.ProtocolViolation("Predictor postmortem received a non-gate role")
    frame["role_rank"] = pd.to_numeric(frame["role_rank"], errors="raise").astype(int)
    expected_all = list(range(int(REPLICATION_RANK_STOP)))
    for source in full.SOURCES:
        ranks = sorted(
            frame.loc[frame["source"].astype(str).eq(source), "role_rank"].tolist()
        )
        if ranks != expected_all:
            raise full.ProtocolViolation(
                f"Predictor postmortem requires exact formal ranks for {source}"
            )
    replication = frame.loc[
        frame["role_rank"].between(
            REPLICATION_RANK_START, REPLICATION_RANK_STOP - 1, inclusive="both"
        )
    ].copy()
    expected_replication = len(full.SOURCES) * (
        REPLICATION_RANK_STOP - REPLICATION_RANK_START
    )
    if len(replication) != expected_replication:
        raise AssertionError("Predictor postmortem replication count drifted")

    center = np.asarray(calibrator.center, dtype=np.float64).reshape(9, 1, 1)
    scale = np.asarray(calibrator.scale, dtype=np.float64).reshape(9, 1, 1)
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)) or np.any(
        scale <= 0.0
    ):
        raise full.ProtocolViolation("Predictor postmortem calibrator is invalid")

    rows: list[dict[str, object]] = []
    for record in replication.to_dict("records"):
        artifact = full._artifact_from_index_row(record)
        q = np.asarray(artifact["q"], dtype=np.float64)
        if q.ndim != 3 or q.shape[0] != 9 or not np.all(np.isfinite(q)):
            raise full.ProtocolViolation("Predictor postmortem q artifact is invalid")
        unconditional_q = np.asarray(
            artifact["unconditional_q"], dtype=np.float64
        )
        predicted_scale = np.asarray(artifact["scale"], dtype=np.float64)
        marginal_scale = np.asarray(
            artifact["target_scale"], dtype=np.float64
        ).reshape(9, 1, 1)
        if (
            unconditional_q.shape != q.shape
            or predicted_scale.shape != q.shape
            or marginal_scale.shape != (9, 1, 1)
            or not np.all(np.isfinite(unconditional_q))
            or not np.all(np.isfinite(predicted_scale))
            or not np.all(np.isfinite(marginal_scale))
            or np.any(predicted_scale <= 0.0)
            or np.any(marginal_scale <= 0.0)
        ):
            raise full.ProtocolViolation(
                "Predictor postmortem conditional/marginal scale artifact is invalid"
            )
        full_delta = 0.5 * (((q - center) / scale) ** 2 - q**2) + np.log(scale)
        center_delta = 0.5 * ((q - center) ** 2 - q**2)
        scale_delta = 0.5 * ((q / scale) ** 2 - q**2) + np.log(scale)
        raw_conditional_minus_marginal = (
            0.5 * (q**2 - unconditional_q**2)
            + np.log(predicted_scale)
            - np.log(marginal_scale)
        )
        calibrated_conditional_minus_marginal = (
            raw_conditional_minus_marginal + full_delta
        )
        rows.append(
            {
                "path": record["path"],
                "source": record["source"],
                "role": record["role"],
                "role_rank": int(record["role_rank"]),
                "full_affine_nll_delta": float(np.mean(full_delta)),
                "center_only_nll_delta": float(np.mean(center_delta)),
                "scale_only_nll_delta": float(np.mean(scale_delta)),
                "raw_conditional_minus_marginal_nll_delta": float(
                    np.mean(raw_conditional_minus_marginal)
                ),
                "calibrated_conditional_minus_marginal_nll_delta": float(
                    np.mean(calibrated_conditional_minus_marginal)
                ),
            }
        )
    row_frame = pd.DataFrame(rows)
    bootstrap_seed = int(protocol["seeds"]["bootstrap"])
    estimates: dict[str, object] = {}
    for name in ("full_affine", "center_only", "scale_only"):
        estimates[name] = full.source_balanced_bootstrap(
            row_frame[f"{name}_nll_delta"].to_numpy(np.float64),
            row_frame["source"].astype(str).tolist(),
            full.SOURCES,
            replicates=full.BOOTSTRAP_REPLICATES,
            seed=bootstrap_seed,
        )
    conditional_vs_marginal: dict[str, object] = {}
    for name in ("raw_conditional", "calibrated_conditional"):
        conditional_vs_marginal[name] = full.source_balanced_bootstrap(
            row_frame[f"{name}_minus_marginal_nll_delta"].to_numpy(np.float64),
            row_frame["source"].astype(str).tolist(),
            full.SOURCES,
            replicates=full.BOOTSTRAP_REPLICATES,
            seed=bootstrap_seed,
        )
    return {
        "analysis_kind": "mechanism_postmortem_replication",
        "decision_role": "report_only_never_gate_pass_or_tuning",
        "uses_existing_artifacts_only": True,
        "additional_model_forwards": 0,
        "calibrator_source": "formal scale_fit ranks 0:64 per source",
        "formal_gate_unchanged": (
            "full affine on all predictor_gate ranks 0:32 per source"
        ),
        "discovery_excluded_rank_interval": [0, REPLICATION_RANK_START],
        "replication_rank_interval": [REPLICATION_RANK_START, REPLICATION_RANK_STOP],
        "replication_images_per_source": (
            REPLICATION_RANK_STOP - REPLICATION_RANK_START
        ),
        "bootstrap": {
            "replicates": full.BOOTSTRAP_REPLICATES,
            "seed": bootstrap_seed,
            "aggregation": "equal-source image bootstrap",
            "ci": "two-sided percentile [0.025,0.975]",
        },
        "nll_delta_calibrated_minus_raw": estimates,
        "conditional_vs_registered_marginal_nll_delta": conditional_vs_marginal,
        "conditional_vs_marginal_definition": (
            "mean[0.5*(q_cond^2-q_marginal^2) + log(s_cond) - "
            "log(s_marginal)]; Gaussian constant cancels"
        ),
        "formal_d0_pass": None,
        "formal_d0_pass_eligible": False,
        "affects_frozen_predictor_decision": False,
        "downstream_unlock": False,
    }, row_frame


def run_resolution_audit(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    output: Path,
    cache_root: Path,
    device: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: full.AccessLedger,
) -> dict[str, object]:
    """Run the formal-count predictor gate and forcibly stop after 480 maxima."""

    implementation_audit = verify_pre_real_authorization(protocol, ledger)
    exploratory_snapshot = exploratory_implementation_snapshot(ledger)
    if any(event.kind.casefold() == "real" for event in ledger.events):
        raise full.ProtocolViolation(
            "Real I/O occurred before the lock and implementation checks completed"
        )

    output.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    parents = full.verify_real_parents(protocol, ledger, PROJECT_ROOT)
    selected, manifest_audit = load_and_verify_resolution_manifest(
        parents["real_manifest_path"], ledger
    )
    selected.to_csv(output / "predictor_gate_resolution_manifest.csv", index=False)
    manifest_audit["output_manifest_sha256"] = full.sha256_file(
        output / "predictor_gate_resolution_manifest.csv"
    )
    full.write_json(output / "predictor_gate_resolution_manifest_audit.json", manifest_audit)

    predictor = full.load_predictor(Path(parents["predictor_path"]), device)
    indices, extraction = extract_two_registered_stages(
        selected,
        predictor=predictor,
        checkpoint_sha256=str(parents["predictor_sha256"]),
        cache_root=cache_root,
        output=output,
        image_chunk_size=image_chunk_size,
        inference_batch_size=inference_batch_size,
        ledger=ledger,
    )
    calibrator = full.fit_affine_calibrator(indices["scale_original"], full.SOURCES)
    gate, rows = full.predictor_affine_gate(
        indices["predictor_original"], calibrator, protocol
    )
    rows.to_csv(output / "predictor_gate_resolution_rows.csv", index=False)
    diagnostic = predictor_resolution_record(gate)
    postmortem, postmortem_rows = mechanism_postmortem_replication(
        indices["predictor_original"], calibrator, protocol
    )
    postmortem_rows.to_csv(
        output / "predictor_gate_mechanism_postmortem_rows.csv", index=False
    )

    # Deliberate terminal boundary: there is no operator/reference/direction,
    # threshold, heldout, stress, fake, external, or downstream API here.
    return {
        "mode": MODE,
        "status": "forced_stop_after_predictor_gate",
        "claim_boundary": {
            "real_only": True,
            "two_registered_roles_only": list(AUDIT_ROLE_COUNTS),
            "two_original_variants_only": [stage.variant.name for stage in EXTRACTION_PLAN],
            "formal_d0_pass": None,
            "formal_d0_pass_eligible": False,
            "downstream_unlock": False,
        },
        "protocol_path": str(protocol_path),
        "protocol_sha256": full.sha256_file(protocol_path),
        "implementation": {
            "formal_lock_verification": implementation_audit,
            "exploratory_snapshot": exploratory_snapshot,
        },
        "parents": parents,
        "manifest_audit": manifest_audit,
        "inference_budget": inference_budget(),
        "extraction": extraction,
        "predictor_gate_resolution": diagnostic,
        "mechanism_postmortem_replication": postmortem,
        "summary": {
            "full_frozen_predictor_criterion_met": diagnostic[
                "full_frozen_predictor_criterion_met"
            ],
            "formal_d0_pass": None,
            "formal_d0_pass_eligible": False,
            "downstream_unlock": False,
            "next_stage_executed": False,
        },
    }


def write_report(path: Path, metrics: Mapping[str, object]) -> None:
    budget = metrics.get("inference_budget", {})
    diagnostic = metrics.get("predictor_gate_resolution", {})
    postmortem = metrics.get("mechanism_postmortem_replication", {})
    extraction = metrics.get("extraction", {})
    reused = 0
    created = 0
    repaired = 0
    if isinstance(extraction, Mapping):
        for value in extraction.values():
            if isinstance(value, Mapping):
                reused += int(value.get("reused", 0))
                created += int(value.get("created", 0))
                repaired += int(value.get("repaired", 0))
    criterion = (
        diagnostic.get("full_frozen_predictor_criterion_met")
        if isinstance(diagnostic, Mapping)
        else None
    )
    ci = None
    if isinstance(diagnostic, Mapping):
        nll = diagnostic.get("calibrated_minus_raw_nll", {})
        if isinstance(nll, Mapping):
            ci = nll.get("ci95")
    lines = [
        "# CIMC-D0-v1.1 predictor-gate resolution audit",
        "",
        "**Exploratory real-only resolution audit; never a formal D0 PASS or downstream unlock.**",
        "",
        "The audit used only the frozen `scale_fit` and `predictor_gate` prefixes, "
        "both with the original-image variant, and then stopped unconditionally.",
        "",
        "## Budget",
        "",
        f"- Selected real images: `{budget.get('unique_real_images')}`.",
        f"- Maximum model forwards: `{budget.get('maximum_image_variant_forwards')}`.",
        f"- Cache: reused `{reused}`, created `{created}`, repaired `{repaired}`.",
        "",
        "## Predictor criterion",
        "",
        f"- Full frozen criterion met at this resolution: `{criterion}`.",
        f"- Calibrated-minus-raw NLL bootstrap 95% CI: `{ci}`.",
        "- Formal D0 pass: `None`.",
        "- Downstream unlock: `False`.",
        "",
        "## Mechanism postmortem replication",
        "",
        "Ranks `0:4` per source are discovery-excluded. The fixed replication uses "
        "ranks `4:32` and existing artifacts only, with zero extra model forwards.",
        "This decomposition is report-only and cannot affect the frozen predictor decision.",
        "",
    ]
    if isinstance(postmortem, Mapping):
        estimates = postmortem.get("nll_delta_calibrated_minus_raw", {})
        if isinstance(estimates, Mapping):
            for name in ("full_affine", "center_only", "scale_only"):
                item = estimates.get(name, {})
                if isinstance(item, Mapping):
                    lines.append(
                        f"- `{name}` source-balanced NLL delta: "
                        f"`{item.get('source_balanced_mean')}`, CI95 `{item.get('ci95')}`."
                    )
        conditional = postmortem.get(
            "conditional_vs_registered_marginal_nll_delta", {}
        )
        if isinstance(conditional, Mapping):
            for name in ("raw_conditional", "calibrated_conditional"):
                item = conditional.get(name, {})
                if isinstance(item, Mapping):
                    lines.append(
                        f"- `{name}_minus_marginal` source-balanced NLL delta: "
                        f"`{item.get('source_balanced_mean')}`, CI95 `{item.get('ci95')}`."
                    )
    lines.extend([
        "",
        "No later role, intervention, threshold, heldout, or external evaluation was run.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clear_stale_results(output: Path) -> None:
    for name in (
        "predictor_gate_resolution_metrics.json",
        "predictor_gate_resolution_failure.json",
        "predictor_gate_resolution_report.md",
        "predictor_gate_resolution_access_ledger.json",
    ):
        (output / name).unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the locked real-only CIMC predictor-gate resolution audit"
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
        # Reuse the mini runner's lock-first loader.  run_resolution_audit then
        # independently repeats the formal implementation verification before
        # permitting its first real event.
        protocol, _ = mini.load_formally_authorized_protocol(protocol_path, ledger)
        result = run_resolution_audit(
            protocol,
            protocol_path=protocol_path,
            output=output,
            cache_root=Path(args.cache),
            device=str(args.device),
            image_chunk_size=int(args.image_chunk_size),
            inference_batch_size=int(args.inference_batch_size),
            ledger=ledger,
        )
        full.write_json(output / "predictor_gate_resolution_metrics.json", result)
        write_report(output / "predictor_gate_resolution_report.md", result)
    except Exception as error:
        full.write_json(
            output / "predictor_gate_resolution_failure.json",
            {
                "mode": MODE,
                "status": "failed_before_forced_stop",
                "formal_d0_pass": None,
                "formal_d0_pass_eligible": False,
                "downstream_unlock": False,
                "error": repr(error),
            },
        )
        raise
    finally:
        full.write_json(
            output / "predictor_gate_resolution_access_ledger.json",
            ledger.to_dict(),
        )


if __name__ == "__main__":
    main()
