"""Cache-only exploratory source-envelope pilot for CIMC-D0-v1.1.

The frozen mechanism screen showed that the five source-specific projected
directions of the cross-scale rotation are heterogeneous but close to a
low-rank family.  This post-hoc pilot asks one narrow question: does keeping
the five *already fitted* source directions as a fixed NNLS cone recover a
paired intervention response that the single consensus ray loses?

Safety boundary
---------------
This executable can only replay the frozen screen manifest and raw ``.npz``
artifacts.  It does not open or hash source images, load a predictor, execute a
model forward pass, access fake/GenImage/Chameleon data, fit a threshold, or
alter the formal D0-v1.1 protocol.  Results are discovery-only and cannot be
used to claim a real-only gate pass.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import analyze_cimc_mechanism_screen_failure_v1_1 as cache_replay
import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mechanism_screen_v1_1 as screen


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_SCREEN_OUTPUT = (
    PROJECT_ROOT / "outputs" / "realonly_cimc_mechanism_screen_v1_1"
)
DEFAULT_MANIFEST = DEFAULT_SCREEN_OUTPUT / "mechanism_screen_real_manifest.csv"
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "outputs" / "realonly_cimc_source_envelope_pilot_v1_1"
)
DEFAULT_JSON = DEFAULT_OUTPUT / "source_envelope_pilot_metrics.json"
DEFAULT_MARKDOWN = DEFAULT_OUTPUT / "source_envelope_pilot_report.md"
MODE = "cache_only_cimc_source_envelope_discovery_pilot_v1_1"


# Only these already materialized screen stages are reachable.  In particular,
# the predictor stage and both fine-detail intervention variants are outside
# this pilot's cache surface.
REQUIRED_STAGE_KEYS = (
    "scale_original",
    "reference_original",
    "reference_jpeg95",
    "reference_resize0875",
    "direction_original",
    "direction_rotation_fit",
    "intervention_original",
    "intervention_rotation_gate",
)
_SCREEN_STAGES_BY_KEY = {stage.key: stage for stage in screen.EXTRACTION_PLAN}
if set(REQUIRED_STAGE_KEYS) - set(_SCREEN_STAGES_BY_KEY):  # pragma: no cover
    raise RuntimeError("Required cache-only stage is absent from screen plan")
REQUIRED_STAGES = tuple(_SCREEN_STAGES_BY_KEY[key] for key in REQUIRED_STAGE_KEYS)


# This is a deliberately cheap *confirmation-worthiness* heuristic, not a
# protocol gate.  It is fixed in code before cache replay and must not be tuned
# using the discovery output.  A positive decision only authorizes a separate
# 240-forward fresh intervention check on ranks 16:32.
CONFIRMATION_HEURISTIC = {
    "minimum_source_envelope_pooled_auroc": 0.65,
    "minimum_pooled_auroc_gain_over_consensus": 0.03,
    "minimum_positive_source_paired_medians": 4,
    "minimum_median_loso_heldout_source_auroc": 0.55,
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_paired(original: pd.DataFrame, intervened: pd.DataFrame) -> None:
    keys = ("content_sha256", "source", "role")
    if len(original) != len(intervened) or any(
        original[key].astype(str).tolist()
        != intervened[key].astype(str).tolist()
        for key in keys
    ):
        raise full.ProtocolViolation("Source-envelope intervention pairing changed")


def _cosine(first: np.ndarray, second: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= np.finfo(np.float64).eps:
        return None
    return float(np.dot(first, second) / denominator)


def _subspace_basis(ray_matrix: np.ndarray, rank: int = 2) -> np.ndarray:
    rays = np.asarray(ray_matrix, dtype=np.float64)
    if rays.ndim != 2 or rays.shape[1] < 1 or not np.isfinite(rays).all():
        raise ValueError("ray_matrix must be a finite nonempty matrix")
    left, singular_values, _ = np.linalg.svd(rays, full_matrices=False)
    tolerance = (
        np.max(rays.shape)
        * np.finfo(np.float64).eps
        * (float(singular_values[0]) if singular_values.size else 0.0)
    )
    numerical_rank = int(np.sum(singular_values > tolerance))
    retained = min(int(rank), numerical_rank)
    if retained < 1:
        raise ValueError("ray_matrix has zero numerical rank")
    return np.asarray(left[:, :retained], dtype=np.float64)


def direction_geometry(
    ray_matrix: np.ndarray, source_order: Sequence[str]
) -> dict[str, object]:
    """Describe the five fixed source rays without fitting any new direction."""

    rays = np.asarray(ray_matrix, dtype=np.float64)
    names = tuple(map(str, source_order))
    if rays.ndim != 2 or rays.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("ray_matrix columns must match unique source_order")
    norms = np.linalg.norm(rays, axis=0)
    if not np.isfinite(rays).all() or not np.allclose(norms, 1.0, atol=1e-10):
        raise ValueError("source-envelope rays must be finite unit columns")

    gram = rays.T @ rays
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.0)[::-1]
    total = float(np.sum(eigenvalues))
    denominator = float(np.sum(eigenvalues**2))
    effective_rank = total * total / denominator if denominator > 0.0 else 0.0
    singular_values = np.linalg.svd(rays, compute_uv=False)
    tolerance = (
        np.max(rays.shape)
        * np.finfo(np.float64).eps
        * float(singular_values[0])
    )
    pairwise = {}
    for left_index, left_name in enumerate(names):
        for right_index in range(left_index + 1, len(names)):
            right_name = names[right_index]
            pairwise[f"{left_name}__{right_name}"] = float(
                gram[left_index, right_index]
            )
    return {
        "source_order": list(names),
        "gram_matrix": gram.tolist(),
        "gram_eigenvalues_descending": eigenvalues.tolist(),
        "singular_values_descending": singular_values.tolist(),
        "numerical_rank": int(np.sum(singular_values > tolerance)),
        "effective_rank_participation_ratio": float(effective_rank),
        "top1_gram_energy_fraction": (
            float(eigenvalues[0] / total) if total > 0.0 else 0.0
        ),
        "top2_gram_energy_fraction": (
            float(np.sum(eigenvalues[:2]) / total) if total > 0.0 else 0.0
        ),
        "pairwise_source_direction_cosines": pairwise,
    }


def _paired_operator_summary(
    original_scores: np.ndarray,
    intervened_scores: np.ndarray,
    sources: Sequence[object],
) -> dict[str, object]:
    original = np.asarray(original_scores, dtype=np.float64).reshape(-1)
    intervened = np.asarray(intervened_scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(list(map(str, sources)), dtype=object)
    if (
        original.shape != intervened.shape
        or original.size != labels.size
        or original.size == 0
        or not np.isfinite(original).all()
        or not np.isfinite(intervened).all()
    ):
        raise ValueError("paired scores and sources must be finite and aligned")
    binary = np.concatenate((np.zeros(original.size), np.ones(intervened.size)))
    pooled_scores = np.concatenate((original, intervened))
    difference = intervened - original
    order = tuple(dict.fromkeys(labels.tolist()))
    by_source: dict[str, object] = {}
    for source in order:
        selected = labels == source
        source_original = original[selected]
        source_intervened = intervened[selected]
        source_difference = difference[selected]
        by_source[source] = {
            "count": int(np.sum(selected)),
            "auroc": float(
                roc_auc_score(
                    np.concatenate(
                        (np.zeros(source_original.size), np.ones(source_intervened.size))
                    ),
                    np.concatenate((source_original, source_intervened)),
                )
            ),
            "paired_median_score_change": float(np.median(source_difference)),
            "paired_positive_fraction": float(np.mean(source_difference > 0.0)),
        }
    source_aurocs = [float(record["auroc"]) for record in by_source.values()]
    return {
        "pooled_auroc": float(roc_auc_score(binary, pooled_scores)),
        "macro_source_auroc": float(np.mean(source_aurocs)),
        "minimum_source_auroc": float(np.min(source_aurocs)),
        "paired_median_score_change": float(np.median(difference)),
        "paired_positive_fraction": float(np.mean(difference > 0.0)),
        "positive_source_paired_median_count": int(
            sum(
                float(record["paired_median_score_change"]) > 0.0
                for record in by_source.values()
            )
        ),
        "by_source": by_source,
    }


def _cone_scores(
    representations: np.ndarray, ray_matrix: np.ndarray, module: object
) -> np.ndarray:
    return np.asarray(
        module.nnls_cone_score(representations, ray_matrix), dtype=np.float64
    ).reshape(-1)


def _span_scores(representations: np.ndarray, basis: np.ndarray) -> np.ndarray:
    values = np.asarray(representations, dtype=np.float64)
    orthonormal = np.asarray(basis, dtype=np.float64)
    coefficients = values @ orthonormal
    return np.einsum("nd,nd->n", coefficients, coefficients)


def leave_one_source_audit(
    *,
    ray_matrix: np.ndarray,
    source_order: Sequence[str],
    original_representations: np.ndarray,
    intervened_representations: np.ndarray,
    intervention_sources: Sequence[object],
    module: object,
) -> dict[str, object]:
    """Reconstruct each held-out source ray and score only that source's pairs."""

    rays = np.asarray(ray_matrix, dtype=np.float64)
    names = tuple(map(str, source_order))
    labels = np.asarray(list(map(str, intervention_sources)), dtype=object)
    if rays.shape[1] != len(names):
        raise ValueError("source ray count changed")
    records: dict[str, object] = {}
    for heldout_index, heldout_source in enumerate(names):
        keep = np.ones(len(names), dtype=bool)
        keep[heldout_index] = False
        training_rays = rays[:, keep]
        target = rays[:, heldout_index]
        target_energy = float(np.dot(target, target))

        cone = module.nnls_cone_projection(target, training_rays)
        cone_projection = np.asarray(cone.projected, dtype=np.float64)
        cone_explained = float(cone.score) / target_energy

        span_coefficients, _, _, _ = np.linalg.lstsq(
            training_rays, target, rcond=None
        )
        span_projection = training_rays @ span_coefficients
        span_residual = target - span_projection
        span_explained = max(
            0.0,
            1.0 - float(np.dot(span_residual, span_residual)) / target_energy,
        )

        rank2_basis = _subspace_basis(training_rays, rank=2)
        rank2_projection = rank2_basis @ (rank2_basis.T @ target)
        rank2_residual = target - rank2_projection
        rank2_explained = max(
            0.0,
            1.0 - float(np.dot(rank2_residual, rank2_residual)) / target_energy,
        )

        heldout_rows = labels == heldout_source
        if not np.any(heldout_rows):
            raise ValueError(f"held-out source has no intervention rows: {heldout_source}")
        cone_intervention = _paired_operator_summary(
            _cone_scores(
                original_representations[heldout_rows], training_rays, module
            ),
            _cone_scores(
                intervened_representations[heldout_rows], training_rays, module
            ),
            labels[heldout_rows],
        )
        span_intervention = _paired_operator_summary(
            _span_scores(original_representations[heldout_rows], rank2_basis),
            _span_scores(intervened_representations[heldout_rows], rank2_basis),
            labels[heldout_rows],
        )
        records[heldout_source] = {
            "training_sources": [name for name in names if name != heldout_source],
            "cone_reconstruction": {
                "coefficients": np.asarray(cone.coefficients, dtype=float).tolist(),
                "explained_energy_fraction": cone_explained,
                "residual_norm_fraction": float(cone.residual_norm)
                / math.sqrt(target_energy),
                "cosine_to_reconstruction": _cosine(target, cone_projection),
            },
            "full_linear_span_reconstruction": {
                "coefficients": np.asarray(span_coefficients, dtype=float).tolist(),
                "explained_energy_fraction": float(span_explained),
                "residual_norm_fraction": float(np.linalg.norm(span_residual))
                / math.sqrt(target_energy),
                "cosine_to_reconstruction": _cosine(target, span_projection),
            },
            "rank2_linear_span_reconstruction": {
                "explained_energy_fraction": float(rank2_explained),
                "residual_norm_fraction": float(np.linalg.norm(rank2_residual))
                / math.sqrt(target_energy),
                "cosine_to_reconstruction": _cosine(target, rank2_projection),
            },
            "heldout_source_intervention_with_four_ray_cone": cone_intervention,
            "heldout_source_intervention_with_rank2_span_report_only": (
                span_intervention
            ),
        }
    return records


def confirmation_recommendation(
    *, envelope: Mapping[str, object], consensus: Mapping[str, object], loso: Mapping[str, object]
) -> dict[str, object]:
    """Apply the frozen exploratory rule; this is not a D0 pass/fail gate."""

    envelope_auc = float(envelope["pooled_auroc"])
    consensus_auc = float(consensus["pooled_auroc"])
    auc_gain = envelope_auc - consensus_auc
    positive_sources = int(envelope["positive_source_paired_median_count"])
    loso_aurocs = [
        float(
            record["heldout_source_intervention_with_four_ray_cone"]["pooled_auroc"]
        )
        for record in loso.values()
    ]
    median_loso_auc = float(np.median(loso_aurocs))
    checks = {
        "source_envelope_pooled_auroc": envelope_auc
        >= float(CONFIRMATION_HEURISTIC["minimum_source_envelope_pooled_auroc"]),
        "pooled_auroc_gain_over_consensus": auc_gain
        >= float(
            CONFIRMATION_HEURISTIC["minimum_pooled_auroc_gain_over_consensus"]
        ),
        "positive_source_paired_medians": positive_sources
        >= int(CONFIRMATION_HEURISTIC["minimum_positive_source_paired_medians"]),
        "median_loso_heldout_source_auroc": median_loso_auc
        >= float(
            CONFIRMATION_HEURISTIC["minimum_median_loso_heldout_source_auroc"]
        ),
    }
    decision = all(checks.values())
    return {
        "decision": (
            "GO_240_FORWARD_FRESH_INTERVENTION_CONFIRMATION"
            if decision
            else "NO_GO_STOP_SOURCE_ENVELOPE_BRANCH"
        ),
        "worth_240_forward_confirmation": bool(decision),
        "heuristic_fixed_before_cache_replay": dict(CONFIRMATION_HEURISTIC),
        "observed": {
            "source_envelope_pooled_auroc": envelope_auc,
            "pooled_auroc_gain_over_consensus": auc_gain,
            "positive_source_paired_median_count": positive_sources,
            "median_loso_heldout_source_auroc": median_loso_auc,
        },
        "criterion_results": checks,
        "scope": (
            "exploratory confirmation-worthiness only; never a protocol pass, "
            "threshold decision, or deployment claim"
        ),
    }


def analyze_indices(
    indices: Mapping[str, pd.DataFrame], protocol: Mapping[str, Any]
) -> dict[str, object]:
    """Fit the frozen cache-derived geometry and compare fixed operators."""

    module = __import__(
        "cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"]
    )
    sources = tuple(full.SOURCES)
    if set(indices) != set(REQUIRED_STAGE_KEYS):
        raise full.ProtocolViolation("Source-envelope cache stage set changed")

    calibrator = full.fit_affine_calibrator(indices["scale_original"], sources)
    features = {
        key: full.extract_feature_frame(indices[key], calibrator)
        for key in REQUIRED_STAGE_KEYS
        if key != "scale_original"
    }
    _assert_paired(features["direction_original"], features["direction_rotation_fit"])
    _assert_paired(
        features["intervention_original"], features["intervention_rotation_gate"]
    )

    geometry = module.ReferenceGeometry.fit(
        full.feature_matrix(features["reference_original"]),
        features["reference_original"]["source"].astype(str).tolist(),
        benign_variants={
            "jpeg95": full.feature_matrix(features["reference_jpeg95"]),
            "resize0875": full.feature_matrix(features["reference_resize0875"]),
        },
    )
    direction_sources = features["direction_original"]["source"].astype(str).tolist()
    fitted = module.fit_source_balanced_ray(
        full.feature_matrix(features["direction_original"]),
        full.feature_matrix(features["direction_rotation_fit"]),
        direction_sources,
        geometry,
    )
    source_order = tuple(map(str, fitted.source_order))
    envelope_matrix = np.asarray(
        fitted.source_projected_unit_directions, dtype=np.float64
    ).T
    consensus_matrix = np.asarray(fitted.direction, dtype=np.float64)[:, None]
    rank2_basis = _subspace_basis(envelope_matrix, rank=2)

    intervention_sources = (
        features["intervention_original"]["source"].astype(str).to_numpy()
    )
    original_representation = geometry.transform(
        full.feature_matrix(features["intervention_original"])
    )
    intervened_representation = geometry.transform(
        full.feature_matrix(features["intervention_rotation_gate"])
    )

    consensus = _paired_operator_summary(
        _cone_scores(original_representation, consensus_matrix, module),
        _cone_scores(intervened_representation, consensus_matrix, module),
        intervention_sources,
    )
    envelope = _paired_operator_summary(
        _cone_scores(original_representation, envelope_matrix, module),
        _cone_scores(intervened_representation, envelope_matrix, module),
        intervention_sources,
    )
    rank2_span = _paired_operator_summary(
        _span_scores(original_representation, rank2_basis),
        _span_scores(intervened_representation, rank2_basis),
        intervention_sources,
    )
    loso = leave_one_source_audit(
        ray_matrix=envelope_matrix,
        source_order=source_order,
        original_representations=original_representation,
        intervened_representations=intervened_representation,
        intervention_sources=intervention_sources,
        module=module,
    )
    recommendation = confirmation_recommendation(
        envelope=envelope, consensus=consensus, loso=loso
    )
    return {
        "status": "discovery_only_same_screen_prefixes",
        "data_reuse": {
            "direction_fit_role_ranks": list(range(screen.SCREEN_ROLE_COUNTS["direction_fit"])),
            "intervention_gate_role_ranks": list(
                range(screen.SCREEN_ROLE_COUNTS["intervention_gate"])
            ),
            "selection_and_evaluation_are_not_independent": True,
            "thresholds_fit_or_tuned": 0,
        },
        "affine_calibration": {
            "source_order": list(calibrator.source_order),
            "center": np.asarray(calibrator.center, dtype=float).tolist(),
            "scale": np.asarray(calibrator.scale, dtype=float).tolist(),
        },
        "reference_geometry": {
            "source_order": list(geometry.source_order),
            "source_nuisance_rank": int(geometry.source_nuisance_rank),
            "benign_nuisance_rank": int(geometry.benign_nuisance_rank),
            "combined_nuisance_rank": int(geometry.nuisance_rank),
        },
        "source_direction_geometry": direction_geometry(
            envelope_matrix, source_order
        ),
        "operators": {
            "single_consensus_ray_nnls": consensus,
            "five_source_ray_envelope_nnls": envelope,
            "rank2_linear_subspace_report_only": rank2_span,
        },
        "envelope_minus_consensus_pooled_auroc": float(
            envelope["pooled_auroc"] - consensus["pooled_auroc"]
        ),
        "leave_one_source": loso,
        "confirmation_recommendation": recommendation,
        "claims": {
            "formal_protocol_modified": False,
            "formal_gate_pass_claimed": False,
            "threshold_or_p_value_computed": False,
            "deployment_claimed": False,
            "rank2_subspace_is_report_only_and_not_a_candidate_operator": True,
        },
    }


def run_pilot(
    *, protocol_path: Path, manifest_path: Path, cache_root: Path
) -> dict[str, object]:
    protocol = _read_json(protocol_path)
    full.validate_locked_protocol(protocol)
    manifest = cache_replay._validate_manifest_for_cache_replay(
        pd.read_csv(manifest_path)
    )
    indices, cache_audit = cache_replay.rebuild_cache_indices(
        manifest,
        cache_root=cache_root,
        checkpoint_sha256=str(protocol["parents"]["predictor_sha256"]),
        stages=REQUIRED_STAGES,
    )
    analysis = analyze_indices(indices, protocol)
    return {
        "mode": MODE,
        "protocol": {
            "path": str(protocol_path),
            "canonical_sha256_excluding_self": full.canonical_protocol_sha256(
                protocol
            ),
            "locked": protocol.get("locked") is True,
            "modified_by_this_pilot": False,
        },
        "inputs": {
            "screen_manifest": str(manifest_path),
            "cache_root": str(cache_root),
            "manifest_rows": len(manifest),
        },
        "safety_boundary": {
            **cache_audit,
            "source_path_column_used_only_as_opaque_cache_identity_metadata": True,
            "source_images_opened_or_hashed": 0,
            "predictor_checkpoint_opened_or_hashed": False,
            "predictor_loads": 0,
            "model_forward_passes": 0,
            "fake_genimage_chameleon_accesses": 0,
            "formal_protocol_writes": 0,
        },
        "analysis": analysis,
    }


def write_report(path: Path, result: Mapping[str, object]) -> None:
    analysis = result["analysis"]
    operators = analysis["operators"]
    geometry = analysis["source_direction_geometry"]
    recommendation = analysis["confirmation_recommendation"]
    consensus = operators["single_consensus_ray_nnls"]
    envelope = operators["five_source_ray_envelope_nnls"]
    rank2 = operators["rank2_linear_subspace_report_only"]
    lines = [
        "# CIMC source-envelope cache-only discovery pilot",
        "",
        "This analysis replayed frozen raw cache artifacts only. It opened no "
        "source image or predictor, ran zero model forwards, accessed no fake, "
        "GenImage, or Chameleon data, changed no formal protocol, and fitted no "
        "threshold. The direction and intervention prefixes are reused, so this "
        "is discovery evidence only.",
        "",
        "## Source-direction geometry",
        "",
        f"Gram eigenvalues (descending): "
        f"`{json.dumps(geometry['gram_eigenvalues_descending'])}`.",
        f"Top-2 Gram energy: `{geometry['top2_gram_energy_fraction']:.6f}`; "
        f"participation-ratio effective rank: "
        f"`{geometry['effective_rank_participation_ratio']:.6f}`.",
        "",
        "## Same-prefix intervention comparison",
        "",
        f"Single consensus ray pooled AUROC: `{consensus['pooled_auroc']:.6f}`; "
        f"macro source AUROC: `{consensus['macro_source_auroc']:.6f}`.",
        f"Five-source NNLS envelope pooled AUROC: `{envelope['pooled_auroc']:.6f}`; "
        f"macro source AUROC: `{envelope['macro_source_auroc']:.6f}`.",
        f"Envelope minus consensus pooled AUROC: "
        f"`{analysis['envelope_minus_consensus_pooled_auroc']:.6f}`.",
        f"Rank-2 linear subspace (report-only) pooled AUROC: "
        f"`{rank2['pooled_auroc']:.6f}`.",
        f"Envelope per-source paired evidence: "
        f"`{json.dumps(envelope['by_source'], sort_keys=True)}`.",
        "",
        "## Leave-one-source audit",
        "",
    ]
    for source, record in analysis["leave_one_source"].items():
        cone = record["cone_reconstruction"]
        span = record["rank2_linear_span_reconstruction"]
        heldout = record["heldout_source_intervention_with_four_ray_cone"]
        lines.append(
            f"- `{source}`: cone reconstruction energy "
            f"`{cone['explained_energy_fraction']:.6f}`, rank-2 span energy "
            f"`{span['explained_energy_fraction']:.6f}`, held-out-source "
            f"four-ray AUROC `{heldout['pooled_auroc']:.6f}`, paired median "
            f"`{heldout['paired_median_score_change']:.6g}`."
        )
    lines.extend(
        [
            "",
            "## Bounded next-step decision",
            "",
            f"Decision: `{recommendation['decision']}`.",
            f"Fixed exploratory criteria: "
            f"`{json.dumps(recommendation['heuristic_fixed_before_cache_replay'], sort_keys=True)}`.",
            f"Criterion results: "
            f"`{json.dumps(recommendation['criterion_results'], sort_keys=True)}`.",
            "",
            "A GO authorizes only a separately registered 240-forward check on "
            "previously unseen intervention ranks 16:32. It is not a formal D0 "
            "pass and cannot authorize fake, GenImage, Chameleon, threshold, or "
            "deployment evaluation.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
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
    result = run_pilot(
        protocol_path=Path(args.protocol),
        manifest_path=Path(args.manifest),
        cache_root=Path(args.cache),
    )
    full.write_json(Path(args.json), result)
    write_report(Path(args.markdown), result)


if __name__ == "__main__":
    main()
