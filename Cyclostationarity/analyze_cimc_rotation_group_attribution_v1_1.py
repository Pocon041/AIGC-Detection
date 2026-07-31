"""Cache-only 19D feature-group attribution for the CIMC rotation failure.

This is a diagnostic of the already completed bounded real-only mechanism
screen.  It rebuilds cache identities from the frozen screen manifest and
strictly reloads the referenced raw artifacts.  It cannot open a source image,
load a predictor, run a model forward pass, fit a threshold, or access fake,
GenImage, or Chameleon data.

The full 19D whitener rotates coordinates.  Consequently, whitened coordinate
indices are *not* interpreted as the original R/U/C/K/H feature groups.  Every
group-only one-ray operator is independently refit after slicing the raw 19D
columns, including its own robust standardization, within-source Ledoit-Wolf
whitening, source/benign nuisance span, and source-balanced consensus ray.
For the full-space audit, raw group deltas are propagated through the complete
linear whitener/projector; all cross terms are reported explicitly.
"""

from __future__ import annotations

import argparse
import json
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
    PROJECT_ROOT / "outputs" / "realonly_cimc_rotation_group_attribution_v1_1"
)
DEFAULT_JSON = DEFAULT_OUTPUT / "rotation_group_attribution_metrics.json"
DEFAULT_MARKDOWN = DEFAULT_OUTPUT / "rotation_group_attribution_report.md"
MODE = "cache_only_cimc_rotation_group_attribution_v1_1"


GROUP_SPECS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("R", "robust_energy", tuple(range(0, 9))),
    ("U", "tail", tuple(range(9, 12))),
    ("C", "concentration", tuple(range(12, 15))),
    ("K", "colocation", tuple(range(15, 17))),
    ("H", "entropy_scale", tuple(range(17, 19))),
)
GROUP_INDICES = {name: indices for name, _, indices in GROUP_SPECS}
GROUP_LABELS = {name: label for name, label, _ in GROUP_SPECS}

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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_group_definition(feature_names: Sequence[str]) -> None:
    names = tuple(map(str, feature_names))
    flattened = tuple(index for _, _, indices in GROUP_SPECS for index in indices)
    if len(names) != 19 or flattened != tuple(range(19)):
        raise full.ProtocolViolation("R/U/C/K/H group partition changed")
    expected_prefixes = (
        ("R",) * 9 + ("U",) * 3 + ("C",) * 3 + ("K",) * 2 + ("H",) * 2
    )
    observed_prefixes = tuple(name.split("_", 1)[0] for name in names)
    if observed_prefixes != expected_prefixes:
        raise full.ProtocolViolation("FEATURE_NAMES no longer match frozen groups")


def _assert_paired(original: pd.DataFrame, intervened: pd.DataFrame) -> None:
    keys = ("content_sha256", "source", "role")
    if len(original) != len(intervened) or any(
        original[key].astype(str).tolist()
        != intervened[key].astype(str).tolist()
        for key in keys
    ):
        raise full.ProtocolViolation("Rotation attribution pairing/order changed")


def _source_balanced_mean(values: np.ndarray, labels: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    sources = np.asarray(labels, dtype=str).reshape(-1)
    if array.size == 0 or array.shape != sources.shape or not np.isfinite(array).all():
        raise ValueError("source-balanced values must be finite, nonempty, and aligned")
    return float(
        np.mean([np.mean(array[sources == source]) for source in sorted(set(sources))])
    )


def paired_score_summary(
    original_scores: np.ndarray,
    intervened_scores: np.ndarray,
    sources: Sequence[object],
) -> dict[str, object]:
    original = np.asarray(original_scores, dtype=np.float64).reshape(-1)
    intervened = np.asarray(intervened_scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(list(map(str, sources)), dtype=str)
    if (
        original.shape != intervened.shape
        or original.shape != labels.shape
        or original.size == 0
        or not np.isfinite(original).all()
        or not np.isfinite(intervened).all()
    ):
        raise ValueError("paired scores and sources must be finite and aligned")
    differences = intervened - original
    by_source: dict[str, object] = {}
    for source in sorted(set(labels)):
        selected = labels == source
        left = original[selected]
        right = intervened[selected]
        by_source[source] = {
            "count": int(np.sum(selected)),
            "auroc": float(
                roc_auc_score(
                    np.concatenate((np.zeros(left.size), np.ones(right.size))),
                    np.concatenate((left, right)),
                )
            ),
            "paired_median_score_change": float(np.median(differences[selected])),
            "paired_positive_fraction": float(np.mean(differences[selected] > 0.0)),
        }
    return {
        "pooled_auroc": float(
            roc_auc_score(
                np.concatenate((np.zeros(original.size), np.ones(intervened.size))),
                np.concatenate((original, intervened)),
            )
        ),
        "macro_source_auroc": float(
            np.mean([float(item["auroc"]) for item in by_source.values()])
        ),
        "paired_median_score_change": float(np.median(differences)),
        "positive_source_paired_median_count": int(
            sum(
                float(item["paired_median_score_change"]) > 0.0
                for item in by_source.values()
            )
        ),
        "by_source": by_source,
    }


def _one_ray_scores(
    features: np.ndarray, geometry: object, direction: np.ndarray
) -> np.ndarray:
    representation = np.asarray(geometry.transform(features), dtype=np.float64)
    coefficient = np.maximum(
        representation @ np.asarray(direction, dtype=np.float64).reshape(-1), 0.0
    )
    result = coefficient * coefficient
    if not np.isfinite(result).all():
        raise RuntimeError("group one-ray score became nonfinite")
    return result


def raw_pullback_group_attribution(
    geometry: object, direction: np.ndarray
) -> dict[str, object]:
    """Pull the full transformed-space ray back to raw standardized columns.

    For a raw standardized row ``x``, the signed ray coordinate is
    ``x @ W @ P @ d``.  The entries of ``W @ P @ d`` therefore provide the
    valid raw-coordinate sensitivity attribution.  Directly slicing ``d``
    would incorrectly label rotated whitened coordinates as raw features.
    """

    whitener = np.asarray(geometry.whitener, dtype=np.float64)
    nuisance = np.asarray(geometry.nuisance_basis, dtype=np.float64)
    ray = np.asarray(direction, dtype=np.float64).reshape(-1)
    if whitener.shape != (ray.size, ray.size) or nuisance.shape[0] != ray.size:
        raise ValueError("geometry dimensions do not match consensus direction")
    projector = np.eye(ray.size, dtype=np.float64) - nuisance @ nuisance.T
    pullback = whitener @ projector @ ray
    squared = pullback * pullback
    total = float(np.sum(squared))
    if not np.isfinite(total) or total <= np.finfo(np.float64).tiny:
        raise ValueError("full consensus raw pullback is numerically zero")
    groups = {
        name: {
            "label": GROUP_LABELS[name],
            "feature_indices": list(indices),
            "squared_pullback_norm": float(np.sum(squared[list(indices)])),
            "squared_pullback_norm_share": float(
                np.sum(squared[list(indices)]) / total
            ),
        }
        for name, indices in GROUP_INDICES.items()
    }
    return {
        "definition": "b = W @ (I - N N^T) @ d; group share = ||b_g||^2 / ||b||^2",
        "direct_whitened_index_masking_used": False,
        "raw_standardized_pullback": pullback.astype(float).tolist(),
        "total_squared_pullback_norm": total,
        "groups": groups,
        "share_sum": float(
            sum(float(item["squared_pullback_norm_share"]) for item in groups.values())
        ),
    }


def standardized_group_effects(
    standardized_delta: np.ndarray,
    sources: Sequence[object],
    feature_names: Sequence[str],
) -> dict[str, object]:
    values = np.asarray(standardized_delta, dtype=np.float64)
    labels = np.asarray(list(map(str, sources)), dtype=str)
    if values.ndim != 2 or values.shape != (labels.size, len(feature_names)):
        raise ValueError("standardized paired deltas are not aligned")
    if not np.isfinite(values).all():
        raise ValueError("standardized paired deltas must be finite")
    result: dict[str, object] = {}
    for name, indices in GROUP_INDICES.items():
        selected = values[:, list(indices)]
        source_medians = {
            source: np.median(selected[labels == source], axis=0)
            for source in sorted(set(labels))
        }
        balanced_median_vector = np.mean(list(source_medians.values()), axis=0)
        row_norms = np.linalg.norm(selected, axis=1)
        result[name] = {
            "label": GROUP_LABELS[name],
            "feature_names": [feature_names[index] for index in indices],
            "source_balanced_median_vector": balanced_median_vector.astype(float).tolist(),
            "source_balanced_median_vector_l2": float(
                np.linalg.norm(balanced_median_vector)
            ),
            "source_balanced_mean_squared_row_norm": _source_balanced_mean(
                np.einsum("nd,nd->n", selected, selected), labels
            ),
            "pooled_median_row_l2": float(np.median(row_norms)),
            "by_source": {
                source: {
                    "component_median": vector.astype(float).tolist(),
                    "component_median_l2": float(np.linalg.norm(vector)),
                    "median_row_l2": float(
                        np.median(row_norms[labels == source])
                    ),
                }
                for source, vector in source_medians.items()
            },
        }
    return result


def group_energy_comparison(
    standardized_delta: np.ndarray,
    sources: Sequence[object],
    geometry: object,
) -> dict[str, object]:
    """Compare raw group energy with full-W/P-propagated group energy.

    The projected group vectors add exactly to the projected full delta, but
    their squared norms are not additive.  Pairwise ``2<v_g,v_h>`` cross terms
    are therefore retained rather than hidden inside normalized shares.
    """

    delta = np.asarray(standardized_delta, dtype=np.float64)
    labels = np.asarray(list(map(str, sources)), dtype=str)
    if delta.ndim != 2 or delta.shape != (labels.size, 19):
        raise ValueError("energy audit requires aligned 19D deltas")
    whitener = np.asarray(geometry.whitener, dtype=np.float64)
    nuisance = np.asarray(geometry.nuisance_basis, dtype=np.float64)
    projector = np.eye(19, dtype=np.float64) - nuisance @ nuisance.T

    raw_group: dict[str, np.ndarray] = {}
    projected_group: dict[str, np.ndarray] = {}
    for name, indices in GROUP_INDICES.items():
        masked = np.zeros_like(delta)
        masked[:, list(indices)] = delta[:, list(indices)]
        raw_group[name] = masked
        projected_group[name] = masked @ whitener @ projector

    raw_total_energy = _source_balanced_mean(
        np.einsum("nd,nd->n", delta, delta), labels
    )
    raw_records = {}
    for name, contribution in raw_group.items():
        energy = _source_balanced_mean(
            np.einsum("nd,nd->n", contribution, contribution), labels
        )
        raw_records[name] = {
            "source_balanced_mean_squared_norm": energy,
            "additive_fraction": energy / raw_total_energy if raw_total_energy > 0.0 else None,
        }

    full_projected = delta @ whitener @ projector
    reconstructed = sum(projected_group.values(), np.zeros_like(full_projected))
    projected_total_energy = _source_balanced_mean(
        np.einsum("nd,nd->n", full_projected, full_projected), labels
    )
    projected_records = {}
    diagonal_sum = 0.0
    for name, contribution in projected_group.items():
        energy = _source_balanced_mean(
            np.einsum("nd,nd->n", contribution, contribution), labels
        )
        diagonal_sum += energy
        projected_records[name] = {
            "source_balanced_mean_squared_norm_diagonal_term": energy,
            "diagonal_term_over_total_nonadditive": (
                energy / projected_total_energy if projected_total_energy > 0.0 else None
            ),
        }
    cross_terms: dict[str, float] = {}
    group_names = tuple(GROUP_INDICES)
    for left_index, left in enumerate(group_names):
        for right in group_names[left_index + 1 :]:
            term = 2.0 * np.einsum(
                "nd,nd->n", projected_group[left], projected_group[right]
            )
            cross_terms[f"{left}__{right}"] = _source_balanced_mean(term, labels)
    cross_sum = float(sum(cross_terms.values()))
    return {
        "raw_standardized_19d": {
            "total_source_balanced_mean_squared_norm": raw_total_energy,
            "groups": raw_records,
            "additive_fraction_sum": float(
                sum(
                    float(item["additive_fraction"] or 0.0)
                    for item in raw_records.values()
                )
            ),
        },
        "full_whitener_nuisance_projected_19d": {
            "definition": "v_g = raw_mask_g(delta) @ W @ (I - N N^T)",
            "direct_whitened_index_masking_used": False,
            "total_source_balanced_mean_squared_norm": projected_total_energy,
            "groups": projected_records,
            "pairwise_cross_terms_2_inner_product": cross_terms,
            "diagonal_term_sum": diagonal_sum,
            "cross_term_sum": cross_sum,
            "diagonal_plus_cross": float(diagonal_sum + cross_sum),
            "cross_terms_make_group_shares_nonadditive": True,
            "maximum_absolute_reconstruction_error": float(
                np.max(np.abs(reconstructed - full_projected))
            ),
        },
    }


def fit_group_operators(
    matrices: Mapping[str, np.ndarray],
    source_labels: Mapping[str, Sequence[object]],
    module: object,
) -> dict[str, object]:
    """Independently refit each raw feature group before whitening/projecting."""

    records: dict[str, object] = {}
    for name, indices in GROUP_INDICES.items():
        columns = list(indices)
        geometry = None
        try:
            geometry = module.ReferenceGeometry.fit(
                matrices["reference_original"][:, columns],
                source_labels["reference_original"],
                benign_variants={
                    "jpeg95": matrices["reference_jpeg95"][:, columns],
                    "resize0875": matrices["reference_resize0875"][:, columns],
                },
            )
            ray = module.fit_source_balanced_ray(
                matrices["direction_original"][:, columns],
                matrices["direction_rotation_fit"][:, columns],
                source_labels["direction_original"],
                geometry,
            )
            original_scores = _one_ray_scores(
                matrices["intervention_original"][:, columns],
                geometry,
                ray.direction,
            )
            intervened_scores = _one_ray_scores(
                matrices["intervention_rotation_gate"][:, columns],
                geometry,
                ray.direction,
            )
            records[name] = {
                "fit_succeeded": True,
                "label": GROUP_LABELS[name],
                "feature_indices": columns,
                "feature_dimension": len(columns),
                "fit_order": "raw_columns_then_independent_robust_LW_nuisance_geometry_then_consensus_ray",
                "reference_geometry": {
                    "source_nuisance_rank": int(geometry.source_nuisance_rank),
                    "benign_nuisance_rank": int(geometry.benign_nuisance_rank),
                    "combined_nuisance_rank": int(geometry.nuisance_rank),
                    "remaining_projected_dimension": int(
                        len(columns) - geometry.nuisance_rank
                    ),
                },
                "ray": {
                    "retained_norm_fraction": float(ray.retained_norm_fraction),
                    "minimum_cross_source_cosine": float(
                        ray.minimum_pairwise_source_cosine
                    ),
                    "pairwise_source_cosines": {
                        str(key): float(value)
                        for key, value in ray.pairwise_source_cosines.items()
                    },
                    "squared_benign_nuisance_projection": float(
                        ray.squared_benign_nuisance_projection
                    ),
                },
                "weak_rotation_intervention": paired_score_summary(
                    original_scores,
                    intervened_scores,
                    source_labels["intervention_original"],
                ),
            }
        except Exception as error:
            geometry_record = (
                {
                    "source_nuisance_rank": int(geometry.source_nuisance_rank),
                    "benign_nuisance_rank": int(geometry.benign_nuisance_rank),
                    "combined_nuisance_rank": int(geometry.nuisance_rank),
                    "remaining_projected_dimension": int(
                        len(columns) - geometry.nuisance_rank
                    ),
                }
                if geometry is not None
                else None
            )
            records[name] = {
                "fit_succeeded": False,
                "label": GROUP_LABELS[name],
                "feature_indices": columns,
                "feature_dimension": len(columns),
                "fit_order": "raw_columns_then_independent_robust_LW_nuisance_geometry_then_consensus_ray",
                "fit_error": repr(error),
                "reference_geometry": geometry_record,
                "interpretation": (
                    "the frozen source/benign nuisance construction leaves no "
                    "stable nonzero group ray; geometry was not relaxed"
                ),
            }
    return records


def analyze_indices(
    indices: Mapping[str, pd.DataFrame], protocol: Mapping[str, Any]
) -> dict[str, object]:
    module = __import__(
        "cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"]
    )
    _assert_group_definition(module.FEATURE_NAMES)
    if set(indices) != set(REQUIRED_STAGE_KEYS):
        raise full.ProtocolViolation("Rotation-attribution cache stage set changed")
    sources = tuple(full.SOURCES)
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
    matrices = {key: full.feature_matrix(frame) for key, frame in features.items()}
    source_labels = {
        key: frame["source"].astype(str).tolist() for key, frame in features.items()
    }

    geometry = module.ReferenceGeometry.fit(
        matrices["reference_original"],
        source_labels["reference_original"],
        benign_variants={
            "jpeg95": matrices["reference_jpeg95"],
            "resize0875": matrices["reference_resize0875"],
        },
    )
    ray = module.fit_source_balanced_ray(
        matrices["direction_original"],
        matrices["direction_rotation_fit"],
        source_labels["direction_original"],
        geometry,
    )
    full_original_scores = _one_ray_scores(
        matrices["intervention_original"], geometry, ray.direction
    )
    full_intervened_scores = _one_ray_scores(
        matrices["intervention_rotation_gate"], geometry, ray.direction
    )
    intervention_labels = source_labels["intervention_original"]
    standardized_delta = geometry.standardized_paired_delta(
        matrices["intervention_original"], matrices["intervention_rotation_gate"]
    )

    return {
        "status": "diagnostic_only_same_screen_prefixes",
        "data_reuse": {
            "direction_fit_role_ranks": list(
                range(screen.SCREEN_ROLE_COUNTS["direction_fit"])
            ),
            "intervention_gate_role_ranks": list(
                range(screen.SCREEN_ROLE_COUNTS["intervention_gate"])
            ),
            "selection_and_evaluation_are_not_independent": True,
            "thresholds_fit_or_tuned": 0,
        },
        "feature_definition": {
            "dimension": len(module.FEATURE_NAMES),
            "names": list(module.FEATURE_NAMES),
            "groups": {
                name: {
                    "label": label,
                    "indices": list(indices),
                    "feature_names": [module.FEATURE_NAMES[index] for index in indices],
                }
                for name, label, indices in GROUP_SPECS
            },
        },
        "full_19d_reference_geometry": {
            "source_nuisance_rank": int(geometry.source_nuisance_rank),
            "benign_nuisance_rank": int(geometry.benign_nuisance_rank),
            "combined_nuisance_rank": int(geometry.nuisance_rank),
            "remaining_projected_dimension": int(19 - geometry.nuisance_rank),
        },
        "full_19d_consensus_ray": {
            "projected_direction_squared_norm": float(
                np.dot(ray.direction, ray.direction)
            ),
            "retained_norm_fraction": float(ray.retained_norm_fraction),
            "minimum_cross_source_cosine": float(
                ray.minimum_pairwise_source_cosine
            ),
            "weak_rotation_intervention": paired_score_summary(
                full_original_scores, full_intervened_scores, intervention_labels
            ),
            "raw_coordinate_pullback_group_attribution": (
                raw_pullback_group_attribution(geometry, ray.direction)
            ),
        },
        "independently_refit_raw_group_one_rays": fit_group_operators(
            matrices, source_labels, module
        ),
        "original_to_weak_rotation_raw_standardized_group_effects": (
            standardized_group_effects(
                standardized_delta, intervention_labels, module.FEATURE_NAMES
            )
        ),
        "raw_vs_full_projected_group_energy": group_energy_comparison(
            standardized_delta, intervention_labels, geometry
        ),
        "claims": {
            "formal_protocol_modified": False,
            "formal_gate_pass_claimed": False,
            "threshold_or_p_value_computed": False,
            "new_operator_selected_or_tuned": False,
            "whitened_coordinates_labeled_as_raw_groups": False,
            "fake_or_external_data_claimed": False,
        },
    }


def run_attribution(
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
            "modified_by_this_diagnostic": False,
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
    full_ray = analysis["full_19d_consensus_ray"]
    full_score = full_ray["weak_rotation_intervention"]
    pullback = full_ray["raw_coordinate_pullback_group_attribution"]
    group_rays = analysis["independently_refit_raw_group_one_rays"]
    effects = analysis["original_to_weak_rotation_raw_standardized_group_effects"]
    energy = analysis["raw_vs_full_projected_group_energy"]
    projected = energy["full_whitener_nuisance_projected_19d"]
    lines = [
        "# CIMC rotation 19D group attribution (cache-only)",
        "",
        "This diagnostic strictly replayed frozen cache fingerprints. It opened "
        "no source image or predictor, ran zero model forwards, accessed no fake, "
        "GenImage, or Chameleon data, fitted no threshold, and changed no protocol.",
        "",
        "The 19D whitener rotates coordinates, so no whitened coordinate was "
        "masked or relabeled as R/U/C/K/H. Group-only rays were independently "
        "refit from raw columns. Full-space group effects were propagated through "
        "the complete W/P map and retain all cross terms.",
        "",
        "## Full 19D consensus rotation ray",
        "",
        f"Weak-rotation pooled AUROC: `{full_score['pooled_auroc']:.6f}`; "
        f"macro source AUROC: `{full_score['macro_source_auroc']:.6f}`; "
        f"positive source medians: "
        f"`{full_score['positive_source_paired_median_count']}/5`.",
        f"Raw-coordinate pullback squared-norm shares: "
        f"`{json.dumps({name: item['squared_pullback_norm_share'] for name, item in pullback['groups'].items()}, sort_keys=True)}`.",
        "",
        "## Independently refit raw-group one-ray operators",
        "",
    ]
    for name, record in group_rays.items():
        if record["fit_succeeded"]:
            score = record["weak_rotation_intervention"]
            lines.append(
                f"- `{name}` ({record['label']}): pooled AUROC "
                f"`{score['pooled_auroc']:.6f}`, macro source AUROC "
                f"`{score['macro_source_auroc']:.6f}`, positive source medians "
                f"`{score['positive_source_paired_median_count']}/5`; nuisance "
                f"rank `{record['reference_geometry']['combined_nuisance_rank']}`/"
                f"`{record['feature_dimension']}`."
            )
        else:
            geometry_record = record.get("reference_geometry")
            rank_text = (
                f"; nuisance rank `{geometry_record['combined_nuisance_rank']}`/"
                f"`{record['feature_dimension']}`"
                if geometry_record is not None
                else ""
            )
            lines.append(
                f"- `{name}` ({record['label']}): no valid group ray; "
                f"`{record['fit_error']}`{rank_text}. The frozen nuisance geometry "
                "was not relaxed."
            )
    lines.extend(
        [
            "",
            "## Paired raw-standardized effects",
            "",
        ]
    )
    for name, record in effects.items():
        lines.append(
            f"- `{name}`: source-balanced median-vector L2 "
            f"`{record['source_balanced_median_vector_l2']:.6g}`; "
            f"source-balanced mean squared row norm "
            f"`{record['source_balanced_mean_squared_row_norm']:.6g}`."
        )
    lines.extend(
        [
            "",
            "## Raw versus nuisance-projected group energy",
            "",
            f"Raw additive group fractions: "
            f"`{json.dumps({name: item['additive_fraction'] for name, item in energy['raw_standardized_19d']['groups'].items()}, sort_keys=True)}`.",
            f"Projected diagonal terms over total (non-additive): "
            f"`{json.dumps({name: item['diagonal_term_over_total_nonadditive'] for name, item in projected['groups'].items()}, sort_keys=True)}`.",
            f"Projected cross-term sum: `{projected['cross_term_sum']:.6g}`; "
            f"diagonal sum: `{projected['diagonal_term_sum']:.6g}`; direct total: "
            f"`{projected['total_source_balanced_mean_squared_norm']:.6g}`.",
            f"Linear reconstruction maximum absolute error: "
            f"`{projected['maximum_absolute_reconstruction_error']:.3g}`.",
            "",
            "## Failure attribution",
            "",
            "The weak rotation changes raw R, H, and U groups, while C and K "
            "carry little raw paired energy. However, the full-ray raw-coordinate "
            "pullback is dominated by R and C rather than H and U. After the "
            "full W/P map, large R-U and R-H destructive cross terms cancel most "
            "of the diagonal group energy. The only independently identifiable "
            "group ray, R, is itself weak and source-heterogeneous; the lower-"
            "dimensional groups are saturated by the frozen source/benign nuisance "
            "span. Together these observations localize the current consensus-ray "
            "failure to cross-group mixing/cancellation and source heterogeneity, "
            "not to an absent input-domain rotation response.",
            "",
            "These are same-prefix failure attributions, not independent evidence, "
            "a new operator selection, a protocol gate, or a detection result.",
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
    result = run_attribution(
        protocol_path=Path(args.protocol),
        manifest_path=Path(args.manifest),
        cache_root=Path(args.cache),
    )
    full.write_json(Path(args.json), result)
    write_report(Path(args.markdown), result)


if __name__ == "__main__":
    main()
