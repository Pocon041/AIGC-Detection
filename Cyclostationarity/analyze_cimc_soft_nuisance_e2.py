"""Frozen cache-only CIMC soft-nuisance E2 decision experiment.

This executable implements ``CIMC_SOFT_NUISANCE_E2_DECISION.md`` without
changing the formal CIMC-D0-v1.1 implementation.  It can only rebuild and
strictly load existing raw-cache fingerprints.  It has no source-image,
predictor, forward-pass, fake, GenImage-evaluation, or Chameleon surface.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

import analyze_cimc_mechanism_screen_failure_v1_1 as cache_replay
import analyze_cimc_rotation_group_attribution_v1_1 as attribution
import run_realonly_cimc_d0_v1_1 as full
import run_realonly_cimc_mechanism_screen_v1_1 as screen


FloatArray = NDArray[np.float64]
PROJECT_ROOT = Path(__file__).resolve().parent
DECISION_PATH = PROJECT_ROOT / "CIMC_SOFT_NUISANCE_E2_DECISION.md"
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "realonly_cimc_mechanism_screen_v1_1"
    / "mechanism_screen_real_manifest.csv"
)
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_cimc_soft_nuisance_e2"
DEFAULT_JSON = DEFAULT_OUTPUT / "metrics.json"
DEFAULT_REPORT = DEFAULT_OUTPUT / "report.md"
MODE = "cache_only_cimc_soft_nuisance_e2"

EIGENVALUE_FLOOR = 1e-8
MAD_FLOOR = 1e-8
MAD_CONSISTENCY = 1.4826
ROBUST_CLIP = (-8.0, 8.0)
HARD_CONSENSUS_AUC = 0.6825
CANDIDATE_ORDER = ("full_total", "semantic_block", "diagonal_total")
LOW_FREEDOM_PREFERENCE = {
    "full_total": 0,
    "semantic_block": 1,
    "diagonal_total": 2,
}
SEMANTIC_BLOCKS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("R", tuple(range(0, 9))),
    ("U", tuple(range(9, 12))),
    ("C", tuple(range(12, 15))),
    ("K", tuple(range(15, 17))),
    ("H", tuple(range(17, 19))),
)

_STAGE_BY_KEY = {stage.key: stage for stage in screen.EXTRACTION_PLAN}
REQUIRED_STAGE_KEYS = (
    "scale_original",
    "predictor_original",
    "reference_original",
    "reference_jpeg95",
    "reference_resize0875",
    "direction_original",
    "direction_rotation_fit",
    "intervention_original",
    "intervention_rotation_gate",
)
if set(REQUIRED_STAGE_KEYS) - set(_STAGE_BY_KEY):  # pragma: no cover
    raise RuntimeError("The frozen mechanism-screen cache plan changed")
REQUIRED_STAGES = tuple(_STAGE_BY_KEY[key] for key in REQUIRED_STAGE_KEYS)


@dataclass(frozen=True)
class RobustTotalGeometry:
    center: FloatArray
    scale: FloatArray
    total_covariance: FloatArray
    total_covariance_eigenvalues: FloatArray
    ledoit_wolf_shrinkage: float
    source_order: tuple[str, ...]
    source_counts: Mapping[str, int]

    def standardize(self, values: np.ndarray) -> FloatArray:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != 19:
            raise ValueError("E2 requires a two-dimensional 19D feature matrix")
        result = np.clip(
            (matrix - self.center[None, :]) / self.scale[None, :],
            ROBUST_CLIP[0],
            ROBUST_CLIP[1],
        )
        if not np.isfinite(result).all():
            raise ValueError("Robust-standardized E2 features became nonfinite")
        return result


@dataclass(frozen=True)
class CandidateFit:
    name: str
    covariance: FloatArray
    raw_eigenvalues: FloatArray
    floored_eigenvalues: FloatArray
    weight: FloatArray
    covariance_freedom: int


@dataclass(frozen=True)
class SoftOperatorFit:
    geometry: RobustTotalGeometry
    direction: FloatArray
    source_unit_directions: Mapping[str, FloatArray]
    candidates: Mapping[str, CandidateFit]
    candidate_metrics: Mapping[str, Mapping[str, object]]
    selected_name: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _unit(values: np.ndarray, label: str) -> FloatArray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-14:
        raise ValueError(f"{label} is zero or nonfinite")
    return vector / norm


def _feature_matrix(frame: pd.DataFrame) -> FloatArray:
    matrix = full.feature_matrix(frame)
    if matrix.shape[1] != 19 or not np.isfinite(matrix).all():
        raise full.ProtocolViolation("E2 did not receive finite 19D raw features")
    return matrix


def _subset(frame: pd.DataFrame, sources: Sequence[str]) -> pd.DataFrame:
    selected = frame.loc[
        frame["source"].astype(str).isin(tuple(map(str, sources)))
    ].copy()
    if selected.empty:
        raise ValueError("E2 source subset is empty")
    return selected.reset_index(drop=True)


def _assert_source_balanced(labels: Sequence[object]) -> tuple[tuple[str, ...], dict[str, int]]:
    source_array = np.asarray(list(map(str, labels)), dtype=str)
    order = tuple(sorted(set(source_array)))
    counts = {source: int(np.sum(source_array == source)) for source in order}
    if len(order) < 2 or len(set(counts.values())) != 1:
        raise full.ProtocolViolation(
            f"E2 fit rows must be source balanced across at least two sources: {counts}"
        )
    return order, counts


def fit_robust_total_geometry(
    scale_features: np.ndarray, sources: Sequence[object]
) -> RobustTotalGeometry:
    matrix = np.asarray(scale_features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 19 or not np.isfinite(matrix).all():
        raise ValueError("scale_original must contain finite 19D features")
    order, counts = _assert_source_balanced(sources)
    center = np.median(matrix, axis=0)
    mad = np.median(np.abs(matrix - center[None, :]), axis=0)
    scale = np.maximum(MAD_CONSISTENCY * mad, MAD_FLOOR)
    standardized = np.clip(
        (matrix - center[None, :]) / scale[None, :],
        ROBUST_CLIP[0],
        ROBUST_CLIP[1],
    )
    estimator = LedoitWolf(assume_centered=False).fit(standardized)
    covariance = np.asarray(estimator.covariance_, dtype=np.float64)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if (
        np.any(scale <= 0.0)
        or not np.isfinite(covariance).all()
        or not np.isfinite(eigenvalues).all()
    ):
        raise ValueError("E2 robust scale or total covariance is invalid")
    return RobustTotalGeometry(
        center=np.asarray(center, dtype=np.float64),
        scale=np.asarray(scale, dtype=np.float64),
        total_covariance=covariance,
        total_covariance_eigenvalues=np.asarray(eigenvalues, dtype=np.float64),
        ledoit_wolf_shrinkage=float(estimator.shrinkage_),
        source_order=order,
        source_counts=counts,
    )


def fit_source_unit_balanced_direction(
    original: np.ndarray,
    rotated: np.ndarray,
    sources: Sequence[object],
    geometry: RobustTotalGeometry,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    left = geometry.standardize(original)
    right = geometry.standardize(rotated)
    if left.shape != right.shape:
        raise ValueError("direction_original and direction_rotation_fit must align")
    labels = np.asarray(list(map(str, sources)), dtype=str)
    if labels.shape != (left.shape[0],):
        raise ValueError("Direction sources do not align with paired features")
    order, _ = _assert_source_balanced(labels)
    delta = right - left
    units = {
        source: _unit(
            np.median(delta[labels == source], axis=0),
            f"rotation median direction for {source}",
        )
        for source in order
    }
    direction = np.mean(np.stack([units[source] for source in order]), axis=0)
    if not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-14:
        raise ValueError("Source-unit-balanced E2 direction is invalid")
    return np.asarray(direction, dtype=np.float64), units


def _semantic_block_covariance(covariance: np.ndarray) -> FloatArray:
    source = np.asarray(covariance, dtype=np.float64)
    result = np.zeros_like(source)
    for _, indices in SEMANTIC_BLOCKS:
        selected = np.asarray(indices, dtype=int)
        result[np.ix_(selected, selected)] = source[np.ix_(selected, selected)]
    return 0.5 * (result + result.T)


def _candidate_covariance(
    name: str, total_covariance: np.ndarray
) -> tuple[FloatArray, int]:
    total = np.asarray(total_covariance, dtype=np.float64)
    if total.shape != (19, 19):
        raise ValueError("Total covariance must have shape (19, 19)")
    if name == "full_total":
        return 0.5 * (total + total.T), 19 * 20 // 2
    if name == "semantic_block":
        freedom = sum(len(indices) * (len(indices) + 1) // 2 for _, indices in SEMANTIC_BLOCKS)
        return _semantic_block_covariance(total), freedom
    if name == "diagonal_total":
        return np.diag(np.diag(total)), 19
    raise ValueError(f"Unknown frozen E2 candidate: {name}")


def fit_candidate(
    name: str, total_covariance: np.ndarray, direction: np.ndarray
) -> CandidateFit:
    covariance, freedom = _candidate_covariance(name, total_covariance)
    covariance = np.asarray(0.5 * (covariance + covariance.T), dtype=np.float64)
    raw_eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    floored = np.maximum(raw_eigenvalues, EIGENVALUE_FLOOR)
    inverse = (eigenvectors * (1.0 / floored)[None, :]) @ eigenvectors.T
    weight = _unit(inverse @ np.asarray(direction, dtype=np.float64), f"{name} weight")
    if (
        not np.isfinite(covariance).all()
        or not np.isfinite(raw_eigenvalues).all()
        or not np.isfinite(floored).all()
        or float(np.min(floored)) < EIGENVALUE_FLOOR
    ):
        raise ValueError(f"{name} covariance flooring failed")
    return CandidateFit(
        name=name,
        covariance=covariance,
        raw_eigenvalues=np.asarray(raw_eigenvalues, dtype=np.float64),
        floored_eigenvalues=np.asarray(floored, dtype=np.float64),
        weight=weight,
        covariance_freedom=int(freedom),
    )


def score_matrix(
    features: np.ndarray, geometry: RobustTotalGeometry, candidate: CandidateFit
) -> FloatArray:
    scores = geometry.standardize(features) @ candidate.weight
    if not np.isfinite(scores).all():
        raise ValueError(f"{candidate.name} scores became nonfinite")
    return np.asarray(scores, dtype=np.float64)


def candidate_intervention_metrics(
    original_scores: np.ndarray,
    rotated_scores: np.ndarray,
    sources: Sequence[object],
) -> dict[str, object]:
    summary = attribution.paired_score_summary(original_scores, rotated_scores, sources)
    by_source = summary["by_source"]
    summary["minimum_source_auroc"] = float(
        min(float(item["auroc"]) for item in by_source.values())
    )
    summary["every_source_paired_median_strictly_positive"] = bool(
        all(float(item["paired_median_score_change"]) > 0.0 for item in by_source.values())
    )
    return summary


def select_candidate(candidate_metrics: Mapping[str, Mapping[str, object]]) -> str:
    if set(candidate_metrics) != set(CANDIDATE_ORDER):
        raise full.ProtocolViolation("E2 candidate set changed")
    return max(
        CANDIDATE_ORDER,
        key=lambda name: (
            float(candidate_metrics[name]["minimum_source_auroc"]),
            float(candidate_metrics[name]["pooled_auroc"]),
            LOW_FREEDOM_PREFERENCE[name],
        ),
    )


def fit_soft_operator(
    frames: Mapping[str, pd.DataFrame], fit_sources: Sequence[str]
) -> SoftOperatorFit:
    required = {
        "scale_original",
        "direction_original",
        "direction_rotation_fit",
        "intervention_original",
        "intervention_rotation_gate",
    }
    if required - set(frames):
        raise full.ProtocolViolation("E2 feature frames are incomplete")
    scale = _subset(frames["scale_original"], fit_sources)
    direction_original = _subset(frames["direction_original"], fit_sources)
    direction_rotation = _subset(frames["direction_rotation_fit"], fit_sources)
    intervention_original = _subset(frames["intervention_original"], fit_sources)
    intervention_rotation = _subset(frames["intervention_rotation_gate"], fit_sources)
    attribution._assert_paired(direction_original, direction_rotation)
    attribution._assert_paired(intervention_original, intervention_rotation)

    geometry = fit_robust_total_geometry(
        _feature_matrix(scale), scale["source"].astype(str).tolist()
    )
    direction, source_units = fit_source_unit_balanced_direction(
        _feature_matrix(direction_original),
        _feature_matrix(direction_rotation),
        direction_original["source"].astype(str).tolist(),
        geometry,
    )
    candidates = {
        name: fit_candidate(name, geometry.total_covariance, direction)
        for name in CANDIDATE_ORDER
    }
    candidate_metrics: dict[str, Mapping[str, object]] = {}
    left_matrix = _feature_matrix(intervention_original)
    right_matrix = _feature_matrix(intervention_rotation)
    labels = intervention_original["source"].astype(str).tolist()
    for name, candidate in candidates.items():
        candidate_metrics[name] = candidate_intervention_metrics(
            score_matrix(left_matrix, geometry, candidate),
            score_matrix(right_matrix, geometry, candidate),
            labels,
        )
    selected_name = select_candidate(candidate_metrics)
    return SoftOperatorFit(
        geometry=geometry,
        direction=direction,
        source_unit_directions=source_units,
        candidates=candidates,
        candidate_metrics=candidate_metrics,
        selected_name=selected_name,
    )


def _operator_snapshot(operator: SoftOperatorFit) -> dict[str, object]:
    return {
        "fit_sources": list(operator.geometry.source_order),
        "robust_standardization": {
            "center": operator.geometry.center.astype(float).tolist(),
            "scale": operator.geometry.scale.astype(float).tolist(),
            "mad_consistency": MAD_CONSISTENCY,
            "mad_floor": MAD_FLOOR,
            "clip": list(ROBUST_CLIP),
        },
        "total_real_covariance": {
            "definition": "source-balanced pooled robust-standardized scale_original LedoitWolf covariance",
            "matrix": operator.geometry.total_covariance.astype(float).tolist(),
            "eigenvalues": operator.geometry.total_covariance_eigenvalues.astype(float).tolist(),
            "ledoit_wolf_shrinkage": operator.geometry.ledoit_wolf_shrinkage,
            "source_counts": dict(operator.geometry.source_counts),
        },
        "source_unit_balanced_rotation_direction": {
            "direction_before_matched_filter": operator.direction.astype(float).tolist(),
            "direction_l2": float(np.linalg.norm(operator.direction)),
            "source_unit_directions": {
                source: vector.astype(float).tolist()
                for source, vector in operator.source_unit_directions.items()
            },
        },
        "candidate_selection_rule": (
            "maximum minimum-source AUROC, then pooled AUROC, then "
            "diagonal_total > semantic_block > full_total"
        ),
        "selected_candidate": operator.selected_name,
        "candidates": {
            name: {
                "covariance_freedom": candidate.covariance_freedom,
                "covariance_matrix": candidate.covariance.astype(float).tolist(),
                "raw_eigenvalues": candidate.raw_eigenvalues.astype(float).tolist(),
                "floored_eigenvalues": candidate.floored_eigenvalues.astype(float).tolist(),
                "eigenvalue_floor": EIGENVALUE_FLOOR,
                "weight": candidate.weight.astype(float).tolist(),
                "weight_l2": float(np.linalg.norm(candidate.weight)),
                "discovery_intervention": dict(operator.candidate_metrics[name]),
            }
            for name, candidate in operator.candidates.items()
        },
    }


def _score_frame(frame: pd.DataFrame, operator: SoftOperatorFit) -> FloatArray:
    return score_matrix(
        _feature_matrix(frame),
        operator.geometry,
        operator.candidates[operator.selected_name],
    )


def _fpr(scores: np.ndarray, sources: Sequence[object], threshold: float) -> dict[str, object]:
    module = __import__("cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"])
    return module.fixed_threshold_fpr(scores, sources, float(threshold))


def _threshold(
    frame: pd.DataFrame, operator: SoftOperatorFit, fit_sources: Sequence[str]
) -> tuple[float, dict[str, float]]:
    module = __import__("cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"])
    selected = _subset(frame, fit_sources)
    return module.worst_source_threshold(
        _score_frame(selected, operator),
        selected["source"].astype(str).tolist(),
        0.95,
    )


def _affine_snapshot(calibrator: object) -> dict[str, object]:
    return {
        "source_order": list(calibrator.source_order),
        "center": np.asarray(calibrator.center, dtype=float).tolist(),
        "scale": np.asarray(calibrator.scale, dtype=float).tolist(),
        "all_finite_positive_scale": bool(
            np.isfinite(calibrator.center).all()
            and np.isfinite(calibrator.scale).all()
            and np.all(np.asarray(calibrator.scale) > 0.0)
        ),
    }


def fit_affine_views(
    scale_index: pd.DataFrame,
) -> tuple[dict[str, object], dict[str, object]]:
    """Fit global and five 4-source calibrators from one strict cache pass."""

    module = __import__("cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"])
    source_first: dict[str, list[FloatArray]] = {source: [] for source in full.SOURCES}
    source_second: dict[str, list[FloatArray]] = {source: [] for source in full.SOURCES}
    loads = 0
    for row in scale_index.to_dict("records"):
        artifact = full.load_raw_artifact(
            Path(str(row["artifact_path"])), str(row["artifact_fingerprint"])
        )
        q = np.asarray(artifact["q"], dtype=np.float64)
        source = str(row["source"])
        source_first[source].append(np.mean(q, axis=(1, 2)))
        source_second[source].append(np.mean(q * q, axis=(1, 2)))
        loads += 1
    first = {source: np.mean(np.stack(values), axis=0) for source, values in source_first.items()}
    second = {source: np.mean(np.stack(source_second[source]), axis=0) for source in full.SOURCES}

    def build(sources: Sequence[str]) -> object:
        order = tuple(sorted(map(str, sources)))
        center = np.mean(np.stack([first[source] for source in order]), axis=0)
        second_about_center = np.stack(
            [second[source] - 2.0 * center * first[source] + center * center for source in order]
        )
        scale = np.maximum(
            np.sqrt(np.maximum(np.mean(second_about_center, axis=0), 0.0)),
            module.CALIBRATION_FLOOR,
        )
        return module.ResidualScaleCalibrator(
            center=center, scale=scale, source_order=order, floor=module.CALIBRATION_FLOOR
        )

    calibrators: dict[str, object] = {"global": build(full.SOURCES)}
    for heldout in full.SOURCES:
        training = tuple(source for source in full.SOURCES if source != heldout)
        calibrators[f"loso_holdout__{heldout}"] = build(training)
    return calibrators, {
        "strict_artifact_load_count": loads,
        "method": "one cache pass of scale_original; exact per-source first/second moments",
        "views": {name: _affine_snapshot(value) for name, value in calibrators.items()},
    }


def extract_feature_views(
    indices: Mapping[str, pd.DataFrame], calibrators: Mapping[str, object]
) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, object]]:
    """Compute all global/LOSO feature views with one strict pass per artifact."""

    module = __import__("cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"])
    attribution._assert_group_definition(module.FEATURE_NAMES)
    if set(indices) != set(REQUIRED_STAGE_KEYS):
        raise full.ProtocolViolation("E2 raw-cache stage set changed")
    rows: dict[str, dict[str, list[dict[str, object]]]] = {
        view: {stage: [] for stage in REQUIRED_STAGE_KEYS} for view in calibrators
    }
    loads = 0
    feature_evaluations = 0
    for stage in REQUIRED_STAGE_KEYS:
        for record in indices[stage].to_dict("records"):
            artifact = full.load_raw_artifact(
                Path(str(record["artifact_path"])), str(record["artifact_fingerprint"])
            )
            q = np.asarray(artifact["q"], dtype=np.float64)
            predicted_scale = np.asarray(artifact["scale"], dtype=np.float64)
            loads += 1
            for view, calibrator in calibrators.items():
                z = calibrator.transform(q)
                corrected_scale = calibrator.scale[:, None, None] * predicted_scale
                feature = module.extract_cimc_features(z, corrected_scale)
                row = {
                    "source": str(record["source"]),
                    "role": str(record["role"]),
                    "variant": str(record["variant"]),
                    "content_sha256": str(record["content_sha256"]),
                }
                row.update(
                    {
                        name: float(value)
                        for name, value in zip(module.FEATURE_NAMES, feature)
                    }
                )
                rows[view][stage].append(row)
                feature_evaluations += 1
    frames = {
        view: {stage: pd.DataFrame(values) for stage, values in stages.items()}
        for view, stages in rows.items()
    }
    for view in frames.values():
        for frame in view.values():
            _feature_matrix(frame)
    return frames, {
        "strict_artifact_load_count": loads,
        "feature_evaluation_count": feature_evaluations,
        "view_names": list(calibrators),
        "all_feature_rows_finite": True,
    }


def evaluate_global(
    frames: Mapping[str, pd.DataFrame]
) -> tuple[SoftOperatorFit, dict[str, object], dict[str, np.ndarray]]:
    operator = fit_soft_operator(frames, full.SOURCES)
    threshold, per_source_thresholds = _threshold(
        frames["predictor_original"], operator, full.SOURCES
    )
    score_arrays = {
        key: _score_frame(frames[key], operator)
        for key in (
            "predictor_original",
            "reference_original",
            "reference_jpeg95",
            "reference_resize0875",
        )
    }
    evaluations = {
        key: _fpr(
            score_arrays[key],
            frames[key]["source"].astype(str).tolist(),
            threshold,
        )
        for key in (
            "reference_original",
            "reference_jpeg95",
            "reference_resize0875",
        )
    }
    selected_metrics = dict(operator.candidate_metrics[operator.selected_name])
    result = {
        "operator": _operator_snapshot(operator),
        "selected_discovery_metrics": selected_metrics,
        "hard_projected_consensus_comparator": {
            "fixed_pooled_auroc": HARD_CONSENSUS_AUC,
            "selectable": False,
            "selected_improvement": float(
                selected_metrics["pooled_auroc"] - HARD_CONSENSUS_AUC
            ),
        },
        "threshold": {
            "rule": "maximum per-source method=higher 95% quantile on predictor_original",
            "value": threshold,
            "per_source_higher95": per_source_thresholds,
            "comparison": "score > threshold",
        },
        "real_and_benign_fpr": evaluations,
    }
    return operator, result, score_arrays


def evaluate_complete_loso(
    feature_views: Mapping[str, Mapping[str, pd.DataFrame]],
    calibrators: Mapping[str, object],
) -> dict[str, object]:
    folds: dict[str, object] = {}
    for heldout in full.SOURCES:
        view_name = f"loso_holdout__{heldout}"
        frames = feature_views[view_name]
        training = tuple(source for source in full.SOURCES if source != heldout)
        operator = fit_soft_operator(frames, training)
        threshold, per_source_thresholds = _threshold(
            frames["predictor_original"], operator, training
        )
        heldout_reference = _subset(frames["reference_original"], (heldout,))
        heldout_reference_scores = _score_frame(heldout_reference, operator)
        heldout_reference_fpr = _fpr(
            heldout_reference_scores,
            heldout_reference["source"].astype(str).tolist(),
            threshold,
        )

        heldout_original = _subset(frames["intervention_original"], (heldout,))
        heldout_rotation = _subset(frames["intervention_rotation_gate"], (heldout,))
        attribution._assert_paired(heldout_original, heldout_rotation)
        transfer = candidate_intervention_metrics(
            _score_frame(heldout_original, operator),
            _score_frame(heldout_rotation, operator),
            heldout_original["source"].astype(str).tolist(),
        )
        folds[heldout] = {
            "heldout_source": heldout,
            "training_sources": list(training),
            "global_predictor_fixed_but_affine_calibration_refit": True,
            "affine_calibration": _affine_snapshot(calibrators[view_name]),
            "operator": _operator_snapshot(operator),
            "threshold": {
                "value": threshold,
                "per_training_source_higher95": per_source_thresholds,
            },
            "heldout_reference_original": heldout_reference_fpr,
            "heldout_intervention_migration_audit_nonblocking": transfer,
        }
    return {
        "definition": (
            "each fold refits affine calibration, robust statistics, total covariance, "
            "rotation direction, all three candidates, candidate selection, and threshold "
            "using only the other four sources"
        ),
        "candidate_type_reselected_inside_every_fold": True,
        "heldout_intervention_audit_is_nonblocking": True,
        "folds": folds,
        "maximum_heldout_reference_fpr": float(
            max(
                fold["heldout_reference_original"]["source_balanced_overall_fpr"]
                for fold in folds.values()
            )
        ),
    }


def decide_go_no_go(
    global_result: Mapping[str, object], loso: Mapping[str, object], finite: bool
) -> dict[str, object]:
    selected = global_result["selected_discovery_metrics"]
    fprs = global_result["real_and_benign_fpr"]
    reference = fprs["reference_original"]
    jpeg = fprs["reference_jpeg95"]
    resize = fprs["reference_resize0875"]
    improvement = global_result["hard_projected_consensus_comparator"][
        "selected_improvement"
    ]
    reference_by_source_max = max(
        float(item["fpr"]) for item in reference["by_source"].values()
    )
    checks = {
        "weak_rotation_pooled_auroc_at_least_0_80": {
            "value": float(selected["pooled_auroc"]),
            "passed": float(selected["pooled_auroc"]) >= 0.80,
        },
        "every_source_paired_median_strictly_positive": {
            "value": bool(selected["every_source_paired_median_strictly_positive"]),
            "passed": bool(selected["every_source_paired_median_strictly_positive"]),
        },
        "minimum_source_auroc_at_least_0_65": {
            "value": float(selected["minimum_source_auroc"]),
            "passed": float(selected["minimum_source_auroc"]) >= 0.65,
        },
        "improvement_over_hard_consensus_at_least_0_10": {
            "value": float(improvement),
            "passed": float(improvement) >= 0.10,
        },
        "reference_overall_fpr_at_most_0_05": {
            "value": float(reference["source_balanced_overall_fpr"]),
            "passed": float(reference["source_balanced_overall_fpr"]) <= 0.05,
        },
        "reference_every_source_fpr_at_most_0_10": {
            "value": float(reference_by_source_max),
            "passed": float(reference_by_source_max) <= 0.10,
        },
        "every_loso_reference_fpr_at_most_0_10": {
            "value": float(loso["maximum_heldout_reference_fpr"]),
            "passed": float(loso["maximum_heldout_reference_fpr"]) <= 0.10,
        },
        "jpeg95_pooled_fpr_at_most_0_15": {
            "value": float(jpeg["source_balanced_overall_fpr"]),
            "passed": float(jpeg["source_balanced_overall_fpr"]) <= 0.15,
        },
        "resize0875_pooled_fpr_at_most_0_15": {
            "value": float(resize["source_balanced_overall_fpr"]),
            "passed": float(resize["source_balanced_overall_fpr"]) <= 0.15,
        },
        "all_scales_covariances_weights_scores_finite": {
            "value": bool(finite),
            "passed": bool(finite),
        },
    }
    passed = all(bool(item["passed"]) for item in checks.values())
    return {
        "passed": passed,
        "status": (
            "GO_ONLY_TO_SEPARATELY_FROZEN_160_FORWARD_CONFIRMATION"
            if passed
            else "NO_GO_PERMANENTLY_STOP_ROTATION_SURROGATE_CIMC_RESCUE"
        ),
        "checks": checks,
        "failed_checks": [name for name, item in checks.items() if not item["passed"]],
        "fake_genimage_chameleon_unlocked": False,
        "claim_boundary": (
            "Sensitivity is only to the exact registered rotation control; this is not "
            "a generator or Nyquist causal mechanism result."
        ),
    }


def _all_numerics_finite(value: object) -> bool:
    if isinstance(value, Mapping):
        return all(_all_numerics_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_numerics_finite(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return True


def implementation_snapshot(
    protocol_path: Path,
    manifest_path: Path,
    indices: Mapping[str, pd.DataFrame],
) -> dict[str, object]:
    files = (
        Path(__file__),
        PROJECT_ROOT / "test_analyze_cimc_soft_nuisance_e2.py",
        DECISION_PATH,
        protocol_path,
        manifest_path,
    )
    fingerprints = sorted(
        str(value)
        for frame in indices.values()
        for value in frame["artifact_fingerprint"].tolist()
    )
    return {
        "files_sha256": {
            str(path.relative_to(PROJECT_ROOT)): full.sha256_file(path) for path in files
        },
        "strict_cache_fingerprint_multiset_sha256": full.sha256_text("\n".join(fingerprints)),
        "strict_cache_fingerprint_count": len(fingerprints),
        "formal_cimc_modified": False,
        "decision_status": "fixed_before_any_E2_score",
    }


def run_e2(
    *, protocol_path: Path, manifest_path: Path, cache_root: Path
) -> dict[str, object]:
    protocol = _read_json(protocol_path)
    full.validate_locked_protocol(protocol)
    manifest = cache_replay._validate_manifest_for_cache_replay(
        pd.read_csv(manifest_path)
    )
    indices, replay_audit = cache_replay.rebuild_cache_indices(
        manifest,
        cache_root=cache_root,
        checkpoint_sha256=str(protocol["parents"]["predictor_sha256"]),
        stages=REQUIRED_STAGES,
    )
    calibrators, affine_audit = fit_affine_views(indices["scale_original"])
    feature_views, feature_audit = extract_feature_views(indices, calibrators)
    _, global_result, score_arrays = evaluate_global(feature_views["global"])
    loso = evaluate_complete_loso(feature_views, calibrators)
    finite = bool(
        _all_numerics_finite(global_result)
        and _all_numerics_finite(loso)
        and all(np.isfinite(values).all() for values in score_arrays.values())
    )
    decision = decide_go_no_go(global_result, loso, finite)
    snapshot = implementation_snapshot(protocol_path, manifest_path, indices)
    return {
        "mode": MODE,
        "protocol": {
            "path": str(protocol_path),
            "locked": protocol.get("locked") is True,
            "canonical_sha256_excluding_self": full.canonical_protocol_sha256(protocol),
        },
        "fixed_decision": {
            "path": str(DECISION_PATH),
            "sha256": full.sha256_file(DECISION_PATH),
            "candidate_names": list(CANDIDATE_ORDER),
            "semantic_blocks": {name: list(indices_) for name, indices_ in SEMANTIC_BLOCKS},
            "old_hard_consensus_auc": HARD_CONSENSUS_AUC,
        },
        "safety_audit": {
            "cache_only": True,
            "source_images_opened_or_hashed": 0,
            "predictor_checkpoint_opened_or_hashed": False,
            "predictor_loads": 0,
            "model_forward_passes": 0,
            "fake_genimage_chameleon_data_accesses": 0,
            "source_path_column_used_only_as_opaque_metadata": True,
            "initial_strict_fingerprint_replay": replay_audit,
            "affine_cache_pass": affine_audit,
            "feature_cache_pass": feature_audit,
            "total_strict_artifact_loads": int(
                replay_audit["strict_artifact_load_count"]
                + affine_audit["strict_artifact_load_count"]
                + feature_audit["strict_artifact_load_count"]
            ),
        },
        "global": global_result,
        "complete_four_source_refit_loso": loso,
        "go_no_go": decision,
        "reproducibility_snapshot": snapshot,
    }


def write_report(path: Path, result: Mapping[str, object]) -> None:
    global_result = result["global"]
    operator = global_result["operator"]
    candidates = operator["candidates"]
    selected = operator["selected_candidate"]
    fprs = global_result["real_and_benign_fpr"]
    decision = result["go_no_go"]
    lines = [
        "# CIMC soft-nuisance E2 cache-only decision",
        "",
        f"Status: `{decision['status']}`.",
        "",
        "This is a frozen cache-only real experiment. It does not modify formal "
        "CIMC-D0-v1.1 and cannot unlock fake, GenImage, or Chameleon access.",
        "",
        "## Candidate discovery results",
        "",
        "| Candidate | Min-source AUC | Pooled AUC | All source medians > 0 | Freedom |",
        "|---|---:|---:|:---:|---:|",
    ]
    for name in CANDIDATE_ORDER:
        metric = candidates[name]["discovery_intervention"]
        lines.append(
            f"| `{name}` | {metric['minimum_source_auroc']:.6f} | "
            f"{metric['pooled_auroc']:.6f} | "
            f"{metric['every_source_paired_median_strictly_positive']} | "
            f"{candidates[name]['covariance_freedom']} |"
        )
    comparator = global_result["hard_projected_consensus_comparator"]
    lines.extend(
        [
            "",
            f"Selected candidate: `{selected}`.",
            f"Fixed old hard-consensus AUC: `{comparator['fixed_pooled_auroc']:.6f}`; "
            f"selected improvement: `{comparator['selected_improvement']:.6f}`.",
            "",
            "## Fixed-threshold real gates",
            "",
            f"Threshold: `{global_result['threshold']['value']:.12g}`.",
            f"Reference overall FPR: "
            f"`{fprs['reference_original']['source_balanced_overall_fpr']:.6f}`.",
            f"JPEG95 pooled FPR: "
            f"`{fprs['reference_jpeg95']['source_balanced_overall_fpr']:.6f}`.",
            f"Resize-0.875 pooled FPR: "
            f"`{fprs['reference_resize0875']['source_balanced_overall_fpr']:.6f}`.",
            "",
            "## Complete four-source refit LOSO",
            "",
            "Each fold reselected the candidate type using only its four training "
            "sources, then refit the threshold. Held-out intervention AUC is audit-only.",
            "",
            "| Held-out source | Selected | Reference FPR | Intervention AUC | Paired median |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for source, fold in result["complete_four_source_refit_loso"]["folds"].items():
        transfer = fold["heldout_intervention_migration_audit_nonblocking"]
        median = next(iter(transfer["by_source"].values()))[
            "paired_median_score_change"
        ]
        lines.append(
            f"| `{source}` | `{fold['operator']['selected_candidate']}` | "
            f"{fold['heldout_reference_original']['source_balanced_overall_fpr']:.6f} | "
            f"{transfer['pooled_auroc']:.6f} | {median:.6g} |"
        )
    lines.extend(["", "## Frozen Go/No-Go", ""])
    for name, check in decision["checks"].items():
        lines.append(
            f"- `{name}`: `{check['passed']}` (value `{check['value']}`)."
        )
    lines.extend(
        [
            "",
            f"Final decision: **{decision['status']}**.",
            "",
            "Passing would establish sensitivity only to the exact registered rotation "
            "control, not a generator or Nyquist causal mechanism.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen cache-only CIMC E2")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result = run_e2(
        protocol_path=Path(args.protocol),
        manifest_path=Path(args.manifest),
        cache_root=Path(args.cache),
    )
    full.write_json(output / "metrics.json", result)
    write_report(output / "report.md", result)


if __name__ == "__main__":
    main()
