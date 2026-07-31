"""Retrospective CIMC proxy analysis over already-extracted CISE-P0 CSVs.

This script is deliberately read-only with respect to data.  It never opens an
image and it never extracts a new feature.  The access order is part of the
experiment: the two real-only P0 CSVs are parsed and the complete real gate is
written before any historical development CSV is opened.

The result is a retrospective development diagnostic, not an independent
GenImage evaluation and not a Chameleon zero-shot confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score


ORIENTATIONS = ("D", "H", "V")
LEVELS = ("j1", "j2", "j3")
FAMILIES = (
    "local_energy_median",
    "local_energy_upper_tail",
    "local_energy_cvar90",
)
META_COLUMNS = ("path", "source", "role", "label", "generator", "content_id")
REAL_ROLES = ("reference_fit", "threshold_calibration", "heldout_gate")
INTERVENTIONS: dict[str, tuple[float, float, float] | None] = {
    # Frozen fit-strength lambda=0.5 proxy from CIMC-D0-v1.
    "fine_deficiency": (0.5, 0.75, 1.0),
    "fine_excess": (1.5, 1.25, 1.0),
    # Marginal-preserving cross-scale transport destroys aligned correlation.
    "cross_scale_transport": None,
}
QUANTILE = 0.95
CLIP = 8.0
EPS = 1.0e-8
OVERALL_FPR_LIMIT = 0.05
SOURCE_FPR_LIMIT = 0.10
LOSO_FPR_LIMIT = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(r"D:\OOD\Cyclostationarity\outputs\cise_p0"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"D:\OOD\Cyclostationarity\outputs\cimc_p0_retro"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_ready(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def proxy_columns() -> list[str]:
    columns: list[str] = []
    for family in FAMILIES:
        for orientation in ORIENTATIONS:
            columns.extend(
                f"{family}_{level}_{orientation}" for level in LEVELS
            )
    for orientation in ORIENTATIONS:
        columns.extend(
            [
                f"local_energy_correlation_j1_{orientation}__j2_{orientation}",
                f"local_energy_correlation_j2_{orientation}__j3_{orientation}",
            ]
        )
    return columns


def feature_names() -> list[str]:
    names: list[str] = []
    for family in FAMILIES:
        for orientation in ORIENTATIONS:
            names.extend(
                [
                    f"{family}_slope_{orientation}",
                    f"{family}_curvature_{orientation}",
                ]
            )
    for orientation in ORIENTATIONS:
        names.extend(
            [
                f"local_energy_correlation_j1_j2_{orientation}",
                f"local_energy_correlation_j2_j3_{orientation}",
            ]
        )
    if len(names) != 24:
        raise AssertionError("CIMC retrospective proxy must be 24-dimensional")
    return names


@dataclass
class AccessLedger:
    entries: list[dict[str, Any]]

    def read_csv(
        self, path: Path, *, usecols: Iterable[str], stage: str
    ) -> pd.DataFrame:
        if path.suffix.lower() != ".csv":
            raise RuntimeError(f"Refusing non-CSV input: {path}")
        before = time.time_ns()
        frame = pd.read_csv(path, usecols=list(usecols))
        self.entries.append(
            {
                "ordinal": len(self.entries) + 1,
                "stage": stage,
                "path": str(path.resolve()),
                "suffix": path.suffix.lower(),
                "rows": int(len(frame)),
                "columns": int(frame.shape[1]),
                "sha256": sha256(path),
                "read_completed_time_ns": time.time_ns(),
                "read_started_time_ns": before,
            }
        )
        return frame


def validate_metadata(frame: pd.DataFrame, name: str) -> None:
    missing = set(META_COLUMNS).difference(frame.columns)
    if missing:
        raise RuntimeError(f"{name} is missing metadata columns: {sorted(missing)}")
    if frame["path"].duplicated().any():
        raise RuntimeError(f"{name} contains duplicate paths")
    if frame["content_id"].isna().any():
        raise RuntimeError(f"{name} contains missing content_id")


def join_features_and_tail(
    features: pd.DataFrame, scores: pd.DataFrame, name: str
) -> pd.DataFrame:
    validate_metadata(features, f"{name} features")
    validate_metadata(scores, f"{name} scores")
    if scores["path"].duplicated().any():
        raise RuntimeError(f"{name} score paths are not unique")
    score_meta = scores[list(META_COLUMNS) + ["S_tail"]].copy()
    merged = features.merge(
        score_meta,
        on="path",
        how="inner",
        validate="one_to_one",
        suffixes=("", "__score"),
    )
    if len(merged) != len(features) or len(merged) != len(scores):
        raise RuntimeError(f"{name} feature/score join is incomplete")
    for column in META_COLUMNS[1:]:
        other = f"{column}__score"
        left = merged[column].astype(str).fillna("<NA>")
        right = merged[other].astype(str).fillna("<NA>")
        if not left.equals(right):
            raise RuntimeError(f"{name} metadata mismatch for {column}")
        merged = merged.drop(columns=other)
    if not np.isfinite(merged["S_tail"].to_numpy(np.float64)).all():
        raise RuntimeError(f"{name} contains non-finite S_tail")
    return merged


def build_proxy(
    frame: pd.DataFrame, intervention: str | None = None
) -> np.ndarray:
    if intervention not in (None, *INTERVENTIONS.keys()):
        raise ValueError(f"Unknown intervention {intervention}")
    values: list[np.ndarray] = []
    factors = INTERVENTIONS.get(intervention)
    for family in FAMILIES:
        for orientation in ORIENTATIONS:
            level_values = []
            for level_index, level in enumerate(LEVELS):
                column = f"{family}_{level}_{orientation}"
                raw = frame[column].to_numpy(np.float64).copy()
                if (
                    factors is not None
                    and family
                    in ("local_energy_median", "local_energy_cvar90")
                ):
                    # A residual scaling by alpha changes log-energy by
                    # log(alpha^2)=2*log(alpha).  Upper-tail and correlations
                    # are held fixed in this registered proxy intervention.
                    raw += 2.0 * math.log(factors[level_index])
                level_values.append(raw)
            j1, j2, j3 = level_values
            values.extend([(j1 - j3) / 2.0, j1 - 2.0 * j2 + j3])
    for orientation in ORIENTATIONS:
        for first, second in (("j1", "j2"), ("j2", "j3")):
            column = (
                f"local_energy_correlation_{first}_{orientation}"
                f"__{second}_{orientation}"
            )
            raw = frame[column].to_numpy(np.float64)
            if intervention == "cross_scale_transport":
                raw = np.zeros_like(raw)
            values.append(raw)
    output = np.column_stack(values)
    if output.shape != (len(frame), 24):
        raise AssertionError(f"Unexpected proxy shape {output.shape}")
    if not np.isfinite(output).all():
        raise RuntimeError("Non-finite value in 24D proxy")
    return output


@dataclass
class Geometry:
    median: np.ndarray
    mad_scale: np.ndarray
    nuisance_basis: np.ndarray
    complement_basis: np.ndarray
    lw_location: np.ndarray
    lw_covariance: np.ndarray
    whitening: np.ndarray
    source_centers: dict[str, np.ndarray]
    projected_source_center_max_distance: float

    def robust(self, values: np.ndarray) -> np.ndarray:
        return np.clip(
            (np.asarray(values, dtype=np.float64) - self.median[None, :])
            / self.mad_scale[None, :],
            -CLIP,
            CLIP,
        )

    def project(self, values: np.ndarray) -> np.ndarray:
        standardized = self.robust(values)
        return standardized @ self.complement_basis

    def transform(self, values: np.ndarray) -> np.ndarray:
        projected = self.project(values)
        return (projected - self.lw_location[None, :]) @ self.whitening


def fit_geometry(values: np.ndarray, sources: np.ndarray) -> Geometry:
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median[None, :]), axis=0)
    mad_scale = np.maximum(1.4826 * mad, EPS)
    standardized = np.clip(
        (values - median[None, :]) / mad_scale[None, :], -CLIP, CLIP
    )
    unique_sources = sorted(np.unique(sources.astype(str)).tolist())
    centers = {
        source: standardized[sources.astype(str) == source].mean(axis=0)
        for source in unique_sources
    }
    balanced_center = np.mean(list(centers.values()), axis=0)
    centered = np.vstack(
        [centers[source] - balanced_center for source in unique_sources]
    )
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=True)
    tolerance = max(centered.shape) * np.finfo(np.float64).eps * (
        float(singular_values[0]) if len(singular_values) else 0.0
    )
    rank = int(np.sum(singular_values > tolerance))
    nuisance_basis = vt[:rank].T
    complement_basis = vt[rank:].T
    if complement_basis.shape[1] != 24 - rank:
        raise RuntimeError("Incomplete nuisance complement")
    projected = standardized @ complement_basis
    lw = LedoitWolf(assume_centered=False).fit(projected)
    eigenvalues, eigenvectors = np.linalg.eigh(lw.covariance_)
    eigenvalues = np.maximum(eigenvalues, EPS)
    whitening = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    projected_centers = {
        source: centers[source] @ complement_basis for source in unique_sources
    }
    distances = [
        np.linalg.norm(projected_centers[a] - projected_centers[b])
        for index, a in enumerate(unique_sources)
        for b in unique_sources[index + 1 :]
    ]
    return Geometry(
        median=median,
        mad_scale=mad_scale,
        nuisance_basis=nuisance_basis,
        complement_basis=complement_basis,
        lw_location=np.asarray(lw.location_, dtype=np.float64),
        lw_covariance=np.asarray(lw.covariance_, dtype=np.float64),
        whitening=whitening,
        source_centers=centers,
        projected_source_center_max_distance=float(max(distances, default=0.0)),
    )


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= EPS:
        return float("nan")
    return float(np.dot(left, right) / denominator)


def fit_rays(
    reference: pd.DataFrame,
    base_proxy: np.ndarray,
    geometry: Geometry,
) -> tuple[np.ndarray, dict[str, Any]]:
    sources = reference["source"].astype(str).to_numpy()
    base_white = geometry.transform(base_proxy)
    base_robust = geometry.robust(base_proxy)
    rays: list[np.ndarray] = []
    audit: dict[str, Any] = {}
    for mechanism in INTERVENTIONS:
        changed_proxy = build_proxy(reference, mechanism)
        changed_white = geometry.transform(changed_proxy)
        changed_robust = geometry.robust(changed_proxy)
        paired_white = changed_white - base_white
        paired_robust = changed_robust - base_robust
        source_white: dict[str, np.ndarray] = {}
        source_robust: dict[str, np.ndarray] = {}
        for source in sorted(np.unique(sources).tolist()):
            mask = sources == source
            source_white[source] = np.median(paired_white[mask], axis=0)
            source_robust[source] = np.median(paired_robust[mask], axis=0)
        source_units: list[np.ndarray] = []
        for source, direction in source_white.items():
            norm = float(np.linalg.norm(direction))
            if norm <= EPS:
                raise RuntimeError(
                    f"Degenerate {mechanism} direction for source {source}"
                )
            source_units.append(direction / norm)
        aggregate = np.mean(source_units, axis=0)
        aggregate_norm = float(np.linalg.norm(aggregate))
        if aggregate_norm <= EPS:
            raise RuntimeError(f"Degenerate aggregate ray for {mechanism}")
        aggregate /= aggregate_norm
        rays.append(aggregate)

        source_names = sorted(source_white)
        pairwise_cosines = {
            f"{a}__{b}": cosine(source_white[a], source_white[b])
            for index, a in enumerate(source_names)
            for b in source_names[index + 1 :]
        }
        robust_aggregate = np.mean(
            [source_robust[source] for source in source_names], axis=0
        )
        projected_aggregate = (
            robust_aggregate @ geometry.complement_basis
        )
        pre_norm = float(np.linalg.norm(robust_aggregate))
        projected_norm = float(np.linalg.norm(projected_aggregate))
        audit[mechanism] = {
            "source_whitened_direction_norms": {
                source: float(np.linalg.norm(direction))
                for source, direction in source_white.items()
            },
            "source_pairwise_cosines": pairwise_cosines,
            "minimum_source_pairwise_cosine": float(
                min(pairwise_cosines.values(), default=1.0)
            ),
            "pre_nuisance_robust_norm": pre_norm,
            "post_nuisance_projected_norm": projected_norm,
            "nuisance_retained_norm_fraction": (
                projected_norm / pre_norm if pre_norm > EPS else None
            ),
            "unit_ray": aggregate,
        }
    ray_matrix = np.column_stack(rays)
    audit["ray_pairwise_cosines"] = {
        f"{a}__{b}": cosine(ray_matrix[:, i], ray_matrix[:, j])
        for i, a in enumerate(INTERVENTIONS)
        for j, b in enumerate(INTERVENTIONS)
        if j > i
    }
    audit["ray_matrix_rank"] = int(np.linalg.matrix_rank(ray_matrix))
    return ray_matrix, audit


def cone_score(whitened: np.ndarray, ray_matrix: np.ndarray) -> np.ndarray:
    scores = np.empty(len(whitened), dtype=np.float64)
    for index, observation in enumerate(whitened):
        coefficients, _ = nnls(ray_matrix, observation)
        projection = ray_matrix @ coefficients
        scores[index] = float(np.dot(projection, projection))
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite NNLS cone score")
    return scores


def balanced_mean_std(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    # Source sizes are equal in P0 calibration, but keep the definition
    # explicitly source-balanced for reproducibility.
    source_values = [
        group[column].to_numpy(np.float64)
        for _, group in frame.groupby("source", sort=True)
    ]
    means = np.asarray([values.mean() for values in source_values])
    center = float(means.mean())
    variance = float(
        np.mean(
            [np.mean((values - center) ** 2) for values in source_values]
        )
    )
    return center, max(math.sqrt(variance), EPS)


def higher_quantile(values: np.ndarray, probability: float = QUANTILE) -> float:
    return float(np.quantile(values, probability, method="higher"))


def worst_source_threshold(
    frame: pd.DataFrame, column: str
) -> tuple[float, dict[str, float]]:
    source_thresholds = {
        str(source): higher_quantile(group[column].to_numpy(np.float64))
        for source, group in frame.groupby("source", sort=True)
    }
    return max(source_thresholds.values()), source_thresholds


def fpr_payload(frame: pd.DataFrame, column: str, threshold: float) -> dict[str, Any]:
    by_source = {
        str(source): float(np.mean(group[column].to_numpy() > threshold))
        for source, group in frame.groupby("source", sort=True)
    }
    counts = {
        str(source): int(len(group))
        for source, group in frame.groupby("source", sort=True)
    }
    return {
        "overall": float(np.mean(frame[column].to_numpy() > threshold)),
        "by_source": by_source,
        "count_by_source": counts,
        "maximum_source": float(max(by_source.values())),
    }


def loso_payload(
    calibration: pd.DataFrame, heldout: pd.DataFrame, column: str
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for excluded in sorted(calibration["source"].astype(str).unique()):
        remaining = calibration[
            calibration["source"].astype(str) != excluded
        ]
        threshold, contributors = worst_source_threshold(remaining, column)
        test = heldout[heldout["source"].astype(str) == excluded]
        output[excluded] = {
            "threshold_from_other_sources": threshold,
            "contributing_source_thresholds": contributors,
            "fpr": float(np.mean(test[column].to_numpy() > threshold)),
            "count": int(len(test)),
        }
    return output


def gate_score(
    calibration: pd.DataFrame, heldout: pd.DataFrame, column: str
) -> dict[str, Any]:
    threshold, source_thresholds = worst_source_threshold(calibration, column)
    fpr = fpr_payload(heldout, column, threshold)
    loso = loso_payload(calibration, heldout, column)
    max_loso = float(max(cell["fpr"] for cell in loso.values()))
    passed = bool(
        fpr["overall"] <= OVERALL_FPR_LIMIT
        and fpr["maximum_source"] <= SOURCE_FPR_LIMIT
        and max_loso <= LOSO_FPR_LIMIT
    )
    return {
        "passed": passed,
        "threshold": threshold,
        "source_thresholds": source_thresholds,
        "heldout_fpr": fpr,
        "leave_one_source_out": loso,
        "maximum_loso_fpr": max_loso,
        "limits": {
            "overall_fpr_at_most": OVERALL_FPR_LIMIT,
            "each_source_fpr_at_most": SOURCE_FPR_LIMIT,
            "each_loso_fpr_at_most": LOSO_FPR_LIMIT,
        },
    }


def score_joined(
    frame: pd.DataFrame,
    geometry: Geometry,
    ray_matrix: np.ndarray,
    z_parameters: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    output = frame[list(META_COLUMNS) + ["S_tail"]].copy()
    output["T_cone"] = cone_score(
        geometry.transform(build_proxy(frame)), ray_matrix
    )
    cone_center, cone_scale = z_parameters["T_cone"]
    tail_center, tail_scale = z_parameters["S_tail"]
    output["z_cone"] = (output["T_cone"] - cone_center) / cone_scale
    output["z_tail"] = (output["S_tail"] - tail_center) / tail_scale
    # Fixed OR-style fusion.  No coefficient and no fake-dependent sign/weight.
    output["T_union"] = np.maximum(
        output["z_cone"].to_numpy(), output["z_tail"].to_numpy()
    )
    return output


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        [np.zeros(len(real), dtype=np.int8), np.ones(len(fake), dtype=np.int8)]
    )
    scores = np.concatenate([real, fake])
    return float(roc_auc_score(labels, scores))


def evaluation_payload(
    frame: pd.DataFrame,
    score_columns: Iterable[str],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    real = frame[frame["label"] == "real"]
    fake = frame[frame["label"] == "fake"]
    output: dict[str, Any] = {}
    for score in score_columns:
        real_values = real[score].to_numpy(np.float64)
        by_generator = {
            str(generator): auc(real_values, group[score].to_numpy(np.float64))
            for generator, group in fake.groupby("generator", sort=True)
        }
        values = list(by_generator.values())
        threshold = thresholds[score]
        output[score] = {
            "overall_auroc": auc(real_values, fake[score].to_numpy(np.float64)),
            "per_generator_auroc": by_generator,
            "macro_auroc": float(np.mean(values)),
            "minimum_generator_auroc": float(np.min(values)),
            "fixed_internal_threshold": threshold,
            "fixed_threshold_real_fpr": float(np.mean(real_values > threshold)),
            "fixed_threshold_fake_tpr": float(
                np.mean(fake[score].to_numpy(np.float64) > threshold)
            ),
            "real_count": int(len(real)),
            "fake_count": int(len(fake)),
        }
    return output


def real_report(
    gate_passed: bool,
    gates: dict[str, Any],
    geometry_metrics: dict[str, Any],
    downstream: dict[str, Any] | None,
    access_ledger: list[dict[str, Any]],
) -> str:
    status = "PASS" if gate_passed else "NO-GO"
    lines = [
        "# CIMC-P0 retrospective development analysis",
        "",
        "> **Retrospective development only.** This analysis reuses already-extracted",
        "> CISE-P0 CSVs. It is neither an independent GenImage evaluation nor a",
        "> Chameleon zero-shot confirmation. No new image was opened.",
        "",
        f"- Primary real-only gate: **{status}**",
        "- Proxy: 24D scale-law energy geometry (18 slope/curvature + 6 adjacent-scale correlations).",
        f"- Complete source-center nuisance rank removed: **{geometry_metrics['nuisance_rank']}**.",
        f"- Remaining whitened dimension: **{geometry_metrics['whitened_dimension']}**.",
        "- Ray fit: paired real counterfactuals only; source medians are unit-normalized before equal-source aggregation.",
        "- Cone score: exact NNLS projection; fusion is the pre-fixed max of calibration-only z-scores.",
        "",
        "## Real-only gate",
        "",
        "| Score | Overall FPR | Max source FPR | Max LOSO FPR | Gate |",
        "|---|---:|---:|---:|---:|",
    ]
    for score in ("T_cone", "T_union"):
        cell = gates[score]
        lines.append(
            f"| {score} | {cell['heldout_fpr']['overall']:.4f} | "
            f"{cell['heldout_fpr']['maximum_source']:.4f} | "
            f"{cell['maximum_loso_fpr']:.4f} | "
            f"{'PASS' if cell['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "The primary unlock rule is the frozen `T_cone` real gate. The union",
            "has its own separately reported eligibility gate and was not tuned on fake data.",
            "",
            "## Input access order",
            "",
        ]
    )
    for entry in access_ledger:
        lines.append(
            f"{entry['ordinal']}. `{Path(entry['path']).name}` — {entry['stage']}"
        )
    if downstream is None:
        lines.extend(
            [
                "",
                "The primary real gate failed, so no GenImage or historical Chameleon",
                "development CSV was opened or parsed.",
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "",
            "## Historical development results",
            "",
            "| Dataset | Score | Overall AUROC | Macro AUROC | Min AUROC | Real FPR | Fake TPR |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset in ("genimage_development", "chameleon_historical_development"):
        for score in ("T_cone", "S_tail", "T_union"):
            cell = downstream[dataset][score]
            lines.append(
                f"| {dataset} | {score} | {cell['overall_auroc']:.4f} | "
                f"{cell['macro_auroc']:.4f} | {cell['minimum_generator_auroc']:.4f} | "
                f"{cell['fixed_threshold_real_fpr']:.4f} | "
                f"{cell['fixed_threshold_fake_tpr']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Historical Chameleon labels were previously accessed by P0. These numbers",
            "are useful only for retrospective mechanism development and must not be",
            "reported as a fresh strict zero-shot confirmation.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = AccessLedger(entries=[])
    needed_features = list(META_COLUMNS) + proxy_columns()
    score_columns = list(META_COLUMNS) + ["S_tail"]

    # ------------------------------------------------------------------
    # Phase 1: real-only.  Do not move any downstream read above this gate.
    # ------------------------------------------------------------------
    real_features = ledger.read_csv(
        args.input / "real_only_features.csv",
        usecols=needed_features,
        stage="real_only_before_gate",
    )
    real_tail = ledger.read_csv(
        args.input / "real_only_scores.csv",
        usecols=score_columns,
        stage="real_only_before_gate",
    )
    real = join_features_and_tail(real_features, real_tail, "real_only")
    del real_features, real_tail
    if set(real["role"].astype(str).unique()) != set(REAL_ROLES):
        raise RuntimeError("Unexpected P0 real-only role set")
    if set(real["label"].astype(str).unique()) != {"real"}:
        raise RuntimeError("Real-only CSV contains a non-real label")

    reference = real[real["role"] == "reference_fit"].copy()
    calibration_input = real[real["role"] == "threshold_calibration"].copy()
    heldout_input = real[real["role"] == "heldout_gate"].copy()
    reference_proxy = build_proxy(reference)
    geometry = fit_geometry(
        reference_proxy, reference["source"].astype(str).to_numpy()
    )
    ray_matrix, ray_audit = fit_rays(reference, reference_proxy, geometry)

    # First obtain the two raw branches.  Calibration-only moments then define
    # the frozen z-score union, and the frame is scored again with those fixed
    # moments.  No fake information is available at this point.
    calibration_cone = cone_score(
        geometry.transform(build_proxy(calibration_input)), ray_matrix
    )
    calibration_for_z = calibration_input[list(META_COLUMNS) + ["S_tail"]].copy()
    calibration_for_z["T_cone"] = calibration_cone
    z_parameters = {
        "T_cone": balanced_mean_std(calibration_for_z, "T_cone"),
        "S_tail": balanced_mean_std(calibration_for_z, "S_tail"),
    }
    scored_real = score_joined(real, geometry, ray_matrix, z_parameters)
    scored_real.insert(0, "dataset", "real_only")
    calibration = scored_real[
        scored_real["role"] == "threshold_calibration"
    ]
    heldout = scored_real[scored_real["role"] == "heldout_gate"]

    gates = {
        "T_cone": gate_score(calibration, heldout, "T_cone"),
        "T_union": gate_score(calibration, heldout, "T_union"),
    }
    numeric_gate = bool(
        geometry.complement_basis.shape[1] > 0
        and geometry.projected_source_center_max_distance <= 1.0e-10
        and np.linalg.matrix_rank(ray_matrix) >= 2
        and np.isfinite(ray_matrix).all()
    )
    primary_gate_passed = bool(numeric_gate and gates["T_cone"]["passed"])
    geometry_metrics = {
        "feature_dimension": 24,
        "nuisance_rank": int(geometry.nuisance_basis.shape[1]),
        "whitened_dimension": int(geometry.complement_basis.shape[1]),
        "projected_source_center_max_distance": (
            geometry.projected_source_center_max_distance
        ),
        "ledoit_wolf_covariance_condition_number": float(
            np.linalg.cond(geometry.lw_covariance)
        ),
        "ray_matrix_rank": int(np.linalg.matrix_rank(ray_matrix)),
        "numeric_gate_passed": numeric_gate,
        "ray_audit": ray_audit,
    }
    real_gate_payload = {
        "status": "PASS" if primary_gate_passed else "NO-GO",
        "retrospective_development_only": True,
        "no_new_images_opened": True,
        "unlock_rule": "numeric_gate AND T_cone real gate",
        "primary_gate_passed": primary_gate_passed,
        "numeric_gate_passed": numeric_gate,
        "score_gates": gates,
        "geometry": geometry_metrics,
        "z_parameters_fit_on_threshold_calibration_only": {
            name: {"center": pair[0], "scale": pair[1]}
            for name, pair in z_parameters.items()
        },
        # Copy rather than alias: later downstream ledger appends must not
        # rewrite the semantic snapshot embedded in the real-gate payload.
        "input_access_order_so_far": list(ledger.entries),
    }
    # This file is committed before even naming a downstream frame in code.
    write_json(args.output / "real_gate.json", real_gate_payload)

    downstream_metrics: dict[str, Any] | None = None
    all_scores = [scored_real]
    if primary_gate_passed:
        # --------------------------------------------------------------
        # Phase 2: already-extracted historical development CSVs only.
        # --------------------------------------------------------------
        gen_features = ledger.read_csv(
            args.input / "genimage_development_features.csv",
            usecols=needed_features,
            stage="historical_development_after_real_gate_pass",
        )
        gen_tail = ledger.read_csv(
            args.input / "genimage_development_scores.csv",
            usecols=score_columns,
            stage="historical_development_after_real_gate_pass",
        )
        gen = join_features_and_tail(gen_features, gen_tail, "genimage_development")
        del gen_features, gen_tail
        ch_features = ledger.read_csv(
            args.input / "chameleon_development_features.csv",
            usecols=needed_features,
            stage="historical_development_after_real_gate_pass",
        )
        ch_tail = ledger.read_csv(
            args.input / "chameleon_development_scores.csv",
            usecols=score_columns,
            stage="historical_development_after_real_gate_pass",
        )
        chameleon = join_features_and_tail(
            ch_features, ch_tail, "chameleon_historical_development"
        )
        del ch_features, ch_tail

        scored_gen = score_joined(gen, geometry, ray_matrix, z_parameters)
        scored_gen.insert(0, "dataset", "genimage_development")
        scored_ch = score_joined(chameleon, geometry, ray_matrix, z_parameters)
        scored_ch.insert(0, "dataset", "chameleon_historical_development")
        all_scores.extend([scored_gen, scored_ch])

        fixed_thresholds = {
            "T_cone": gates["T_cone"]["threshold"],
            "S_tail": worst_source_threshold(calibration, "S_tail")[0],
            "T_union": gates["T_union"]["threshold"],
        }
        downstream_metrics = {
            "genimage_development": evaluation_payload(
                scored_gen,
                ("T_cone", "S_tail", "T_union"),
                fixed_thresholds,
            ),
            "chameleon_historical_development": evaluation_payload(
                scored_ch,
                ("T_cone", "S_tail", "T_union"),
                fixed_thresholds,
            ),
        }

    combined_scores = pd.concat(all_scores, ignore_index=True)
    combined_scores.to_csv(args.output / "scores.csv", index=False)
    np.savez_compressed(
        args.output / "model.npz",
        feature_names=np.asarray(feature_names()),
        median=geometry.median,
        mad_scale=geometry.mad_scale,
        nuisance_basis=geometry.nuisance_basis,
        complement_basis=geometry.complement_basis,
        lw_location=geometry.lw_location,
        lw_covariance=geometry.lw_covariance,
        whitening=geometry.whitening,
        ray_matrix=ray_matrix,
        z_cone_center=np.asarray(z_parameters["T_cone"][0]),
        z_cone_scale=np.asarray(z_parameters["T_cone"][1]),
        z_tail_center=np.asarray(z_parameters["S_tail"][0]),
        z_tail_scale=np.asarray(z_parameters["S_tail"][1]),
        t_cone_threshold=np.asarray(gates["T_cone"]["threshold"]),
        t_union_threshold=np.asarray(gates["T_union"]["threshold"]),
    )
    metrics = {
        "name": "CIMC-P0 retrospective 24D proxy",
        "status": "PASS" if primary_gate_passed else "NO-GO",
        "retrospective_development_only": True,
        "independent_confirmation": False,
        "new_images_opened": 0,
        "dda_coco_used": False,
        "data_contract": (
            "Only already-extracted CISE-P0 CSVs; real-only gate completed "
            "before historical GenImage/Chameleon CSV access."
        ),
        "feature_definition": {
            "dimension": 24,
            "names": feature_names(),
            "scale_law": "slope=(j1-j3)/2; curvature=j1-2*j2+j3",
            "families": list(FAMILIES),
            "adjacent_scale_correlations": 6,
        },
        "geometry": geometry_metrics,
        "real_gate": real_gate_payload,
        "downstream_unlocked": primary_gate_passed,
        "evaluation": downstream_metrics,
        "input_access_order": ledger.entries,
        "runtime_seconds": float(time.perf_counter() - started),
        "script_sha256": sha256(Path(__file__)),
    }
    write_json(args.output / "metrics.json", metrics)
    (args.output / "report.md").write_text(
        real_report(
            primary_gate_passed,
            gates,
            geometry_metrics,
            downstream_metrics,
            ledger.entries,
        ),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(metrics), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
