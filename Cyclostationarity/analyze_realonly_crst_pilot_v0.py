"""Cache-only Conditional Residual Structured Score Test (CRST) pilot.

The executable is deliberately incapable of creating raw artifacts.  It uses
the bounded CIMC mechanism-screen manifest only as opaque registered metadata,
reconstructs raw-cache fingerprints, and validates every ``.npz`` through the
strict CIMC loader.  It never opens or hashes a source image, loads a predictor,
runs a model forward, or exposes a fake/GenImage/Chameleon argument.

This is an exploratory, fixed-bank real-only pilot.  Its definition is frozen
in ``CRST_PILOT_V0_PROTOCOL.md`` and it does not modify CIMC-D0-v1.1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

import run_realonly_cimc_d0_v1_1 as full


FloatArray = NDArray[np.float64]
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_SCREEN_OUTPUT = (
    PROJECT_ROOT / "outputs" / "realonly_cimc_mechanism_screen_v1_1"
)
DEFAULT_MANIFEST = DEFAULT_SCREEN_OUTPUT / "mechanism_screen_real_manifest.csv"
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_mini_v1_1_raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_crst_pilot_v0"
MODE = "cache_only_realonly_crst_pilot_v0"
REPRODUCIBILITY_FILES = (
    "CRST_PILOT_V0_PROTOCOL.md",
    "analyze_realonly_crst_pilot_v0.py",
    "test_analyze_realonly_crst_pilot_v0.py",
)

Z_CLIP = (-4.0, 4.0)
AUTOCORRELATION_LAGS = (1, 2, 4, 8)
ADJACENT_SCALE_SHIFTS = (4, 8)
POLYPHASE_PERIODS = (2, 4, 8)
MAD_CONSISTENCY = 1.4826
ROBUST_SCALE_FLOOR = 1e-8
WHITENING_EIGENVALUE_FLOOR = 1e-10
CORRELATION_DENOMINATOR_FLOOR = 1e-15
POLYPHASE_DC_FLOOR = 1e-12
THRESHOLD_PROBABILITY = 0.95
SHIFT_INVARIANCE_TOLERANCE = 1e-10

FEATURE_NAMES = tuple(
    [
        f"acf_j{level}_lag{lag}"
        for level in range(1, 4)
        for lag in AUTOCORRELATION_LAGS
    ]
    + [
        f"align_j{left}_j{right}_shift{shift}"
        for left, right in ((1, 2), (2, 3))
        for shift in ADJACENT_SCALE_SHIFTS
    ]
    + [f"crossdir_j{level}" for level in range(1, 4)]
    + [
        f"polyphase_j{level}_period{period}"
        for level in range(1, 4)
        for period in POLYPHASE_PERIODS
    ]
)
FEATURE_DIMENSION = 28
if len(FEATURE_NAMES) != FEATURE_DIMENSION or len(set(FEATURE_NAMES)) != FEATURE_DIMENSION:
    raise AssertionError("Frozen CRST feature schema is not exactly 28-dimensional")


@dataclass(frozen=True)
class CacheStage:
    key: str
    role: str
    variant: full.VariantSpec


REQUIRED_STAGES = (
    CacheStage("scale_original", "scale_fit", full.ORIGINAL),
    CacheStage("predictor_original", "predictor_gate", full.ORIGINAL),
    CacheStage("direction_original", "direction_fit", full.ORIGINAL),
    CacheStage("intervention_original", "intervention_gate", full.ORIGINAL),
    CacheStage(
        "intervention_rotation_gate", "intervention_gate", full.ROTATION_GATE
    ),
    CacheStage("reference_original", "reference_fit", full.ORIGINAL),
    CacheStage("reference_jpeg95", "reference_fit", full.JPEG95),
    CacheStage("reference_resize0875", "reference_fit", full.RESIZE0875),
)
REQUIRED_STAGE_KEYS = tuple(stage.key for stage in REQUIRED_STAGES)
SCREEN_ROLE_COUNTS = {
    "scale_fit": 64,
    "predictor_gate": 32,
    "direction_fit": 16,
    "intervention_gate": 16,
    "reference_fit": 16,
}


def _finite_maps(values: np.ndarray) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3 or array.shape[0] != 9:
        raise ValueError("CRST innovations must have shape (9, height, width)")
    if not np.all(np.isfinite(array)):
        raise ValueError("CRST innovations must be finite")
    if any(array.shape[-1] % period or array.shape[-2] % period for period in POLYPHASE_PERIODS):
        raise ValueError("CRST map dimensions must be divisible by periods 2, 4, and 8")
    return array


def _normalized_correlation(left: FloatArray, right: FloatArray) -> float:
    numerator = float(np.sum(left * right, dtype=np.float64))
    denominator = math.sqrt(
        float(np.sum(left * left, dtype=np.float64))
        * float(np.sum(right * right, dtype=np.float64))
    )
    if not math.isfinite(denominator) or denominator <= CORRELATION_DENOMINATOR_FLOOR:
        return 0.0
    return float(numerator / denominator)


def extract_structured_features(calibrated_innovations: np.ndarray) -> FloatArray:
    """Return the immutable 28-D CRST structure bank for one cached q-map.

    The input is already affine-calibrated ``z``.  Clipping and per-band
    spatial centering are part of this frozen feature definition.
    """

    z = _finite_maps(calibrated_innovations)
    low, high = Z_CLIP
    centered = np.clip(z, low, high)
    centered = centered - np.mean(centered, axis=(-2, -1), keepdims=True)
    values: list[float] = []

    # 3 scales x 4 lags: average three orientations and x/y directions.
    for level in range(3):
        bands = centered[3 * level : 3 * (level + 1)]
        for lag in AUTOCORRELATION_LAGS:
            correlations = [
                _normalized_correlation(band, np.roll(band, lag, axis=axis))
                for band in bands
                for axis in (-2, -1)
            ]
            values.append(float(np.mean(correlations)))

    # 2 adjacent-scale pairs x 2 shifts: median over matched orientations.
    # "horizontal/vertical shifted" is the arithmetic mean of the registered
    # positive circular shift along the two spatial axes.
    for left_level, right_level in ((0, 1), (1, 2)):
        for shift in ADJACENT_SCALE_SHIFTS:
            direction_contrasts: list[float] = []
            for orientation in range(3):
                left = centered[3 * left_level + orientation]
                right = centered[3 * right_level + orientation]
                aligned = _normalized_correlation(left, right)
                shifted = np.mean(
                    [
                        _normalized_correlation(
                            left, np.roll(right, shift, axis=axis)
                        )
                        for axis in (-2, -1)
                    ]
                )
                direction_contrasts.append(float(aligned - shifted))
            values.append(float(np.median(direction_contrasts)))

    # One zero-lag cross-orientation mean per scale.
    for level in range(3):
        bands = centered[3 * level : 3 * (level + 1)]
        values.append(
            float(
                np.mean(
                    [
                        _normalized_correlation(bands[left], bands[right])
                        for left, right in ((0, 1), (0, 2), (1, 2))
                    ]
                )
            )
        )

    # 3 scales x periods 2/4/8: non-DC phase-grid spectrum / DC energy.
    for level in range(3):
        orientation_mean_energy = np.mean(
            centered[3 * level : 3 * (level + 1)] ** 2, axis=0
        )
        for period in POLYPHASE_PERIODS:
            phase_grid = np.empty((period, period), dtype=np.float64)
            for row_phase in range(period):
                for column_phase in range(period):
                    phase_grid[row_phase, column_phase] = float(
                        np.mean(
                            orientation_mean_energy[
                                row_phase::period, column_phase::period
                            ]
                        )
                    )
            spectrum_energy = np.abs(np.fft.fft2(phase_grid)) ** 2
            dc_energy = float(spectrum_energy[0, 0])
            non_dc_energy = max(float(np.sum(spectrum_energy) - dc_energy), 0.0)
            values.append(non_dc_energy / (dc_energy + POLYPHASE_DC_FLOOR))

    result = np.asarray(values, dtype=np.float64)
    if result.shape != (FEATURE_DIMENSION,) or not np.all(np.isfinite(result)):
        raise RuntimeError("Frozen CRST feature extraction produced invalid output")
    return result


def feature_shift_invariance_audit() -> dict[str, object]:
    """Deterministic image-free registered circular-shift oracle."""

    rng = np.random.default_rng(20260731)
    probe = rng.normal(size=(9, 192, 192))
    baseline = extract_structured_features(probe)
    shifts = ((1, 0), (0, 1), (7, -11), (64, 65), (191, 193))
    errors: dict[str, float] = {}
    for vertical, horizontal in shifts:
        shifted = np.roll(probe, (vertical, horizontal), axis=(-2, -1))
        observed = extract_structured_features(shifted)
        errors[f"{vertical},{horizontal}"] = float(
            np.max(np.abs(observed - baseline))
        )
    maximum = max(errors.values(), default=0.0)
    return {
        "probe_seed": 20260731,
        "registered_shifts": [list(value) for value in shifts],
        "per_shift_max_abs_error": errors,
        "maximum_abs_error": maximum,
        "tolerance": SHIFT_INVARIANCE_TOLERANCE,
        "passed": maximum <= SHIFT_INVARIANCE_TOLERANCE,
    }


def _source_order(labels: np.ndarray, required: Sequence[str]) -> tuple[str, ...]:
    order = tuple(str(value) for value in required)
    if set(map(str, labels)) != set(order):
        raise ValueError("CRST source labels do not match the requested source set")
    counts = [int(np.sum(labels == source)) for source in order]
    if min(counts) <= 0 or len(set(counts)) != 1:
        raise ValueError("CRST fitting blocks must be source balanced")
    return order


def _row_span_basis(rows: FloatArray, dimension: int) -> FloatArray:
    matrix = np.asarray(rows, dtype=np.float64).reshape(-1, dimension)
    if matrix.shape[0] == 0 or not np.any(matrix):
        return np.empty((0, dimension), dtype=np.float64)
    _, singular_values, right = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(np.float64).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    return np.asarray(right[:rank], dtype=np.float64)


@dataclass(frozen=True)
class CRSTGeometry:
    coordinate_center: FloatArray
    coordinate_scale: FloatArray
    covariance: FloatArray
    covariance_eigenvalues: FloatArray
    whitener: FloatArray
    source_order: tuple[str, ...]
    whitened_source_centers: FloatArray
    pooled_whitened_center: FloatArray
    source_nuisance_basis: FloatArray
    shrinkage: float
    robust_scale_floor_hit_count: int

    @property
    def source_nuisance_rank(self) -> int:
        return int(self.source_nuisance_basis.shape[0])

    @property
    def effective_dimension(self) -> int:
        return int(FEATURE_DIMENSION - self.source_nuisance_rank)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        sources: Sequence[object],
        *,
        source_order: Sequence[str] | None = None,
    ) -> "CRSTGeometry":
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIMENSION:
            raise ValueError("CRST geometry requires an (n,28) feature matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("CRST geometry features must be finite")
        labels = np.asarray(list(map(str, sources)), dtype=str)
        if labels.shape != (matrix.shape[0],):
            raise ValueError("CRST geometry label count changed")
        requested = tuple(source_order or sorted(set(labels.tolist())))
        order = _source_order(labels, requested)

        center = np.median(matrix, axis=0)
        raw_scale = MAD_CONSISTENCY * np.median(
            np.abs(matrix - center[None, :]), axis=0
        )
        scale = np.maximum(raw_scale, ROBUST_SCALE_FLOOR)
        standardized = (matrix - center[None, :]) / scale[None, :]
        standardized_centers = np.stack(
            [np.mean(standardized[labels == source], axis=0) for source in order]
        )
        within = standardized.copy()
        for source_index, source in enumerate(order):
            within[labels == source] -= standardized_centers[source_index]
        estimator = LedoitWolf(assume_centered=True).fit(within)
        covariance = np.asarray(estimator.covariance_, dtype=np.float64)
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        floored = np.maximum(eigenvalues, WHITENING_EIGENVALUE_FLOOR)
        whitener = (eigenvectors * (1.0 / np.sqrt(floored))[None, :]) @ eigenvectors.T
        whitened_centers = standardized_centers @ whitener
        pooled_center = np.mean(whitened_centers, axis=0)
        contrasts = whitened_centers - pooled_center[None, :]
        basis = _row_span_basis(contrasts, FEATURE_DIMENSION)
        arrays = (center, scale, covariance, eigenvalues, whitener, whitened_centers, pooled_center, basis)
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise RuntimeError("Nonfinite CRST covariance geometry")
        return cls(
            coordinate_center=center,
            coordinate_scale=scale,
            covariance=covariance,
            covariance_eigenvalues=eigenvalues,
            whitener=whitener,
            source_order=order,
            whitened_source_centers=whitened_centers,
            pooled_whitened_center=pooled_center,
            source_nuisance_basis=basis,
            shrinkage=float(estimator.shrinkage_),
            robust_scale_floor_hit_count=int(np.sum(raw_scale < ROBUST_SCALE_FLOOR)),
        )

    def represent(self, features: np.ndarray) -> FloatArray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIMENSION:
            raise ValueError("CRST representation requires (n,28) features")
        standardized = (
            (matrix - self.coordinate_center[None, :])
            / self.coordinate_scale[None, :]
        )
        whitened = standardized @ self.whitener
        residual = whitened - self.pooled_whitened_center[None, :]
        if self.source_nuisance_basis.shape[0]:
            residual = residual - (
                residual @ self.source_nuisance_basis.T
            ) @ self.source_nuisance_basis
        if not np.all(np.isfinite(residual)):
            raise RuntimeError("Nonfinite CRST representation")
        return residual

    def score(self, features: np.ndarray) -> FloatArray:
        representation = self.represent(features)
        return np.sum(representation * representation, axis=1)

    def audit(self) -> dict[str, object]:
        eigenvalues = np.asarray(self.covariance_eigenvalues, dtype=np.float64)
        return {
            "feature_dimension": FEATURE_DIMENSION,
            "source_nuisance_rank": self.source_nuisance_rank,
            "projected_effective_dimension": self.effective_dimension,
            "source_order": list(self.source_order),
            "robust_scale_floor": ROBUST_SCALE_FLOOR,
            "robust_scale_floor_hit_count": self.robust_scale_floor_hit_count,
            "whitening_eigenvalue_floor": WHITENING_EIGENVALUE_FLOOR,
            "covariance_eigenvalue_min": float(np.min(eigenvalues)),
            "covariance_eigenvalue_max": float(np.max(eigenvalues)),
            "covariance_eigenvalues": eigenvalues.tolist(),
            "ledoit_wolf_shrinkage": self.shrinkage,
            "all_covariance_quantities_finite": bool(
                all(
                    np.all(np.isfinite(value))
                    for value in (
                        self.covariance,
                        self.covariance_eigenvalues,
                        self.whitener,
                        self.source_nuisance_basis,
                    )
                )
            ),
        }


def strict_exceedance(scores: np.ndarray, threshold: float) -> NDArray[np.bool_]:
    values = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(values)) or not math.isfinite(float(threshold)):
        raise ValueError("Strict thresholding requires finite values")
    return values > float(threshold)


def fit_real_threshold(
    scores: np.ndarray,
    sources: Sequence[object],
    source_order: Sequence[str],
    *,
    probability: float = THRESHOLD_PROBABILITY,
) -> dict[str, object]:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(list(map(str, sources)), dtype=str)
    if values.ndim != 1 or labels.shape != values.shape or not np.all(np.isfinite(values)):
        raise ValueError("Threshold scores and labels must be aligned and finite")
    quantiles: dict[str, float] = {}
    for source in source_order:
        selected = values[labels == str(source)]
        if selected.size == 0:
            raise ValueError(f"Missing threshold source: {source}")
        quantiles[str(source)] = float(
            np.quantile(selected, probability, method="higher")
        )
    return {
        "probability": float(probability),
        "method": "higher",
        "per_source_higher_quantile": quantiles,
        "aggregation": "maximum",
        "threshold": float(max(quantiles.values())),
        "comparison": "strict_greater_than_ties_are_normal",
    }


def _rate_record(scores: np.ndarray, threshold: float) -> dict[str, object]:
    flags = strict_exceedance(scores, threshold)
    count = int(np.sum(flags))
    total = int(flags.size)
    return {
        "exceedance_count": count,
        "total": total,
        "fpr": float(count / total),
        "wilson_95": full.wilson_interval(count, total),
    }


def evaluate_no_go(
    *,
    shift_max_error: float,
    effective_dimension: int,
    heldout_overall_fpr: float,
    heldout_source_fpr: Mapping[str, float],
    loso_fpr: Mapping[str, float],
    rotation_auc: float,
    rotation_paired_medians: Mapping[str, float],
    jpeg95_fpr: float,
    resize0875_fpr: float,
    covariance_finite: bool = True,
) -> dict[str, object]:
    criteria = {
        "cyclic_shift_max_error_at_most_1e_10": float(shift_max_error)
        <= SHIFT_INVARIANCE_TOLERANCE,
        "effective_dimension_at_least_8": int(effective_dimension) >= 8,
        "all_covariance_quantities_finite": bool(covariance_finite),
        "heldout_overall_fpr_at_most_0_05": float(heldout_overall_fpr) <= 0.05,
        "all_heldout_source_fpr_at_most_0_10": all(
            float(value) <= 0.10 for value in heldout_source_fpr.values()
        ),
        "all_post_predictor_loso_fpr_at_most_0_10": all(
            float(value) <= 0.10 for value in loso_fpr.values()
        ),
        "rotation_pooled_auc_at_least_0_80": float(rotation_auc) >= 0.80,
        "all_rotation_source_paired_medians_strictly_positive": all(
            float(value) > 0.0 for value in rotation_paired_medians.values()
        ),
        "jpeg95_fpr_at_most_0_15": float(jpeg95_fpr) <= 0.15,
        "resize0875_fpr_at_most_0_15": float(resize0875_fpr) <= 0.15,
    }
    passed = all(criteria.values())
    return {
        "decision": "GO" if passed else "NO_GO",
        "all_frozen_criteria_met": passed,
        "criteria": criteria,
        "rule": "any_failed_criterion_is_NO_GO_no_coordinate_or_lag_changes",
    }


def reproducibility_snapshot() -> dict[str, object]:
    """Hash only the three exploratory CRST definition files.

    These hashes are a result-side reproducibility snapshot.  They are not
    registered parents and cannot amend or satisfy the formal CIMC lock.
    """

    observed: dict[str, str] = {}
    for relative in REPRODUCIBILITY_FILES:
        digest = hashlib.sha256()
        with (PROJECT_ROOT / relative).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        observed[relative] = digest.hexdigest()
    return {
        "files_sha256": observed,
        "scope": "exploratory_CRST_reproducibility_only",
        "registered_in_or_added_to_formal_CIMC_lock": False,
    }


def validate_screen_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"path", "source", "role", "role_rank", "content_sha256"}
    missing = required - set(frame)
    if missing:
        raise full.ProtocolViolation(
            f"CRST screen manifest lacks columns: {sorted(missing)}"
        )
    result = frame.copy()
    result["source"] = result["source"].astype(str)
    result["role"] = result["role"].astype(str)
    result["role_rank"] = pd.to_numeric(result["role_rank"], errors="raise").astype(int)
    result["content_sha256"] = (
        result["content_sha256"].astype(str).str.strip().str.casefold()
    )
    if set(result["source"]) != set(full.SOURCES):
        raise full.ProtocolViolation("CRST screen manifest source set changed")
    if set(result["role"]) != set(SCREEN_ROLE_COUNTS):
        raise full.ProtocolViolation("CRST screen manifest role set changed")
    if (~result["content_sha256"].str.fullmatch(r"[0-9a-f]{64}")).any():
        raise full.ProtocolViolation("CRST manifest contains malformed content hashes")
    if result["content_sha256"].duplicated().any():
        raise full.ProtocolViolation("CRST manifest repeats exact image content")
    for source in full.SOURCES:
        for role, count in SCREEN_ROLE_COUNTS.items():
            block = result.loc[
                result["source"].eq(source) & result["role"].eq(role)
            ].sort_values("role_rank", kind="mergesort")
            if len(block) != count or block["role_rank"].tolist() != list(range(count)):
                raise full.ProtocolViolation(
                    f"CRST fixed prefix changed for {source}/{role}"
                )
    return result.reset_index(drop=True)


def _ordered_role_block(manifest: pd.DataFrame, role: str) -> pd.DataFrame:
    blocks = []
    for source in full.SOURCES:
        block = manifest.loc[
            manifest["source"].eq(source) & manifest["role"].eq(role)
        ].sort_values("role_rank", kind="mergesort")
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def build_cache_indices(
    manifest: pd.DataFrame,
    *,
    cache_root: Path,
    checkpoint_sha256: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Strictly load each required artifact once and retain only its q-map."""

    root = Path(cache_root).resolve()
    indices: dict[str, pd.DataFrame] = {}
    stage_counts: dict[str, int] = {}
    fingerprints: list[str] = []
    for stage in REQUIRED_STAGES:
        metadata = _ordered_role_block(manifest, stage.role)
        runtime_identity = full.variant_runtime_identity(stage.variant)
        records: list[dict[str, object]] = []
        for record in metadata.to_dict("records"):
            fingerprint = full.artifact_fingerprint(
                record, runtime_identity, str(checkpoint_sha256)
            )
            path = full.artifact_path(root, fingerprint).resolve()
            if root != path and root not in path.parents:
                raise full.ProtocolViolation("CRST cache path escaped its root")
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required CRST raw cache artifact is absent: {fingerprint}"
                )
            artifact = full.load_raw_artifact(path, fingerprint)
            records.append(
                {
                    "path": record["path"],
                    "source": record["source"],
                    "role": record["role"],
                    "role_rank": int(record["role_rank"]),
                    "content_sha256": record["content_sha256"],
                    "variant": stage.variant.name,
                    "artifact_fingerprint": fingerprint,
                    "q_map": np.asarray(artifact["q"], dtype=np.float32).copy(),
                }
            )
            fingerprints.append(fingerprint)
        frame = pd.DataFrame(records)
        indices[stage.key] = frame
        stage_counts[stage.key] = len(frame)
    if len(fingerprints) != len(set(fingerprints)):
        raise full.ProtocolViolation("CRST required cache stages repeat a fingerprint")
    return indices, {
        "cache_only": True,
        "strict_artifact_load_count": len(fingerprints),
        "cache_artifact_count": len(fingerprints),
        "unique_fingerprint_count": len(set(fingerprints)),
        "stage_artifact_counts": stage_counts,
        "all_artifacts_fingerprint_reconstructed_and_strictly_loaded": True,
    }


def _fit_affine(index: pd.DataFrame, source_order: Sequence[str]) -> object:
    """Streaming-equivalent source-balanced nine-band affine calibration."""

    labels = index["source"].astype(str).to_numpy()
    order = _source_order(labels, source_order)
    pixels = None
    source_means: list[FloatArray] = []
    for source in order:
        sums = np.zeros(9, dtype=np.float64)
        count = 0
        for q in index.loc[index["source"].astype(str).eq(source), "q_map"]:
            array = np.asarray(q, dtype=np.float64)
            pixels = int(array.shape[-2] * array.shape[-1])
            sums += np.sum(array, axis=(-2, -1), dtype=np.float64)
            count += 1
        source_means.append(sums / float(count * int(pixels)))
    center = np.mean(np.stack(source_means), axis=0)
    source_second: list[FloatArray] = []
    for source in order:
        sums = np.zeros(9, dtype=np.float64)
        count = 0
        for q in index.loc[index["source"].astype(str).eq(source), "q_map"]:
            difference = np.asarray(q, dtype=np.float64) - center[:, None, None]
            sums += np.sum(difference * difference, axis=(-2, -1), dtype=np.float64)
            count += 1
        source_second.append(sums / float(count * int(pixels)))
    scale = np.maximum(np.sqrt(np.mean(np.stack(source_second), axis=0)), 1e-8)
    module = __import__(
        "cyclo_pilot.conditional_innovation_cone", fromlist=["ResidualScaleCalibrator"]
    )
    return module.ResidualScaleCalibrator(
        center=center, scale=scale, source_order=tuple(order), floor=1e-8
    )


def _feature_frame(index: pd.DataFrame, calibrator: object) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in index.to_dict("records"):
        z = calibrator.transform(np.asarray(record["q_map"], dtype=np.float64))
        features = extract_structured_features(z)
        row: dict[str, object] = {
            "source": str(record["source"]),
            "role": str(record["role"]),
            "role_rank": int(record["role_rank"]),
            "content_sha256": str(record["content_sha256"]),
            "variant": str(record["variant"]),
        }
        row.update(dict(zip(FEATURE_NAMES, map(float, features))))
        rows.append(row)
    result = pd.DataFrame(rows)
    if not np.all(np.isfinite(result[list(FEATURE_NAMES)].to_numpy(np.float64))):
        raise RuntimeError("Nonfinite CRST feature frame")
    return result


def _matrix(frame: pd.DataFrame) -> FloatArray:
    return frame[list(FEATURE_NAMES)].to_numpy(np.float64)


def _assert_pairing(original: pd.DataFrame, variant: pd.DataFrame) -> None:
    keys = ("source", "role", "role_rank", "content_sha256")
    if len(original) != len(variant) or any(
        original[key].astype(str).tolist() != variant[key].astype(str).tolist()
        for key in keys
    ):
        raise full.ProtocolViolation("CRST paired cache rows changed order or identity")


def _source_rate_records(
    scores: FloatArray, labels: np.ndarray, threshold: float
) -> dict[str, dict[str, object]]:
    return {
        source: _rate_record(scores[labels == source], threshold)
        for source in full.SOURCES
        if np.any(labels == source)
    }


def analyze_indices(
    indices: Mapping[str, pd.DataFrame], protocol: Mapping[str, Any]
) -> dict[str, object]:
    del protocol  # the fixed pilot uses the locked parent only for cache identity
    shift_audit = feature_shift_invariance_audit()
    calibrator = _fit_affine(indices["scale_original"], full.SOURCES)

    scale_features = _feature_frame(indices["scale_original"], calibrator)
    geometry = CRSTGeometry.fit(
        _matrix(scale_features),
        scale_features["source"].astype(str).tolist(),
        source_order=full.SOURCES,
    )
    geometry_audit = geometry.audit()

    predictor_features = _feature_frame(indices["predictor_original"], calibrator)
    predictor_scores = geometry.score(_matrix(predictor_features))
    predictor_labels = predictor_features["source"].astype(str).to_numpy()
    threshold_record = fit_real_threshold(
        predictor_scores, predictor_labels, full.SOURCES
    )
    threshold = float(threshold_record["threshold"])

    direction_features = _feature_frame(indices["direction_original"], calibrator)
    direction_scores = geometry.score(_matrix(direction_features))
    direction_labels = direction_features["source"].astype(str).to_numpy()
    heldout = {
        "role": "direction_original_untouched_by_global_geometry_and_threshold",
        "overall": _rate_record(direction_scores, threshold),
        "by_source": _source_rate_records(direction_scores, direction_labels, threshold),
    }

    loso: dict[str, object] = {}
    for heldout_source in full.SOURCES:
        training_sources = tuple(
            source for source in full.SOURCES if source != heldout_source
        )
        scale_index = indices["scale_original"].loc[
            ~indices["scale_original"]["source"].astype(str).eq(heldout_source)
        ].reset_index(drop=True)
        fold_calibrator = _fit_affine(scale_index, training_sources)
        fold_scale = _feature_frame(scale_index, fold_calibrator)
        fold_geometry = CRSTGeometry.fit(
            _matrix(fold_scale),
            fold_scale["source"].astype(str).tolist(),
            source_order=training_sources,
        )
        predictor_index = indices["predictor_original"].loc[
            ~indices["predictor_original"]["source"].astype(str).eq(heldout_source)
        ].reset_index(drop=True)
        fold_predictor = _feature_frame(predictor_index, fold_calibrator)
        fold_predictor_scores = fold_geometry.score(_matrix(fold_predictor))
        fold_threshold = fit_real_threshold(
            fold_predictor_scores,
            fold_predictor["source"].astype(str).to_numpy(),
            training_sources,
        )
        test_index = indices["direction_original"].loc[
            indices["direction_original"]["source"].astype(str).eq(heldout_source)
        ].reset_index(drop=True)
        fold_test = _feature_frame(test_index, fold_calibrator)
        fold_scores = fold_geometry.score(_matrix(fold_test))
        loso[heldout_source] = {
            "training_sources": list(training_sources),
            "affine_geometry_and_threshold_exclude_heldout_source": True,
            "predictor_checkpoint_remains_globally_real_trained": True,
            "not_a_predictor_training_loso_claim": True,
            "geometry": fold_geometry.audit(),
            "threshold": fold_threshold,
            "heldout_direction_original": _rate_record(
                fold_scores, float(fold_threshold["threshold"])
            ),
        }

    intervention_original = _feature_frame(
        indices["intervention_original"], calibrator
    )
    intervention_rotation = _feature_frame(
        indices["intervention_rotation_gate"], calibrator
    )
    _assert_pairing(intervention_original, intervention_rotation)
    original_scores = geometry.score(_matrix(intervention_original))
    rotation_scores = geometry.score(_matrix(intervention_rotation))
    intervention_labels = intervention_original["source"].astype(str).to_numpy()
    rotation_auc = float(
        roc_auc_score(
            np.concatenate((np.zeros(len(original_scores)), np.ones(len(rotation_scores)))),
            np.concatenate((original_scores, rotation_scores)),
        )
    )
    rotation_source_auc: dict[str, float] = {}
    rotation_medians: dict[str, float] = {}
    for source in full.SOURCES:
        selected = intervention_labels == source
        rotation_source_auc[source] = float(
            roc_auc_score(
                np.concatenate((np.zeros(np.sum(selected)), np.ones(np.sum(selected)))),
                np.concatenate((original_scores[selected], rotation_scores[selected])),
            )
        )
        rotation_medians[source] = float(
            np.median(rotation_scores[selected] - original_scores[selected])
        )
    rotation = {
        "role": "exploratory_paired_input_domain_rotation_positive_control",
        "pooled_auroc": rotation_auc,
        "per_source_auroc": rotation_source_auc,
        "per_source_paired_median_score_change": rotation_medians,
        "positive_source_paired_median_count": int(
            sum(value > 0.0 for value in rotation_medians.values())
        ),
    }

    reference_original = _feature_frame(indices["reference_original"], calibrator)
    reference_jpeg = _feature_frame(indices["reference_jpeg95"], calibrator)
    reference_resize = _feature_frame(indices["reference_resize0875"], calibrator)
    _assert_pairing(reference_original, reference_jpeg)
    _assert_pairing(reference_original, reference_resize)
    reference_labels = reference_original["source"].astype(str).to_numpy()
    reference_scores = geometry.score(_matrix(reference_original))
    jpeg_scores = geometry.score(_matrix(reference_jpeg))
    resize_scores = geometry.score(_matrix(reference_resize))

    def stress_record(scores: FloatArray) -> dict[str, object]:
        differences = scores - reference_scores
        return {
            "overall": _rate_record(scores, threshold),
            "by_source": _source_rate_records(scores, reference_labels, threshold),
            "per_source_paired_median_score_change": {
                source: float(np.median(differences[reference_labels == source]))
                for source in full.SOURCES
            },
        }

    benign = {
        "exploratory_paired_stress_not_used_to_fit_geometry_or_threshold": True,
        "original": {
            "overall": _rate_record(reference_scores, threshold),
            "by_source": _source_rate_records(reference_scores, reference_labels, threshold),
        },
        "jpeg95": stress_record(jpeg_scores),
        "resize0875": stress_record(resize_scores),
    }

    loso_fpr = {
        source: float(record["heldout_direction_original"]["fpr"])
        for source, record in loso.items()
    }
    decision = evaluate_no_go(
        shift_max_error=float(shift_audit["maximum_abs_error"]),
        effective_dimension=geometry.effective_dimension,
        covariance_finite=bool(geometry_audit["all_covariance_quantities_finite"]),
        heldout_overall_fpr=float(heldout["overall"]["fpr"]),
        heldout_source_fpr={
            source: float(record["fpr"])
            for source, record in heldout["by_source"].items()
        },
        loso_fpr=loso_fpr,
        rotation_auc=rotation_auc,
        rotation_paired_medians=rotation_medians,
        jpeg95_fpr=float(benign["jpeg95"]["overall"]["fpr"]),
        resize0875_fpr=float(benign["resize0875"]["overall"]["fpr"]),
    )
    return {
        "decision": decision,
        "feature_definition": {
            "dimension": FEATURE_DIMENSION,
            "names": list(FEATURE_NAMES),
            "z_clip": list(Z_CLIP),
            "per_band_spatial_demean": True,
            "autocorrelation_lags": list(AUTOCORRELATION_LAGS),
            "adjacent_scale_shifts": list(ADJACENT_SCALE_SHIFTS),
            "polyphase_periods": list(POLYPHASE_PERIODS),
            "polyphase_ratio": "non_dc_dft_energy/(dc_dft_energy+1e-12)",
            "coordinates_removed_or_reweighted_after_results": 0,
            "cyclic_shift_audit": shift_audit,
        },
        "affine_calibration": {
            "source_order": list(calibrator.source_order),
            "center": np.asarray(calibrator.center, dtype=float).tolist(),
            "scale": np.asarray(calibrator.scale, dtype=float).tolist(),
        },
        "global_geometry": geometry_audit,
        "threshold_calibration": threshold_record,
        "untouched_real_gate": heldout,
        "post_predictor_calibration_loso": loso,
        "rotation_positive_control": rotation,
        "benign_stress": benign,
    }


def run_pilot(
    *, protocol_path: Path, manifest_path: Path, cache_root: Path
) -> dict[str, object]:
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    full.validate_locked_protocol(protocol)
    manifest = validate_screen_manifest(pd.read_csv(manifest_path))
    indices, cache_audit = build_cache_indices(
        manifest,
        cache_root=cache_root,
        checkpoint_sha256=str(protocol["parents"]["predictor_sha256"]),
    )
    analysis = analyze_indices(indices, protocol)
    return {
        "mode": MODE,
        "protocol": {
            "parent": str(protocol_path),
            "parent_canonical_sha256_excluding_self": full.canonical_protocol_sha256(protocol),
            "parent_locked": protocol.get("locked") is True,
            "fixed_pilot_definition": str(PROJECT_ROOT / "CRST_PILOT_V0_PROTOCOL.md"),
            "formal_cimc_protocol_or_runner_modified": False,
        },
        "reproducibility_snapshot": reproducibility_snapshot(),
        "inputs": {
            "screen_manifest": str(manifest_path),
            "manifest_rows": int(len(manifest)),
            "cache_root": str(cache_root),
            "data_roles": {key: int(len(value)) for key, value in indices.items()},
        },
        "safety_boundary": {
            **cache_audit,
            "source_path_column_used_only_as_opaque_metadata": True,
            "source_images_opened_or_hashed": 0,
            "predictor_checkpoint_opened_or_hashed": False,
            "predictor_loads": 0,
            "model_forward_passes": 0,
            "fake_accesses": 0,
            "genimage_accesses": 0,
            "chameleon_accesses": 0,
            "fake_genimage_chameleon_accesses": 0,
        },
        "analysis": analysis,
    }


def write_report(path: Path, result: Mapping[str, object]) -> None:
    analysis = result["analysis"]
    decision = analysis["decision"]
    heldout = analysis["untouched_real_gate"]
    rotation = analysis["rotation_positive_control"]
    benign = analysis["benign_stress"]
    geometry = analysis["global_geometry"]
    loso = analysis["post_predictor_calibration_loso"]
    shift = analysis["feature_definition"]["cyclic_shift_audit"]
    failed_criteria = sorted(
        name for name, passed in decision["criteria"].items() if not passed
    )
    lines = [
        "# CRST-Pilot-v0 cache-only real result",
        "",
        "No source image, predictor, model forward, fake, GenImage, or Chameleon was accessed.",
        "",
        f"Frozen decision: `{decision['decision']}`.",
        f"All criteria met: `{decision['all_frozen_criteria_met']}`.",
        f"Cyclic-shift maximum absolute feature error: "
        f"`{shift['maximum_abs_error']:.12g}` (limit `{shift['tolerance']:.12g}`).",
        f"Failed frozen criteria: `{json.dumps(failed_criteria)}`.",
        "",
        "## Null calibration",
        "",
        f"Projected effective dimension: `{geometry['projected_effective_dimension']}`; "
        f"source nuisance rank: `{geometry['source_nuisance_rank']}`.",
        f"Covariance eigenvalue range: `[{geometry['covariance_eigenvalue_min']:.9g}, "
        f"{geometry['covariance_eigenvalue_max']:.9g}]`.",
        "",
        "## Fixed gates",
        "",
        f"Untouched direction-real overall FPR: `{heldout['overall']['fpr']:.6f}`.",
        f"Untouched direction-real source FPR: `"
        f"{json.dumps({k: v['fpr'] for k, v in heldout['by_source'].items()}, sort_keys=True)}`.",
        f"Post-predictor calibration LOSO FPR: `"
        f"{json.dumps({k: v['heldout_direction_original']['fpr'] for k, v in loso.items()}, sort_keys=True)}`.",
        f"Rotation pooled AUROC: `{rotation['pooled_auroc']:.6f}`.",
        f"Rotation paired medians: `"
        f"{json.dumps(rotation['per_source_paired_median_score_change'], sort_keys=True)}`.",
        f"JPEG95 / resize0875 FPR: `{benign['jpeg95']['overall']['fpr']:.6f}` / "
        f"`{benign['resize0875']['overall']['fpr']:.6f}`.",
        "",
        "## Criterion audit",
        "",
        f"`{json.dumps(decision['criteria'], sort_keys=True)}`",
        "",
        "## Reproducibility snapshot",
        "",
        f"`{json.dumps(result['reproducibility_snapshot']['files_sha256'], sort_keys=True)}`",
        "",
        "These hashes are exploratory CRST bookkeeping and are not part of the formal CIMC lock.",
        "",
        "This exploratory result cannot alter CIMC-D0-v1.1 or unlock fake evaluation.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result = run_pilot(
        protocol_path=Path(args.protocol),
        manifest_path=Path(args.manifest),
        cache_root=Path(args.cache),
    )
    full.write_json(output / "crst_pilot_metrics.json", result)
    write_report(output / "crst_pilot_report.md", result)


if __name__ == "__main__":
    main()
