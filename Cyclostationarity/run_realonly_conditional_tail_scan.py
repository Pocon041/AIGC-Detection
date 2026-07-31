"""Frozen real-only CITS runner.

No downstream score manifest is parsed until every real-only gate has passed.
Use ``--real-only`` to stop at that boundary intentionally.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from cyclo_pilot.conditional_tail_scan import (
    ConditionalTailScanner,
    FixedRealMAD,
    PatchFeatureSet,
    ResidualMapSample,
    TailScanConfig,
    extract_patch_features,
    load_full_map_predictor_checkpoint,
)


OFFSETS = ((0, 0), (0, 4), (4, 0), (4, 4))
SCORE = "CITS"
REAL_ROLES = (
    "predictor_gate",
    "density_reference",
    "patch_calibration",
    "threshold_calibration",
    "heldout_gate",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_protocol(path: Path) -> dict[str, object]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not protocol.get("locked") or protocol.get("short_name") != "realonly_cits":
        raise RuntimeError("CITS protocol is not the locked realonly_cits protocol")
    return protocol


def verify_real_parents(protocol: Mapping[str, object], project_root: Path) -> None:
    for parent in protocol["parents"]:
        path = resolve_path(project_root, str(parent["path"]))
        observed = sha256_file(path)
        if observed.lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Parent hash mismatch: {path}")


def verify_frozen_definition(protocol: Mapping[str, object]) -> None:
    preprocessing = protocol["preprocessing"]
    residual = protocol["residual_definition"]
    density = protocol["conditional_density"]
    if int(preprocessing["border_crop_pixels_each_side"]) != 32:
        raise RuntimeError("CITS border is not frozen to 32")
    if tuple(preprocessing["patch"][key] for key in ("height", "width")) != (16, 16):
        raise RuntimeError("CITS patch is not frozen to 16x16")
    if tuple(tuple(row) for row in preprocessing["offsets_yx"]) != OFFSETS:
        raise RuntimeError("CITS offsets changed")
    if float(residual["epsilon"]) != 1e-8:
        raise RuntimeError("CITS epsilon changed")
    if float(residual["squared_residual_clip_upper"]) != 16.0:
        raise RuntimeError("CITS residual clip changed")
    if int(density["context_bins"]["bins_per_source"]) != 4:
        raise RuntimeError("CITS context quartiles changed")
    if list(density["context_bins"]["quantiles"]) != [0.25, 0.5, 0.75]:
        raise RuntimeError("CITS context quantiles changed")
    if list(density["context_approximation_feature_indices"]) != [0, 3, 6]:
        raise RuntimeError("CITS context approximation levels changed")
    if float(residual["mad_floor"]) != 1e-8:
        raise RuntimeError("CITS MAD floor changed")
    if int(
        density["reference_gate"]
        ["minimum_density_reference_patch_vectors_per_source_context_bin"]
    ) != 5000:
        raise RuntimeError("CITS density-reference count gate changed")
    if int(
        protocol["empirical_null"]["calibration_count_gate"]
        ["minimum_calibration_distances_per_pool"]
    ) != 1000:
        raise RuntimeError("CITS empirical-calibration count gate changed")
    if float(protocol["threshold"]["per_source_quantile"]) != 0.95:
        raise RuntimeError("CITS threshold quantile changed")
    offset_gate = protocol["offset_gate"]
    if float(offset_gate["spearman"]["minimum_over_all_15_comparisons_at_least"]) != 0.90:
        raise RuntimeError("CITS offset correlation gate changed")
    if float(
        offset_gate["location_difference"]
        ["maximum_over_all_15_comparisons_at_most"]
    ) != 0.25:
        raise RuntimeError("CITS offset location gate changed")
    real_gate = protocol["real_only_gate"]["pass"]
    if (
        float(real_gate["source_balanced_overall_false_positive_rate_at_most"])
        != 0.05
        or float(real_gate["each_source_false_positive_rate_at_most"]) != 0.10
        or float(real_gate["leave_one_source_out_false_positive_rate_at_most"])
        != 0.10
    ):
        raise RuntimeError("CITS heldout FPR gate changed")


def validate_real_manifest(
    manifest: pd.DataFrame,
    protocol: Mapping[str, object],
) -> list[str]:
    required = {
        "path", "source", "role", "label", "content_sha256", "selection_order"
    }
    missing = required - set(manifest)
    if missing:
        raise RuntimeError(f"Real manifest missing columns: {sorted(missing)}")
    if not manifest["label"].astype(str).str.casefold().eq("real").all():
        raise RuntimeError("Real manifest contains a non-real row")
    if manifest["path"].astype(str).str.casefold().duplicated().any():
        raise RuntimeError("Real manifest contains duplicate paths")
    if manifest["content_sha256"].astype(str).duplicated().any():
        raise RuntimeError("Real manifest contains duplicate content hashes")
    sources = [str(value) for value in protocol["data"]["sources"]]
    if set(manifest["source"].astype(str)) != set(sources):
        raise RuntimeError("Real manifest source set changed")
    expected = protocol["data"]["roles_per_source"]
    observed = manifest.groupby(["source", "role"]).size()
    for source in sources:
        for role in REAL_ROLES:
            count = int(observed.get((source, role), 0))
            if count != int(expected[role]):
                raise RuntimeError(f"Count mismatch for {source}/{role}: {count}")
    return sources


def artifact_key(row: Mapping[str, object]) -> str:
    payload = (
        f"{str(row['path']).casefold()}|{row['content_sha256']}|"
        f"{row['source']}|{row['role']}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def artifact_path(cache_root: Path, row: Mapping[str, object]) -> Path:
    return cache_root / str(row["role"]) / f"{artifact_key(row)}.npz"


def extract_image_artifact(path: Path, predictor: object) -> dict[str, np.ndarray]:
    """Decode one explicitly supplied path and return aligned full-map artifacts."""

    import torch

    csd = importlib.import_module("cyclo_pilot.csd")
    luma = csd.load_luma_center_crop(path, resolution=256)
    bands = csd.swt_subbands(luma, csd.CSDPatchConfig(resolution=256))
    names = tuple(row[0] for row in bands)
    if names != predictor.subband_names:
        raise RuntimeError("SWT subband order changed")
    start = predictor.source_start
    stop = 256 - start
    contexts = np.stack(
        [row[1][start:stop, start:stop] for row in bands]
    ).astype(np.float32)
    targets = np.stack(
        [row[2][start:stop, start:stop] for row in bands]
    ).astype(np.float32)
    context_tensor = torch.from_numpy(contexts[:, None]).to(predictor.device)
    subbands = torch.arange(9, dtype=torch.int64, device=predictor.device)
    with torch.inference_mode():
        predicted_mean, _ = predictor.model(context_tensor, subbands)
    radius = int(predictor.model.receptive_radius)
    valid = np.s_[..., radius:-radius, radius:-radius]
    predicted = predicted_mean[valid].float().cpu().numpy()
    target = targets[valid]
    residual = target - predicted
    context = np.stack(
        [
            row[1][
                predictor.evaluation_border:-predictor.evaluation_border,
                predictor.evaluation_border:-predictor.evaluation_border,
            ]
            for row in bands
        ]
    ).astype(np.float32)
    target_mean = (
        predictor.model.target_mean.detach().cpu().numpy().astype(np.float64)
    )
    if residual.shape != (9, 192, 192) or context.shape != residual.shape:
        raise RuntimeError(f"Unexpected aligned map shape: {residual.shape}")
    return {
        "residual": residual.astype(np.float32),
        "context": context,
        "conditional_mse": np.mean(residual.astype(np.float64) ** 2, axis=(1, 2)),
        "unconditional_mse": np.mean(
            (target.astype(np.float64) - target_mean[:, None, None]) ** 2,
            axis=(1, 2),
        ),
    }


def write_artifact(path: Path, row: Mapping[str, object], artifact: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        fingerprint=np.asarray(artifact_key(row)),
        residual=artifact["residual"],
        context=artifact["context"],
        conditional_mse=artifact["conditional_mse"],
        unconditional_mse=artifact["unconditional_mse"],
    )
    temporary.replace(path)


def load_artifact(path: Path, row: Mapping[str, object]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["fingerprint"].item()) != artifact_key(row):
            raise RuntimeError(f"Stale artifact fingerprint: {path}")
        output = {
            name: saved[name].copy()
            for name in ("residual", "context", "conditional_mse", "unconditional_mse")
        }
    if output["residual"].shape != (9, 192, 192):
        raise RuntimeError(f"Corrupt artifact map shape: {path}")
    return output


def ensure_artifacts(
    metadata: pd.DataFrame,
    predictor: object,
    cache_root: Path,
    output: Path,
    stage: str,
) -> dict[str, int]:
    created = reused = repaired = 0
    failures: list[dict[str, str]] = []
    records = metadata.to_dict("records")
    for index, row in enumerate(records, 1):
        cache = artifact_path(cache_root, row)
        try:
            if cache.exists():
                try:
                    load_artifact(cache, row)
                    reused += 1
                except Exception:
                    artifact = extract_image_artifact(Path(str(row["path"])), predictor)
                    write_artifact(cache, row, artifact)
                    repaired += 1
            else:
                artifact = extract_image_artifact(Path(str(row["path"])), predictor)
                write_artifact(cache, row, artifact)
                created += 1
        except Exception as error:  # explicit audit; never drop a failed image
            failures.append({"path": str(row["path"]), "error": repr(error)})
        if index % 32 == 0 or index == len(records):
            print(
                f"  {stage}: {index}/{len(records)} "
                f"(created={created}, reused={reused}, repaired={repaired}, "
                f"failed={len(failures)})",
                flush=True,
            )
    audit = {
        "stage": stage,
        "expected": int(len(metadata)),
        "created": created,
        "reused": reused,
        "repaired": repaired,
        "failed": len(failures),
        "failures": failures,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{stage}_extraction_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if failures or created + reused + repaired != len(metadata):
        raise RuntimeError(f"{stage}: {len(failures)} image extractions failed")
    return {
        key: int(audit[key])
        for key in ("expected", "created", "reused", "repaired", "failed")
    }


def artifact_sample(cache_root: Path, row: Mapping[str, object]) -> ResidualMapSample:
    artifact = load_artifact(artifact_path(cache_root, row), row)
    return ResidualMapSample(
        artifact["residual"], artifact["context"], already_cropped=True
    )


class ArtifactSamples(Sequence[ResidualMapSample]):
    def __init__(self, metadata: pd.DataFrame, cache_root: Path) -> None:
        self.rows = metadata.to_dict("records")
        self.cache_root = cache_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> ResidualMapSample:
        return artifact_sample(self.cache_root, self.rows[index])


def fit_exact_global_mad(
    metadata: pd.DataFrame,
    cache_root: Path,
    work_root: Path,
    floor: float,
) -> FixedRealMAD:
    """Exact pooled coordinate median/MAD with one-subband peak storage."""

    rows = metadata.to_dict("records")
    if not rows:
        raise RuntimeError("Density reference is empty")
    pixels_per_image = 192 * 192
    total = len(rows) * pixels_per_image
    center = np.empty(9, dtype=np.float64)
    scale = np.empty(9, dtype=np.float64)
    work_root.mkdir(parents=True, exist_ok=True)
    scratch_paths = [
        work_root / f"mad_subband_{subband}.float32" for subband in range(9)
    ]
    values = [
        np.memmap(path, mode="w+", dtype=np.float32, shape=(total,))
        for path in scratch_paths
    ]
    cursor = 0
    for row in rows:
        residual = load_artifact(artifact_path(cache_root, row), row)["residual"]
        for subband in range(9):
            values[subband][cursor:cursor + pixels_per_image] = residual[
                subband
            ].reshape(-1)
        cursor += pixels_per_image
    for subband in range(9):
        values[subband].flush()
        center[subband] = float(
            np.median(values[subband], overwrite_input=True)
        )

    cursor = 0
    for row in rows:
        residual = load_artifact(artifact_path(cache_root, row), row)["residual"]
        for subband in range(9):
            values[subband][cursor:cursor + pixels_per_image] = np.abs(
                residual[subband].reshape(-1) - center[subband]
            )
        cursor += pixels_per_image
    for subband in range(9):
        values[subband].flush()
        mad = float(np.median(values[subband], overwrite_input=True))
        scale[subband] = max(1.4826 * mad, floor)
        values[subband]._mmap.close()
    del values
    for scratch in scratch_paths:
        scratch.unlink()
    return FixedRealMAD(center=center, scale=scale)


def source_stratified_bootstrap(
    image_values: np.ndarray,
    sources: Sequence[str],
    source_column: Sequence[str],
    replicates: int,
    seed: int,
) -> tuple[float, list[float]]:
    values = np.asarray(image_values, dtype=np.float64)
    labels = np.asarray(source_column, dtype=str)
    groups = {source: np.flatnonzero(labels == source) for source in sources}
    if any(len(index) == 0 for index in groups.values()):
        raise RuntimeError("Source-stratified bootstrap has an empty source")
    point = float(np.mean([np.mean(values[index]) for index in groups.values()]))
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        draws[replicate] = np.mean(
            [
                np.mean(values[rng.choice(index, size=len(index), replace=True)])
                for index in groups.values()
            ]
        )
    return point, np.quantile(draws, (0.025, 0.975)).tolist()


def predictor_gate(
    metadata: pd.DataFrame,
    cache_root: Path,
    sources: Sequence[str],
    protocol: Mapping[str, object],
) -> tuple[dict[str, object], pd.DataFrame]:
    conditional = []
    unconditional = []
    for row in metadata.to_dict("records"):
        artifact = load_artifact(artifact_path(cache_root, row), row)
        conditional.append(artifact["conditional_mse"])
        unconditional.append(artifact["unconditional_mse"])
    conditional_array = np.stack(conditional)
    unconditional_array = np.stack(unconditional)
    gains = 1.0 - conditional_array / np.maximum(unconditional_array, 1e-12)
    image_gain = np.mean(gains, axis=1)
    bootstrap = protocol["predictor_gate"]["bootstrap"]
    point, interval = source_stratified_bootstrap(
        image_gain,
        sources,
        metadata["source"].astype(str).to_numpy(),
        int(bootstrap["replicates"]),
        int(protocol["seeds"]["predictor_gate_bootstrap"]),
    )
    by_source: dict[str, object] = {}
    minimum_improved = int(
        protocol["predictor_gate"]["pass"]
        ["subbands_with_positive_mean_gain_per_source_at_least"]
    )
    for source in sources:
        selected = metadata["source"].astype(str).eq(source).to_numpy()
        subband_mean = np.mean(gains[selected], axis=0)
        by_source[source] = {
            "mean_gain_by_subband": subband_mean.tolist(),
            "positive_subband_count": int(np.sum(subband_mean > 0.0)),
            "passed": int(np.sum(subband_mean > 0.0)) >= minimum_improved,
        }
    passed = interval[0] > 0.0 and all(
        bool(row["passed"]) for row in by_source.values()
    )
    rows = metadata[["path", "source", "role"]].copy()
    for subband in range(9):
        rows[f"conditional_mse_{subband}"] = conditional_array[:, subband]
        rows[f"unconditional_mse_{subband}"] = unconditional_array[:, subband]
        rows[f"relative_gain_{subband}"] = gains[:, subband]
    rows["mean_relative_gain"] = image_gain
    return {
        "source_macro_image_gain": point,
        "source_macro_image_gain_ci95": interval,
        "by_source": by_source,
        "passed": passed,
    }, rows


def features_by_source(
    metadata: pd.DataFrame,
    cache_root: Path,
    normalizer: FixedRealMAD,
    config: TailScanConfig,
    offset: tuple[int, int],
) -> dict[str, list[PatchFeatureSet]]:
    output: dict[str, list[PatchFeatureSet]] = {}
    for row in metadata.to_dict("records"):
        output.setdefault(str(row["source"]), []).append(
            extract_patch_features(
                artifact_sample(cache_root, row),
                normalizer,
                config,
                offset=offset,
            )
        )
    return output


def combine_features(rows: Sequence[PatchFeatureSet]) -> PatchFeatureSet:
    return PatchFeatureSet(
        np.concatenate([row.energy for row in rows]),
        np.concatenate([row.context for row in rows]),
    )


def fit_offset_scanners(
    density_meta: pd.DataFrame,
    patch_calibration_meta: pd.DataFrame,
    cache_root: Path,
    config: TailScanConfig,
    work_root: Path | None = None,
) -> tuple[FixedRealMAD, dict[tuple[int, int], ConditionalTailScanner], dict[str, object]]:
    normalizer = fit_exact_global_mad(
        density_meta,
        cache_root,
        work_root or cache_root.parent / "mad_work",
        config.mad_floor,
    )
    density = features_by_source(
        density_meta, cache_root, normalizer, config, (0, 0)
    )
    base_calibration = features_by_source(
        patch_calibration_meta, cache_root, normalizer, config, (0, 0)
    )
    base = ConditionalTailScanner(config).fit_features(density, base_calibration)
    base.normalizer = normalizer
    scanners = {(0, 0): base}
    for offset in OFFSETS[1:]:
        calibration = features_by_source(
            patch_calibration_meta, cache_root, normalizer, config, offset
        )
        scanners[offset] = base.recalibrate_offset(calibration)

    counts: dict[str, list[int]] = {}
    for source, rows in density.items():
        combined = combine_features(rows)
        edges = base.references[source].context_edges
        counts[source] = np.bincount(
            np.searchsorted(edges, combined.context, side="right"), minlength=4
        ).astype(int).tolist()
    minimum = min(value for rows in counts.values() for value in rows)
    calibration_counts: dict[str, dict[str, list[int]]] = {}
    for offset in OFFSETS:
        offset_name = f"y{offset[0]}_x{offset[1]}"
        calibration_counts[offset_name] = {
            source: [
                int(len(bin_reference.sorted_calibration_distances))
                for bin_reference in scanners[offset].references[source].bins
            ]
            for source in sorted(scanners[offset].references)
        }
    minimum_calibration = min(
        value
        for offset_rows in calibration_counts.values()
        for source_rows in offset_rows.values()
        for value in source_rows
    )
    density_passed = minimum >= 5000
    calibration_passed = minimum_calibration >= 1000
    gate = {
        "density_reference": {
            "patch_counts_by_source_bin": counts,
            "minimum_patch_count": minimum,
            "minimum_required": 5000,
            "passed": density_passed,
        },
        "empirical_calibration": {
            "pool_count": sum(
                len(source_rows)
                for offset_rows in calibration_counts.values()
                for source_rows in offset_rows.values()
            ),
            "patch_counts_by_offset_source_bin": calibration_counts,
            "minimum_patch_count": minimum_calibration,
            "minimum_required": 1000,
            "passed": calibration_passed,
        },
        "passed": density_passed and calibration_passed,
    }
    return normalizer, scanners, gate


def score_metadata(
    metadata: pd.DataFrame,
    cache_root: Path,
    scanners: Mapping[tuple[int, int], ConditionalTailScanner],
) -> pd.DataFrame:
    output = metadata[["path", "source", "role"]].copy().reset_index(drop=True)
    scores = {offset: [] for offset in OFFSETS}
    best_sources = {offset: [] for offset in OFFSETS}
    for row in metadata.to_dict("records"):
        sample = artifact_sample(cache_root, row)
        for offset in OFFSETS:
            result = scanners[offset].score_maps(sample, offset=offset)
            scores[offset].append(result.score)
            best_sources[offset].append(result.best_matching_source)
    columns = []
    for offset in OFFSETS:
        name = f"CITS_y{offset[0]}_x{offset[1]}"
        output[name] = scores[offset]
        output[f"best_source_y{offset[0]}_x{offset[1]}"] = best_sources[offset]
        columns.append(name)
    output[SCORE] = np.median(output[columns].to_numpy(np.float64), axis=1)
    return output


def offset_stability_gate(
    scores: pd.DataFrame,
    sources: Sequence[str],
) -> dict[str, object]:
    comparisons = []
    for source in sources:
        selected = scores.loc[scores["source"].astype(str).eq(source)]
        anchor = selected["CITS_y0_x0"].to_numpy(np.float64)
        center = float(np.median(anchor))
        scale = max(1.4826 * float(np.median(np.abs(anchor - center))), 1e-8)
        anchor_offset = OFFSETS[0]
        for right in OFFSETS[1:]:
            left = anchor_offset
            left_values = anchor
            right_values = selected[f"CITS_y{right[0]}_x{right[1]}"].to_numpy(np.float64)
            correlation = float(spearmanr(left_values, right_values).statistic)
            normalized_difference = float(
                np.median(np.abs(left_values - right_values)) / scale
            )
            comparisons.append({
                "source": source,
                "left": list(left),
                "right": list(right),
                "spearman": correlation,
                "median_difference_over_anchor_mad": normalized_difference,
            })
    correlations = [row["spearman"] for row in comparisons]
    differences = [row["median_difference_over_anchor_mad"] for row in comparisons]
    minimum = min(correlations) if correlations else math.nan
    maximum = max(differences) if differences else math.inf
    return {
        "comparisons": comparisons,
        "minimum_pairwise_spearman": minimum,
        "maximum_normalized_median_difference": maximum,
        "passed": bool(np.isfinite(minimum) and minimum >= 0.90 and maximum <= 0.25),
    }


def higher_quantile(values: Sequence[float], probability: float = 0.95) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability, method="higher"))


def freeze_threshold(
    scores: pd.DataFrame, sources: Sequence[str]
) -> tuple[float, dict[str, float]]:
    by_source = {
        source: higher_quantile(
            scores.loc[scores["source"].astype(str).eq(source), SCORE]
        )
        for source in sources
    }
    return max(by_source.values()), by_source


def false_positive_rates(
    scores: pd.DataFrame, threshold: float, sources: Sequence[str]
) -> dict[str, object]:
    by_source = {
        source: float(np.mean(
            scores.loc[scores["source"].astype(str).eq(source), SCORE].to_numpy()
            > threshold
        ))
        for source in sources
    }
    return {"source_balanced_overall": float(np.mean(list(by_source.values()))), "by_source": by_source}


def heldout_gate(
    heldout: pd.DataFrame,
    threshold: float,
    source_thresholds: Mapping[str, float],
    sources: Sequence[str],
) -> dict[str, object]:
    rates = false_positive_rates(heldout, threshold, sources)
    loso = {}
    for omitted in sources:
        loso_threshold = max(
            value for source, value in source_thresholds.items() if source != omitted
        )
        values = heldout.loc[
            heldout["source"].astype(str).eq(omitted), SCORE
        ].to_numpy(np.float64)
        loso[omitted] = {
            "threshold": loso_threshold,
            "fpr": float(np.mean(values > loso_threshold)),
        }
    passed = (
        rates["source_balanced_overall"] <= 0.05
        and max(rates["by_source"].values()) <= 0.10
        and max(row["fpr"] for row in loso.values()) <= 0.10
    )
    return {"fixed_threshold_fpr": rates, "leave_one_source_out": loso, "passed": passed}


def save_reference(
    path: Path,
    normalizer: FixedRealMAD,
    scanners: Mapping[tuple[int, int], ConditionalTailScanner],
) -> None:
    arrays: dict[str, np.ndarray] = {
        "mad_center": normalizer.center,
        "mad_scale": normalizer.scale,
    }
    metadata: dict[str, object] = {"offsets": [list(row) for row in OFFSETS], "sources": {}}
    for source_index, source in enumerate(sorted(scanners[(0, 0)].references)):
        reference = scanners[(0, 0)].references[source]
        prefix = f"source_{source_index}"
        arrays[f"{prefix}_context_edges"] = reference.context_edges
        metadata["sources"][prefix] = source
        for bin_index, bin_reference in enumerate(reference.bins):
            arrays[f"{prefix}_bin_{bin_index}_location"] = bin_reference.location
            arrays[f"{prefix}_bin_{bin_index}_precision"] = bin_reference.precision
        for offset_index, offset in enumerate(OFFSETS):
            for bin_index, bin_reference in enumerate(scanners[offset].references[source].bins):
                arrays[
                    f"{prefix}_offset_{offset_index}_bin_{bin_index}_calibration"
                ] = bin_reference.sorted_calibration_distances
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **arrays)


def classification_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    normalized = frame["label"].astype(str).str.strip().str.casefold()
    if set(normalized.unique()) != {"real", "fake"}:
        raise RuntimeError(
            f"Dataset labels must be exactly real/fake, observed {sorted(normalized.unique())}"
        )
    labels = normalized.eq("fake").astype(int).to_numpy()
    values = frame[SCORE].to_numpy(np.float64)
    if len(np.unique(labels)) != 2:
        raise RuntimeError("Dataset must contain both real and fake labels")
    decision = values > threshold
    real = labels == 0
    fake = labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
    }


def generator_metrics(
    frame: pd.DataFrame, score_column: str = SCORE
) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.casefold().eq("real")]
    values = {}
    fake = frame.loc[frame["label"].astype(str).str.casefold().eq("fake")]
    for generator, rows in fake.groupby("generator", sort=True):
        pair = pd.concat((real, rows), ignore_index=True)
        labels = pair["label"].astype(str).str.casefold().eq("fake").astype(int)
        values[str(generator)] = float(roc_auc_score(labels, pair[score_column]))
    if len(values) != 6:
        raise RuntimeError(f"Expected six GenImage generators, observed {len(values)}")
    return {"by_generator": values, "macro": float(np.mean(list(values.values()))), "minimum": float(min(values.values()))}


def downstream_datasets(protocol: Mapping[str, object]) -> Mapping[str, Mapping[str, object]]:
    section = protocol.get("downstream_evaluation", protocol.get("downstream"))
    if not isinstance(section, Mapping):
        raise RuntimeError("Protocol has no downstream section; use --real-only")
    if isinstance(section.get("datasets"), Mapping):
        datasets = section["datasets"]
    elif isinstance(section.get("files"), Mapping):
        files = section["files"]
        expected = {
            "genimage_v1_scores": "genimage",
            "chameleon_block_a_v1_scores": "chameleon_a",
            "chameleon_block_b_v1_scores": "chameleon_b",
        }
        if set(files) != set(expected):
            raise RuntimeError("Deferred downstream file set changed")
        datasets = {}
        for frozen_name, output_name in expected.items():
            config = dict(files[frozen_name])
            config["score_csv"] = config.pop("path")
            score_columns = [
                str(value)
                for value in config.get("required_columns", [])
                if str(value).startswith("S_")
            ]
            if len(score_columns) != 1:
                raise RuntimeError(f"{frozen_name} has no unique frozen v1 score")
            config["v1_score_column"] = score_columns[0]
            datasets[output_name] = config
    else:
        raise RuntimeError("Protocol has no downstream datasets; use --real-only")
    required = {"genimage", "chameleon_a", "chameleon_b"}
    if set(datasets) != required:
        raise RuntimeError("Downstream datasets must be genimage/chameleon_a/chameleon_b")
    return datasets


def run_downstream(
    protocol: Mapping[str, object],
    project_root: Path,
    output: Path,
    predictor: object,
    scanners: Mapping[tuple[int, int], ConditionalTailScanner],
    threshold: float,
) -> dict[str, object]:
    datasets = downstream_datasets(protocol)  # first downstream metadata access
    frames: dict[str, pd.DataFrame] = {}
    deferred_hashes: dict[str, str] = {}
    for name, config in datasets.items():
        csv_path = resolve_path(project_root, str(config["score_csv"]))
        observed_hash = sha256_file(csv_path)
        deferred_hashes[name] = observed_hash
        if "sha256" in config and observed_hash.lower() != str(config["sha256"]).lower():
            raise RuntimeError(f"Downstream CSV hash mismatch: {csv_path}")
        frame = pd.read_csv(csv_path)
        missing = set(config.get("required_columns", ())) - set(frame)
        if missing:
            raise RuntimeError(f"{name} is missing columns: {sorted(missing)}")
        path_column = str(config.get("path_column", "path"))
        label_column = str(config.get("label_column", "label"))
        if path_column not in frame or label_column not in frame:
            raise RuntimeError(f"{name} manifest lacks path/label")
        frame = frame.rename(columns={path_column: "path", label_column: "label"})
        labels = frame["label"].astype(str).str.strip().str.casefold()
        if set(labels.unique()) != {"real", "fake"}:
            raise RuntimeError(
                f"{name} labels must be exactly real/fake, observed "
                f"{sorted(labels.unique())}"
            )
        frame["label"] = labels
        if name == "genimage" and "generator" not in frame:
            raise RuntimeError("GenImage manifest lacks generator")
        frame["_path_key"] = frame["path"].astype(str).str.replace(
            "\\", "/", regex=False
        ).str.casefold()
        if frame["_path_key"].duplicated().any():
            raise RuntimeError(f"{name} has duplicate normalized paths")
        downstream_meta = frame.copy()
        downstream_meta["source"] = name
        downstream_meta["role"] = "downstream"
        downstream_meta["content_sha256"] = downstream_meta["path"].astype(str).map(
            lambda value: hashlib.sha256(value.casefold().encode()).hexdigest()
        )
        cache = output / "cache_downstream"
        ensure_artifacts(downstream_meta, predictor, cache, output, f"{name}_downstream")
        scored = score_metadata(downstream_meta, cache, scanners)
        scored["_path_key"] = scored["path"].astype(str).str.replace(
            "\\", "/", regex=False
        ).str.casefold()
        score_columns = [
            column for column in scored
            if column == "_path_key" or column == SCORE
            or column.startswith("CITS_") or column.startswith("best_source_")
        ]
        scored = frame.merge(
            scored[score_columns], on="_path_key", how="inner", validate="one_to_one"
        )
        if len(scored) != len(frame):
            raise RuntimeError(f"{name} fresh-score path join lost rows")
        scored.to_csv(output / f"{name}_scores.csv", index=False)
        frames[name] = scored

    overlap = set(frames["chameleon_a"]["_path_key"]) & set(
        frames["chameleon_b"]["_path_key"]
    )
    if overlap:
        raise RuntimeError("Chameleon blocks A and B have overlapping normalized paths")
    combined = pd.concat((frames["chameleon_a"], frames["chameleon_b"]), ignore_index=True)
    gen = generator_metrics(frames["genimage"])
    metrics: dict[str, object] = {
        "threshold": threshold,
        "deferred_csv_sha256": deferred_hashes,
        "genimage": {
            **classification_metrics(frames["genimage"], threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": classification_metrics(frames["chameleon_a"], threshold),
        "chameleon_b": classification_metrics(frames["chameleon_b"], threshold),
        "chameleon_combined": classification_metrics(combined, threshold),
        "v1_score_spearman": {},
    }
    for name, config in datasets.items():
        column = str(config.get("v1_score_column", "score"))
        if column not in frames[name]:
            raise RuntimeError(f"{name} lacks frozen v1 score column {column!r}")
        metrics["v1_score_spearman"][name] = float(
            spearmanr(frames[name][SCORE], frames[name][column]).statistic
        )
    chameleon_v1_column = str(
        datasets["chameleon_a"].get("v1_score_column", "score")
    )
    if chameleon_v1_column != str(
        datasets["chameleon_b"].get("v1_score_column", "score")
    ):
        raise RuntimeError("Chameleon blocks use different frozen v1 score columns")
    metrics["v1_score_spearman"]["chameleon_combined"] = float(
        spearmanr(combined[SCORE], combined[chameleon_v1_column]).statistic
    )

    gen_v1_column = str(datasets["genimage"].get("v1_score_column", "score"))
    v1_gen = generator_metrics(frames["genimage"], gen_v1_column)
    v1_metrics = {
        "genimage_macro_auroc": v1_gen["macro"],
        "genimage_minimum_generator_auroc": v1_gen["minimum"],
        "genimage_by_generator_auroc": v1_gen["by_generator"],
        "chameleon_a_auroc": float(
            roc_auc_score(
                frames["chameleon_a"]["label"].eq("fake").astype(int),
                frames["chameleon_a"][chameleon_v1_column],
            )
        ),
        "chameleon_b_auroc": float(
            roc_auc_score(
                frames["chameleon_b"]["label"].eq("fake").astype(int),
                frames["chameleon_b"][chameleon_v1_column],
            )
        ),
        "chameleon_combined_auroc": float(
            roc_auc_score(
                combined["label"].eq("fake").astype(int),
                combined[chameleon_v1_column],
            )
        ),
    }
    metrics["v1_baseline"] = v1_metrics
    promotion = protocol["promotion_gate"]
    block_deltas = {
        "genimage_macro": metrics["genimage"]["macro_auroc"]
        - v1_metrics["genimage_macro_auroc"],
        "chameleon_a": metrics["chameleon_a"]["auroc"]
        - v1_metrics["chameleon_a_auroc"],
        "chameleon_b": metrics["chameleon_b"]["auroc"]
        - v1_metrics["chameleon_b_auroc"],
        "chameleon_combined": metrics["chameleon_combined"]["auroc"]
        - v1_metrics["chameleon_combined_auroc"],
    }
    maximum_decline = max(0.0, max(-value for value in block_deltas.values()))
    relevant_correlations = {
        name: abs(float(metrics["v1_score_spearman"][name]))
        for name in ("genimage", "chameleon_combined")
    }
    finite_correlations = all(
        np.isfinite(value) for value in relevant_correlations.values()
    )
    promotion_checks = {
        "genimage_macro": metrics["genimage"]["macro_auroc"]
        >= float(promotion["genimage_six_generator_macro_auroc_at_least"]),
        "chameleon_combined": metrics["chameleon_combined"]["auroc"]
        >= float(promotion["chameleon_historical_combined_auroc_at_least"]),
        "maximum_block_decline": maximum_decline
        <= float(
            promotion[
                "maximum_allowed_auroc_decline_on_any_other_corresponding_reported_downstream_block_relative_to_v1"
            ]
        ),
        "nonredundant": finite_correlations
        and max(relevant_correlations.values())
        < float(promotion["v1_redundancy"]["maximum_over_blocks_strictly_below"]),
    }
    metrics["promotion_gate"] = {
        "checks": promotion_checks,
        "block_cits_minus_v1_auroc": block_deltas,
        "maximum_v1_minus_cits_block_auroc": maximum_decline,
        "absolute_spearman": relevant_correlations,
        "passed": all(promotion_checks.values()),
    }
    return metrics


def write_report(path: Path, real: Mapping[str, object], downstream: Mapping[str, object] | None) -> None:
    status = "PASS" if real.get("passed") else "FAIL"
    lines = [
        "# Real-only conditional tail scan",
        "",
        f"Real-only result: **{status}**.",
        "",
        f"Predictor gate: `{real.get('predictor_gate', {}).get('passed', False)}`.",
        f"Reference gate: `{real.get('reference_gate', {}).get('passed', False)}`.",
        f"Offset gate: `{real.get('offset_gate', {}).get('passed', False)}`.",
        f"Heldout gate: `{real.get('heldout_gate', {}).get('passed', False)}`.",
    ]
    if "predictor_gate" in real:
        gate = real["predictor_gate"]
        lines.append(
            "Predictor source-macro relative gain: "
            f"{gate['source_macro_image_gain']:.6f} "
            f"(95% CI {gate['source_macro_image_gain_ci95']})."
        )
    if "reference_gate" in real:
        reference = real["reference_gate"]
        lines.append(
            "Minimum density/calibration patch counts: "
            f"{reference['density_reference']['minimum_patch_count']}/"
            f"{reference['empirical_calibration']['minimum_patch_count']}."
        )
    if "offset_gate" in real:
        offset = real["offset_gate"]
        lines.append(
            "Offset min Spearman / max normalized difference: "
            f"{offset['minimum_pairwise_spearman']:.6f}/"
            f"{offset['maximum_normalized_median_difference']:.6f}."
        )
    if "heldout_gate" in real:
        heldout = real["heldout_gate"]["fixed_threshold_fpr"]
        lines.append(
            "Heldout source-balanced FPR: "
            f"{heldout['source_balanced_overall']:.6f}."
        )
    if downstream is not None:
        lines.extend([
            "",
            f"GenImage macro AUROC: {downstream['genimage']['macro_auroc']:.6f}.",
            f"GenImage minimum-generator AUROC: {downstream['genimage']['minimum_generator_auroc']:.6f}.",
            f"Chameleon combined AUROC: {downstream['chameleon_combined']['auroc']:.6f}.",
            f"Promotion gate: `{downstream['promotion_gate']['passed']}`.",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen real-only CITS pilot")
    parser.add_argument("--protocol", type=Path, default=Path("realonly_cits_protocol.json"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("outputs/realonly_cits"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--real-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    protocol_path = resolve_path(project_root, args.protocol)
    output = resolve_path(project_root, args.output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(protocol_path)
    verify_frozen_definition(protocol)
    verify_real_parents(protocol, project_root)
    data_config = protocol["data"]
    manifest_path = resolve_path(project_root, str(data_config["output_manifest"]))
    manifest_audit_path = resolve_path(
        project_root, str(data_config["output_manifest_audit"])
    )
    observed_manifest_hash = sha256_file(manifest_path)
    observed_audit_hash = sha256_file(manifest_audit_path)
    if observed_manifest_hash.lower() != str(
        data_config["output_manifest_sha256"]
    ).lower():
        raise RuntimeError("Frozen CITS real manifest hash mismatch")
    if observed_audit_hash.lower() != str(
        data_config["output_manifest_audit_sha256"]
    ).lower():
        raise RuntimeError("Frozen CITS manifest audit hash mismatch")
    manifest_audit = json.loads(manifest_audit_path.read_text(encoding="utf-8"))
    if str(manifest_audit.get("manifest_sha256", "")).lower() != observed_manifest_hash:
        raise RuntimeError("Manifest audit does not identify the frozen manifest")
    if int(manifest_audit.get("cross_role_exact_content_overlap", -1)) != 0:
        raise RuntimeError("Manifest audit reports exact cross-role overlap")
    if int(
        manifest_audit.get("cross_role_phash_distance_at_most_2_overlap", -1)
    ) != 0:
        raise RuntimeError("Manifest audit reports perceptual cross-role overlap")
    manifest = pd.read_csv(manifest_path)
    sources = validate_real_manifest(manifest, protocol)
    checkpoint_candidates = [
        row
        for row in protocol["parents"]
        if Path(str(row["path"])).name
        == "full_map_predictor_checkpoint.pt"
    ]
    if len(checkpoint_candidates) != 1:
        raise RuntimeError("Protocol must identify exactly one full-map checkpoint")
    checkpoint_parent = checkpoint_candidates[0]
    device = args.device
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            device = "cpu"
    predictor = load_full_map_predictor_checkpoint(
        resolve_path(project_root, str(checkpoint_parent["path"])),
        project_root,
        device=device,
    )
    cache_root = output / "cache_real"
    extraction: dict[str, object] = {}

    predictor_meta = manifest.loc[manifest["role"].eq("predictor_gate")].reset_index(drop=True)
    extraction["predictor_gate"] = ensure_artifacts(
        predictor_meta, predictor, cache_root, output, "predictor_gate"
    )
    gate, predictor_rows = predictor_gate(
        predictor_meta, cache_root, sources, protocol
    )
    predictor_rows.to_csv(output / "predictor_gate_mse.csv", index=False)
    real_metrics: dict[str, object] = {
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": observed_manifest_hash,
        "manifest_audit_sha256": observed_audit_hash,
        "checkpoint_sha256": sha256_file(resolve_path(project_root, str(checkpoint_parent["path"]))),
        "extraction": extraction,
        "predictor_gate": gate,
        "passed": False,
    }
    if not gate["passed"]:
        (output / "real_only_metrics.json").write_text(json.dumps(real_metrics, indent=2), encoding="utf-8")
        write_report(output / "report.md", real_metrics, None)
        raise RuntimeError("Predictor gate failed; reference fitting is forbidden")

    role_meta = {}
    for role in ("density_reference", "patch_calibration"):
        role_meta[role] = manifest.loc[manifest["role"].eq(role)].reset_index(drop=True)
        extraction[role] = ensure_artifacts(
            role_meta[role], predictor, cache_root, output, role
        )
    config = TailScanConfig(
        border=32,
        patch_size=16,
        context_bins=4,
        epsilon=1e-8,
        squared_residual_clip=16.0,
        mad_floor=1e-8,
        min_fit_patches_per_bin=5000,
        min_calibration_patches_per_bin=1,
        scan_pvalue_max=0.1,
    )
    normalizer, scanners, reference_gate = fit_offset_scanners(
        role_meta["density_reference"],
        role_meta["patch_calibration"],
        cache_root,
        config,
        output / "mad_work",
    )
    real_metrics["residual_normalizer"] = {
        "center": normalizer.center.tolist(),
        "scale": normalizer.scale.tolist(),
    }
    real_metrics["reference_gate"] = reference_gate
    if not reference_gate["passed"]:
        (output / "real_only_metrics.json").write_text(json.dumps(real_metrics, indent=2), encoding="utf-8")
        write_report(output / "report.md", real_metrics, None)
        raise RuntimeError("Reference patch-count gate failed")
    save_reference(output / "reference.npz", normalizer, scanners)

    role = "threshold_calibration"
    role_meta[role] = manifest.loc[manifest["role"].eq(role)].reset_index(drop=True)
    extraction[role] = ensure_artifacts(
        role_meta[role], predictor, cache_root, output, role
    )
    threshold_scores = score_metadata(
        role_meta["threshold_calibration"], cache_root, scanners
    )
    threshold_scores.to_csv(output / "threshold_calibration_scores.csv", index=False)
    offset_gate = offset_stability_gate(threshold_scores, sources)
    real_metrics["offset_gate"] = offset_gate
    if not offset_gate["passed"]:
        (output / "real_only_metrics.json").write_text(json.dumps(real_metrics, indent=2), encoding="utf-8")
        write_report(output / "report.md", real_metrics, None)
        raise RuntimeError("Offset stability gate failed")
    threshold, source_thresholds = freeze_threshold(threshold_scores, sources)

    role = "heldout_gate"
    role_meta[role] = manifest.loc[manifest["role"].eq(role)].reset_index(drop=True)
    extraction[role] = ensure_artifacts(
        role_meta[role], predictor, cache_root, output, role
    )
    heldout_scores = score_metadata(role_meta["heldout_gate"], cache_root, scanners)
    heldout_scores.to_csv(output / "heldout_gate_scores.csv", index=False)
    final_gate = heldout_gate(heldout_scores, threshold, source_thresholds, sources)
    real_metrics.update({
        "threshold": threshold,
        "source_thresholds": source_thresholds,
        "heldout_gate": final_gate,
        "passed": bool(final_gate["passed"]),
    })
    (output / "real_only_metrics.json").write_text(
        json.dumps(real_metrics, indent=2), encoding="utf-8"
    )
    write_report(output / "report.md", real_metrics, None)
    if not final_gate["passed"]:
        raise RuntimeError("Real-only heldout gate failed; downstream access is forbidden")
    if args.real_only:
        return

    downstream = run_downstream(
        protocol, project_root, output, predictor, scanners, threshold
    )
    (output / "metrics.json").write_text(
        json.dumps(downstream, indent=2), encoding="utf-8"
    )
    write_report(output / "report.md", real_metrics, downstream)


if __name__ == "__main__":
    main()
