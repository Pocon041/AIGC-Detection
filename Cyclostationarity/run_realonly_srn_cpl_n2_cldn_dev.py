from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy import stats

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.srn_cpl_cldn import (
    EPSILON_FLOOR,
    EPSILON_QUANTILE,
    HIDDEN_DIM,
    INPUT_DIM,
    NORMALIZED_SCALE_FLOOR,
    NUM_LEVELS,
    NUM_TARGETS,
    RANGE_DIM,
    STUDENT_T_DF,
    CLDNPrediction,
    CLDNStudentTCPL,
    CLDNTrainingConfig,
    build_cldn_inputs,
    cldn_raw_nll,
    cldn_target,
    fit_activity_epsilon,
    make_matched_cldn_pair,
    parameter_count,
    train_cldn_model,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors


NUM_BINS = 4
MODE_EMP_F = "empirical_F"
MODE_RAW_F = "raw_F"
MODE_RAW_A = "raw_A"
MODES = (MODE_EMP_F, MODE_RAW_F, MODE_RAW_A)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SRN-CPL N2 target-free CLDN real-only development gate."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("srn_cpl_n2_cldn_dev_protocol_v1.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_srn_cpl_n2_cldn_dev")
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(seed: str, source: str, content_sha256: str) -> str:
    payload = "\0".join((seed, source, content_sha256)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_seed(seed: int, *parts: object) -> int:
    payload = "\0".join((str(seed), *(str(part) for part in parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


def selection_digest(
    calibration_rows: Iterable[dict[str, str]],
    gate_rows: Iterable[dict[str, str]],
    sources: tuple[str, ...],
) -> str:
    digest = hashlib.sha256()
    for role, rows in (("calibration", calibration_rows), ("conditional_gate", gate_rows)):
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row["source"]].append(row)
        for source in sources:
            for row in sorted(
                grouped[source],
                key=lambda value: (value["selection_key"], value["content_sha256"]),
            ):
                digest.update(
                    f"{role},{source},{row['content_sha256']}\n".encode("utf-8")
                )
    return digest.hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("N2 CLDN protocol is not frozen")
    if protocol.get("status") != "development_real_only_non_unlocking":
        raise RuntimeError("N2 CLDN must remain a non-unlocking real-only gate")
    return protocol


def verify_frozen_inputs(protocol: dict[str, Any]) -> None:
    for name in ("fresh_real_manifest", "fresh_real_manifest_audit"):
        parent = protocol["parents"][name]
        path = Path(parent["path"])
        if not path.is_file() or sha256_file(path) != parent["sha256"]:
            raise RuntimeError(f"N2 frozen parent hash mismatch: {name}")
    audit_parent = protocol["parents"]["fresh_real_manifest_audit"]
    audit = json.loads(Path(audit_parent["path"]).read_text(encoding="utf-8"))
    if bool(audit.get("integrity", {}).get("passed")) is not bool(
        audit_parent["required_integrity_passed"]
    ):
        raise RuntimeError("N2 fresh-real parent integrity state changed")
    implementation = protocol["implementation_hashes"]
    paths = {
        "runner": Path(__file__),
        "cldn_core": Path("cyclo_pilot/srn_cpl_cldn.py"),
        "range_null": Path("cyclo_pilot/srn_range_null.py"),
    }
    for name, path in paths.items():
        expected = str(implementation[name])
        if expected == "TO_BE_FROZEN" or sha256_file(path) != expected:
            raise RuntimeError(f"N2 frozen implementation hash mismatch: {name}")


def verify_protocol_constants(protocol: dict[str, Any]) -> None:
    model = protocol["models"]
    activity = protocol["activity"]
    preprocessing = protocol["preprocessing"]
    checks = {
        "range_dimension": int(preprocessing["range_context_size"]) ** 2 == RANGE_DIM,
        "levels": int(preprocessing["levels"]) == NUM_LEVELS,
        "input_dimension": list(model["mean_network"]) == [INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM, 1],
        "scale_network": list(model["scale_network"]) == [INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM, 1],
        "df": float(model["degrees_of_freedom"]) == STUDENT_T_DF,
        "scale_floor": float(model["normalized_scale_floor"]) == NORMALIZED_SCALE_FLOOR,
        "epsilon_quantile": float(activity["epsilon_quantile"]) == EPSILON_QUANTILE,
        "epsilon_floor": float(activity["epsilon_floor"]) == EPSILON_FLOOR,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"N2 CLDN protocol/core mismatch: {failed}")


def read_real_roles(
    protocol: dict[str, Any], *, verify_content: bool = True
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    parent = protocol["parents"]["fresh_real_manifest"]
    with Path(parent["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int(parent["rows"]):
        raise RuntimeError("unexpected fresh-real manifest row count")
    required = {"path", "source", "role", "label", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("fresh-real manifest misses required columns")
    if any(row["label"].strip().lower() != "real" for row in rows):
        raise RuntimeError("N2 manifest contains a non-real row")

    data = protocol["data"]
    sources = tuple(str(value) for value in data["sources"])
    train = [row.copy() for row in rows if row["role"] == data["model_train_role"]]
    candidates = [
        row.copy() for row in rows if row["role"] == data["development_gate_role"]
    ]
    train_expected = int(data["model_train_images_per_source"])
    candidate_expected = int(data["development_gate_candidates_per_source"])
    calibration_size = int(data["calibration_images_per_source"])
    seed = str(data["development_split_hash_seed"])

    calibration: list[dict[str, str]] = []
    gate: list[dict[str, str]] = []
    for source in sources:
        source_train = [row for row in train if row["source"] == source]
        source_candidates = [row for row in candidates if row["source"] == source]
        if len(source_train) != train_expected or len(source_candidates) != candidate_expected:
            raise RuntimeError(f"unexpected N2 source count for {source}")
        for row in source_candidates:
            row["selection_key"] = stable_key(seed, source, row["content_sha256"])
        source_candidates.sort(key=lambda row: (row["selection_key"], row["content_sha256"]))
        calibration.extend(source_candidates[:calibration_size])
        gate.extend(source_candidates[calibration_size:])
    if any(
        len([row for row in gate if row["source"] == source])
        != int(data["conditional_gate_images_per_source"])
        for source in sources
    ):
        raise RuntimeError("unexpected N2 conditional-gate split size")

    digest = selection_digest(calibration, gate, sources)
    if digest != data["development_split_digest"]:
        raise RuntimeError("N2 development split digest mismatch")
    selected = train + calibration + gate
    paths = [row["path"].lower() for row in selected]
    content = [row["content_sha256"].lower() for row in selected]
    if len(set(paths)) != len(paths) or len(set(content)) != len(content):
        raise RuntimeError("N2 train/calibration/gate identity overlap")
    if verify_content:
        for row in selected:
            path = Path(row["path"])
            if not path.is_file() or sha256_file(path) != row["content_sha256"]:
                raise RuntimeError(f"N2 registered content mismatch: {path}")
    return train, calibration, gate


def raw_token_levels_from_luma(
    luma: np.ndarray, protocol: dict[str, Any], *, stride: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    prep = protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    levels = multiscale_all_path_range_null_vectors(
        luma,
        levels=int(prep["levels"]),
        stride=stride,
        context_size=context_size,
        lift_boundary=str(prep["boundary"]),
        context_boundary=str(prep["boundary"]),
    )
    range_dimension = context_size**2
    output = []
    for values in levels:
        range_context = torch.from_numpy(
            np.asarray(values[:, :range_dimension], dtype=np.float32)
        )
        null = torch.from_numpy(
            np.asarray(values[:, range_dimension : range_dimension + 3], dtype=np.float32)
        )
        if not torch.all(torch.isfinite(range_context)) or not torch.all(torch.isfinite(null)):
            raise FloatingPointError("non-finite N2 native token")
        output.append((range_context, null))
    return tuple(output)


def raw_token_levels(
    path: Path, protocol: dict[str, Any], *, stride: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return raw_token_levels_from_luma(
        load_luma_center_crop(path, resolution=int(protocol["preprocessing"]["resolution"])),
        protocol,
        stride=stride,
    )


def extract_training_arrays(
    rows: list[dict[str, str]], protocol: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stride = int(protocol["preprocessing"]["training_stride"])
    ranges: list[torch.Tensor] = []
    nulls: list[torch.Tensor] = []
    levels: list[torch.Tensor] = []
    for image_index, row in enumerate(rows, start=1):
        for level, (range_context, null) in enumerate(
            raw_token_levels(Path(row["path"]), protocol, stride=stride)
        ):
            ranges.append(range_context)
            nulls.append(null)
            levels.append(torch.full((len(null),), level, dtype=torch.long))
        if image_index % 40 == 0 or image_index == len(rows):
            print(f"N2 model-train extraction {image_index}/{len(rows)}", flush=True)
    return torch.cat(ranges), torch.cat(nulls), torch.cat(levels)


def state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        values = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(values.shape)).encode())
        digest.update(str(values.dtype).encode())
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def expand_tasks(
    range_context: torch.Tensor, null: torch.Tensor, level: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = len(null)
    return (
        range_context.repeat_interleave(NUM_TARGETS, dim=0),
        null.repeat_interleave(NUM_TARGETS, dim=0),
        torch.full((rows * NUM_TARGETS,), level, dtype=torch.long),
        torch.arange(NUM_TARGETS, dtype=torch.long).repeat(rows),
    )


def predict_batch(
    range_context: torch.Tensor,
    null: torch.Tensor,
    level: int,
    model_a: CLDNStudentTCPL,
    model_f: CLDNStudentTCPL,
    epsilon_by_level: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    expanded_range, expanded_null, levels, targets = expand_tasks(range_context, null, level)
    arguments = (
        expanded_range.to(device),
        expanded_null.to(device),
        levels.to(device),
        targets.to(device),
        epsilon_by_level.to(device),
    )
    with torch.no_grad():
        prediction_a = model_a(*arguments, use_range_shape=False)
        prediction_f = model_f(*arguments, use_range_shape=True)
        target_y = cldn_target(arguments[1], arguments[3], prediction_f.activity)
        nll_a = cldn_raw_nll(target_y, prediction_a)
        nll_f = cldn_raw_nll(target_y, prediction_f)
        z_a = (target_y - prediction_a.normalized_mean) / prediction_a.normalized_scale
        z_f = (target_y - prediction_f.normalized_mean) / prediction_f.normalized_scale
        mse_a = (target_y - prediction_a.normalized_mean).square()
        mse_f = (target_y - prediction_f.normalized_mean).square()
    values = {
        "target_index": targets.numpy(),
        "raw_scale_a": prediction_a.raw_scale.cpu().numpy(),
        "raw_scale_f": prediction_f.raw_scale.cpu().numpy(),
        "tau_a": prediction_a.normalized_scale.cpu().numpy(),
        "tau_f": prediction_f.normalized_scale.cpu().numpy(),
        "activity": prediction_f.activity.cpu().numpy(),
        "abs_z_a": torch.abs(z_a).cpu().numpy(),
        "abs_z_f": torch.abs(z_f).cpu().numpy(),
        "nll_gain": (nll_a - nll_f).cpu().numpy(),
        "mse_gain": (mse_a - mse_f).cpu().numpy(),
    }
    if not all(np.all(np.isfinite(value)) for value in values.values()):
        raise FloatingPointError("non-finite N2 prediction")
    return values


def fit_calibration_cell(
    scales: np.ndarray,
    absolute_standardized_residuals: np.ndarray,
    *,
    scale_quantiles: np.ndarray,
    nominal_coverages: tuple[float, ...],
    minimum_tokens_per_bin: int,
) -> dict[str, Any]:
    scales = np.asarray(scales, dtype=np.float64)
    residuals = np.asarray(absolute_standardized_residuals, dtype=np.float64)
    quantiles = np.asarray(scale_quantiles, dtype=np.float64)
    if scales.ndim != 1 or residuals.shape != scales.shape:
        raise ValueError("calibration arrays must be matched vectors")
    if quantiles.tolist() != [0.0, 0.5, 0.9, 0.99, 1.0]:
        raise ValueError("N2 scale-bin quantiles are not frozen")
    if tuple(map(float, nominal_coverages)) != (0.5, 0.8, 0.95):
        raise ValueError("N2 nominal coverages are not frozen")
    if np.any(scales <= 0) or np.any(residuals < 0):
        raise ValueError("invalid calibration scale or residual")
    full_quantiles = np.quantile(scales, quantiles, method="linear")
    edges = full_quantiles[1:-1]
    bins = np.searchsorted(edges, scales, side="right")
    thresholds = np.empty((NUM_BINS, len(nominal_coverages)), dtype=np.float64)
    counts = np.empty(NUM_BINS, dtype=np.int64)
    for bin_number in range(NUM_BINS):
        values = residuals[bins == bin_number]
        counts[bin_number] = len(values)
        thresholds[bin_number] = (
            np.quantile(values, nominal_coverages, method="higher")
            if len(values)
            else np.nan
        )
    return {
        "scale_quantiles": full_quantiles,
        "operational_edges": edges,
        "empirical_abs_z_thresholds": thresholds,
        "bin_counts": counts,
        "scale_edges_strict": bool(np.all(np.diff(full_quantiles) > 0)),
        "thresholds_strict": bool(
            np.all(np.isfinite(thresholds)) and np.all(np.diff(thresholds, axis=1) > 0)
        ),
        "minimum_support_met": bool(np.all(counts >= minimum_tokens_per_bin)),
    }


def collect_calibration(
    rows: list[dict[str, str]],
    model_a: CLDNStudentTCPL,
    model_f: CLDNStudentTCPL,
    epsilon_by_level: torch.Tensor,
    protocol: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    batch_size = int(protocol["models"]["token_batch_size"])
    stride = int(protocol["preprocessing"]["calibration_stride"])
    scale_chunks: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    residual_chunks: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for image_index, row in enumerate(rows, start=1):
        for level, (range_context, null) in enumerate(
            raw_token_levels(Path(row["path"]), protocol, stride=stride)
        ):
            for start in range(0, len(null), batch_size):
                predicted = predict_batch(
                    range_context[start : start + batch_size],
                    null[start : start + batch_size],
                    level,
                    model_a,
                    model_f,
                    epsilon_by_level,
                    device=device,
                )
                for target in range(NUM_TARGETS):
                    mask = predicted["target_index"] == target
                    scale_chunks[(level, target)].append(
                        np.asarray(predicted["raw_scale_f"][mask], dtype=np.float32)
                    )
                    residual_chunks[(level, target)].append(
                        np.asarray(predicted["abs_z_f"][mask], dtype=np.float32)
                    )
        print(f"N2 calibration {image_index}/{len(rows)}", flush=True)

    calibration = protocol["calibration"]
    quantiles = np.asarray(calibration["scale_bin_quantiles"], dtype=np.float64)
    coverages = tuple(map(float, calibration["nominal_central_coverages"]))
    minimum = int(calibration["minimum_calibration_tokens_per_cell_bin"])
    cells: dict[str, Any] = {}
    edges_strict = thresholds_strict = supports_met = True
    for level in range(NUM_LEVELS):
        for target in range(NUM_TARGETS):
            scales = np.concatenate(scale_chunks[(level, target)]).astype(np.float64)
            residuals = np.concatenate(residual_chunks[(level, target)]).astype(np.float64)
            fitted = fit_calibration_cell(
                scales,
                residuals,
                scale_quantiles=quantiles,
                nominal_coverages=coverages,
                minimum_tokens_per_bin=minimum,
            )
            edges_strict &= fitted["scale_edges_strict"]
            thresholds_strict &= fitted["thresholds_strict"]
            supports_met &= fitted["minimum_support_met"]
            cells[f"level{level + 1}_target{target}"] = {
                name: fitted[name].tolist()
                for name in (
                    "scale_quantiles",
                    "operational_edges",
                    "empirical_abs_z_thresholds",
                    "bin_counts",
                )
            }
    return {
        "cells": cells,
        "all_scale_bin_edges_strict": edges_strict,
        "all_empirical_thresholds_strict": thresholds_strict,
        "minimum_calibration_supports_met": supports_met,
    }


def score_gate_image(
    row: dict[str, str],
    calibration_fit: dict[str, Any],
    model_a: CLDNStudentTCPL,
    model_f: CLDNStudentTCPL,
    epsilon_by_level: torch.Tensor,
    protocol: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    calibration = protocol["calibration"]
    coverages = np.asarray(calibration["nominal_central_coverages"], dtype=np.float64)
    raw_thresholds = stats.t.ppf(
        (1.0 + coverages) / 2.0, df=float(protocol["models"]["degrees_of_freedom"])
    )
    batch_size = int(protocol["models"]["token_batch_size"])
    stride = int(protocol["preprocessing"]["gate_stride"])
    counts = np.zeros((NUM_LEVELS, NUM_TARGETS, NUM_BINS), dtype=np.int64)
    hits = {
        mode: np.zeros((NUM_LEVELS, NUM_TARGETS, NUM_BINS, len(coverages)), dtype=np.int64)
        for mode in MODES
    }
    metric_sum = {"nll_gain": np.zeros((NUM_LEVELS, NUM_TARGETS)), "mse_gain": np.zeros((NUM_LEVELS, NUM_TARGETS))}
    metric_count = np.zeros((NUM_LEVELS, NUM_TARGETS), dtype=np.int64)
    floor_count = {"A": 0, "F": 0}
    tau_count = {"A": 0, "F": 0}
    activity_min = math.inf
    raw_scale_max = {"A": 0.0, "F": 0.0}

    for level, (range_context, null) in enumerate(
        raw_token_levels(Path(row["path"]), protocol, stride=stride)
    ):
        for start in range(0, len(null), batch_size):
            predicted = predict_batch(
                range_context[start : start + batch_size],
                null[start : start + batch_size],
                level,
                model_a,
                model_f,
                epsilon_by_level,
                device=device,
            )
            for name, field in (("A", "tau_a"), ("F", "tau_f")):
                tau = predicted[field]
                floor_count[name] += int(
                    np.count_nonzero(tau <= 1.01 * NORMALIZED_SCALE_FLOOR)
                )
                tau_count[name] += int(tau.size)
                raw_scale_max[name] = max(
                    raw_scale_max[name], float(np.max(predicted[f"raw_scale_{name.lower()}"]))
                )
            activity_min = min(activity_min, float(np.min(predicted["activity"])))

            for target in range(NUM_TARGETS):
                target_mask = predicted["target_index"] == target
                count = int(np.count_nonzero(target_mask))
                metric_count[level, target] += count
                for name in metric_sum:
                    metric_sum[name][level, target] += float(
                        np.sum(predicted[name][target_mask], dtype=np.float64)
                    )
                scale_f = predicted["raw_scale_f"][target_mask]
                abs_z_f = predicted["abs_z_f"][target_mask]
                abs_z_a = predicted["abs_z_a"][target_mask]
                cell = calibration_fit["cells"][f"level{level + 1}_target{target}"]
                edges = np.asarray(cell["operational_edges"], dtype=np.float64)
                empirical = np.asarray(cell["empirical_abs_z_thresholds"], dtype=np.float64)
                bins = np.searchsorted(edges, scale_f, side="right")
                for bin_number in range(NUM_BINS):
                    mask = bins == bin_number
                    counts[level, target, bin_number] += int(np.count_nonzero(mask))
                    if not np.any(mask):
                        continue
                    hits[MODE_EMP_F][level, target, bin_number] += np.count_nonzero(
                        abs_z_f[mask, None] <= empirical[bin_number][None, :], axis=0
                    )
                    hits[MODE_RAW_F][level, target, bin_number] += np.count_nonzero(
                        abs_z_f[mask, None] <= raw_thresholds[None, :], axis=0
                    )
                    hits[MODE_RAW_A][level, target, bin_number] += np.count_nonzero(
                        abs_z_a[mask, None] <= raw_thresholds[None, :], axis=0
                    )
    means = {name: values / metric_count for name, values in metric_sum.items()}
    return {
        "path": row["path"],
        "source": row["source"],
        "content_sha256": row["content_sha256"],
        "counts": counts,
        "hits": hits,
        "nll_gain": float(np.mean(means["nll_gain"])),
        "mse_gain": float(np.mean(means["mse_gain"])),
        "nll_gain_by_level": np.mean(means["nll_gain"], axis=1),
        "mse_gain_by_level": np.mean(means["mse_gain"], axis=1),
        "normalized_scale_floor_fraction_A": floor_count["A"] / max(tau_count["A"], 1),
        "normalized_scale_floor_fraction_F": floor_count["F"] / max(tau_count["F"], 1),
        "activity_min": activity_min,
        "raw_scale_max_A": raw_scale_max["A"],
        "raw_scale_max_F": raw_scale_max["F"],
    }


def normalized_calibration_root_error(
    coverage: np.ndarray, nominal: np.ndarray, *, bins: np.ndarray | None = None
) -> float:
    values = np.asarray(coverage, dtype=np.float64)
    if bins is not None:
        values = values[:, :, bins, :]
    return float(
        np.sqrt(np.mean(np.square(values - nominal) / (nominal * (1.0 - nominal))))
    )


def aggregate_records(
    records: list[dict[str, Any]], sources: tuple[str, ...], nominal: np.ndarray
) -> dict[str, Any]:
    coverage_by_source: dict[str, dict[str, np.ndarray]] = {}
    counts_by_source: dict[str, np.ndarray] = {}
    source_metrics: dict[str, dict[str, float]] = {}
    for source in sources:
        subset = [record for record in records if record["source"] == source]
        if not subset:
            raise RuntimeError(f"bootstrap draw has no image for {source}")
        counts = np.sum([record["counts"] for record in subset], axis=0)
        if np.any(counts <= 0):
            raise RuntimeError(f"empty N2 gate cell for {source}")
        counts_by_source[source] = counts
        coverage_by_source[source] = {
            mode: np.sum([record["hits"][mode] for record in subset], axis=0)
            / counts[..., None]
            for mode in MODES
        }
        source_metrics[source] = {
            mode: normalized_calibration_root_error(coverage_by_source[source][mode], nominal)
            for mode in MODES
        }
    macro = {
        mode: np.mean([coverage_by_source[source][mode] for source in sources], axis=0)
        for mode in MODES
    }
    metrics = {
        "empirical_F_NCRE": normalized_calibration_root_error(macro[MODE_EMP_F], nominal),
        "empirical_F_tail_NCRE": normalized_calibration_root_error(
            macro[MODE_EMP_F], nominal, bins=np.asarray([NUM_BINS - 1])
        ),
        "empirical_F_worst_source_NCRE": max(
            source_metrics[source][MODE_EMP_F] for source in sources
        ),
        "raw_F_NCRE": normalized_calibration_root_error(macro[MODE_RAW_F], nominal),
        "raw_A_NCRE": normalized_calibration_root_error(macro[MODE_RAW_A], nominal),
    }
    metrics["raw_shape_improvement"] = metrics["raw_A_NCRE"] - metrics["raw_F_NCRE"]
    metrics["empirical_transfer_improvement"] = (
        metrics["raw_F_NCRE"] - metrics["empirical_F_NCRE"]
    )
    return {
        "metrics": metrics,
        "source_metrics": source_metrics,
        "coverage_by_source": coverage_by_source,
        "counts_by_source": counts_by_source,
        "macro_coverage": macro,
    }


def stratified_bootstrap(
    records: list[dict[str, Any]],
    sources: tuple[str, ...],
    nominal: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    point = aggregate_records(records, sources, nominal)
    scalar_names = tuple(point["metrics"]) + ("nll_gain", "mse_gain")
    grouped = {source: [record for record in records if record["source"] == source] for source in sources}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(replicates, dtype=np.float64) for name in scalar_names}
    for replicate in range(replicates):
        sampled: list[dict[str, Any]] = []
        for source in sources:
            values = grouped[source]
            sampled.extend(values[index] for index in rng.integers(0, len(values), len(values)))
        aggregate = aggregate_records(sampled, sources, nominal)["metrics"]
        for name in point["metrics"]:
            draws[name][replicate] = aggregate[name]
        for name in ("nll_gain", "mse_gain"):
            draws[name][replicate] = np.mean(
                [
                    np.mean([float(row[name]) for row in sampled if row["source"] == source])
                    for source in sources
                ]
            )
    intervals: dict[str, dict[str, float]] = {}
    point_scalars = dict(point["metrics"])
    for name in ("nll_gain", "mse_gain"):
        point_scalars[name] = float(
            np.mean(
                [
                    np.mean([float(row[name]) for row in records if row["source"] == source])
                    for source in sources
                ]
            )
        )
    for name in scalar_names:
        low, high = np.quantile(draws[name], [0.025, 0.975])
        intervals[name] = {
            "point": float(point_scalars[name]),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }
    return point, intervals


def serialize_aggregate(point: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": point["metrics"],
        "source_metrics": point["source_metrics"],
        "coverage_by_source": {
            source: {mode: values.tolist() for mode, values in modes.items()}
            for source, modes in point["coverage_by_source"].items()
        },
        "counts_by_source": {
            source: values.tolist() for source, values in point["counts_by_source"].items()
        },
        "macro_coverage": {mode: values.tolist() for mode, values in point["macro_coverage"].items()},
    }


def write_image_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fieldnames = [
        "path",
        "source",
        "content_sha256",
        "nll_gain",
        "mse_gain",
        "normalized_scale_floor_fraction_A",
        "normalized_scale_floor_fraction_F",
        "activity_min",
        "raw_scale_max_A",
        "raw_scale_max_F",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record[name] for name in fieldnames})


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol)
    verify_protocol_constants(protocol)
    train_rows, calibration_rows, gate_rows = read_real_roles(protocol)

    args.output.mkdir(parents=True, exist_ok=True)
    protected = tuple(args.output / name for name in protocol["run_policy"]["protected_outputs"])
    if any(path.exists() for path in protected):
        raise RuntimeError("N2 protected output exists; overwrite is forbidden")
    lock_path = args.output / ".run.lock"
    try:
        lock_handle = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError("N2 run lock exists; audit before manual removal") from exc
    lock_handle.write(json.dumps({"protocol_sha256": sha256_file(args.protocol)}))
    lock_handle.close()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = int(protocol["models"]["initialization_seed"])
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N2 device: {device}", flush=True)

    raw_range, raw_null, train_levels = extract_training_arrays(train_rows, protocol)
    epsilon = fit_activity_epsilon(
        raw_range,
        raw_null,
        train_levels,
        quantile=float(protocol["activity"]["epsilon_quantile"]),
        floor=float(protocol["activity"]["epsilon_floor"]),
    )
    model_a, model_f = make_matched_cldn_pair(seed=seed, device=device, dtype=torch.float32)
    initial_a = state_sha256(model_a)
    if initial_a != state_sha256(model_f) or parameter_count(model_a) != parameter_count(model_f):
        raise RuntimeError("N2 matched-model initialization failed")
    spec = protocol["models"]
    training = CLDNTrainingConfig(
        epochs=int(spec["epochs"]),
        batch_size=int(spec["token_batch_size"]),
        learning_rate=float(spec["learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
        max_grad_norm=float(spec["gradient_clip_norm"]),
        seed=int(spec["training_order_seed"]),
    )
    print("N2 training activity-only A", flush=True)
    history_a = train_cldn_model(
        model_a,
        raw_range,
        raw_null,
        train_levels,
        epsilon,
        use_range_shape=False,
        config=training,
    )
    print("N2 training full-shape F", flush=True)
    history_f = train_cldn_model(
        model_f,
        raw_range,
        raw_null,
        train_levels,
        epsilon,
        use_range_shape=True,
        config=training,
    )
    del raw_range, raw_null, train_levels

    checkpoint = {
        "protocol_sha256": sha256_file(args.protocol),
        "epsilon_by_level": epsilon.detach().cpu(),
        "model_a": {name: value.detach().cpu() for name, value in model_a.state_dict().items()},
        "model_f": {name: value.detach().cpu() for name, value in model_f.state_dict().items()},
        "history_a": history_a.epoch_raw_nll,
        "history_f": history_f.epoch_raw_nll,
        "initial_state_sha256": initial_a,
    }
    torch.save(checkpoint, args.output / "checkpoint.pt")

    model_a.eval()
    model_f.eval()
    calibration_fit = collect_calibration(
        calibration_rows, model_a, model_f, epsilon, protocol, device=device
    )
    (args.output / "calibration.json").write_text(
        json.dumps(calibration_fit, indent=2, sort_keys=True), encoding="utf-8"
    )
    records: list[dict[str, Any]] = []
    for image_index, row in enumerate(gate_rows, start=1):
        records.append(
            score_gate_image(
                row,
                calibration_fit,
                model_a,
                model_f,
                epsilon,
                protocol,
                device=device,
            )
        )
        print(f"N2 conditional gate {image_index}/{len(gate_rows)}", flush=True)

    sources = tuple(map(str, protocol["data"]["sources"]))
    nominal = np.asarray(protocol["calibration"]["nominal_central_coverages"], dtype=np.float64)
    point, intervals = stratified_bootstrap(
        records,
        sources,
        nominal,
        replicates=int(protocol["bootstrap"]["replicates"]),
        seed=int(protocol["bootstrap"]["seed"]),
    )
    minimum_gate_support = int(protocol["calibration"]["minimum_gate_tokens_per_source_cell_bin"])
    gate_supports_met = all(
        np.all(values >= minimum_gate_support) for values in point["counts_by_source"].values()
    )
    pass_spec = protocol["pass"]
    source_nll = {
        source: float(np.mean([record["nll_gain"] for record in records if record["source"] == source]))
        for source in sources
    }
    source_positive_images = {
        source: int(np.count_nonzero([record["nll_gain"] > 0 for record in records if record["source"] == source]))
        for source in sources
    }
    raw_shape_source = {
        source: point["source_metrics"][source][MODE_RAW_A]
        - point["source_metrics"][source][MODE_RAW_F]
        for source in sources
    }
    maximum_floor = max(
        max(record["normalized_scale_floor_fraction_A"] for record in records),
        max(record["normalized_scale_floor_fraction_F"] for record in records),
    )
    finite = all(
        np.isfinite(value)
        for record in records
        for name, value in record.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    ) and np.all(np.isfinite(epsilon.numpy()))
    checks = {
        "range_nll_gain": intervals["nll_gain"]["ci95_low"] > float(pass_spec["range_nll_gain_lower_ci_strictly_above"]),
        "range_mse_gain": intervals["mse_gain"]["ci95_low"] > float(pass_spec["range_mse_gain_lower_ci_strictly_above"]),
        "range_nll_gain_each_source": all(value > 0 for value in source_nll.values()),
        "positive_images_each_source": all(
            value >= int(pass_spec["range_nll_gain_positive_images_per_source_at_least"])
            for value in source_positive_images.values()
        ),
        "empirical_F_NCRE": intervals["empirical_F_NCRE"]["ci95_high"] < float(pass_spec["empirical_F_NCRE_upper_ci_strictly_below"]),
        "empirical_F_tail_NCRE": intervals["empirical_F_tail_NCRE"]["ci95_high"] < float(pass_spec["empirical_F_tail_NCRE_upper_ci_strictly_below"]),
        "empirical_F_worst_source_NCRE": intervals["empirical_F_worst_source_NCRE"]["ci95_high"] < float(pass_spec["empirical_F_worst_source_NCRE_upper_ci_strictly_below"]),
        "raw_shape_improvement": intervals["raw_shape_improvement"]["ci95_low"] > float(pass_spec["raw_shape_improvement_lower_ci_strictly_above"]),
        "raw_shape_improvement_each_source": all(value > 0 for value in raw_shape_source.values()),
        "empirical_transfer_improvement": intervals["empirical_transfer_improvement"]["ci95_low"] > float(pass_spec["empirical_transfer_improvement_lower_ci_strictly_above"]),
        "scale_bin_edges": bool(calibration_fit["all_scale_bin_edges_strict"]),
        "empirical_thresholds": bool(calibration_fit["all_empirical_thresholds_strict"]),
        "calibration_supports": bool(calibration_fit["minimum_calibration_supports_met"]),
        "gate_supports": bool(gate_supports_met),
        "normalized_scale_floor": maximum_floor <= float(pass_spec["maximum_normalized_scale_floor_fraction"]),
        "finite": bool(finite),
    }
    passed = all(checks.values())
    result = protocol["decision"]["success_label"] if passed else protocol["decision"]["failure_label"]
    metrics = {
        "result": result,
        "passed": passed,
        "checks": checks,
        "intervals": intervals,
        "source_nll_gain": source_nll,
        "source_positive_images": source_positive_images,
        "source_raw_shape_improvement": raw_shape_source,
        "maximum_normalized_scale_floor_fraction": maximum_floor,
        "epsilon_by_level": epsilon.tolist(),
        "aggregate": serialize_aggregate(point),
        "training": {
            "activity_only_epoch_raw_nll": list(history_a.epoch_raw_nll),
            "full_shape_epoch_raw_nll": list(history_f.epoch_raw_nll),
            "parameter_count_each": parameter_count(model_a),
        },
        "data": {
            "model_train_images": len(train_rows),
            "calibration_images": len(calibration_rows),
            "conditional_gate_images": len(gate_rows),
            "all_real": True,
        },
        "protocol_sha256": sha256_file(args.protocol),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_image_csv(args.output / "per_image.csv", records)
    report = [
        "# SRN-CPL N2 CLDN development result",
        "",
        f"Result: `{result}`",
        "",
        f"- range NLL gain: {intervals['nll_gain']}",
        f"- range normalized-MSE gain: {intervals['mse_gain']}",
        f"- empirical F NCRE: {intervals['empirical_F_NCRE']}",
        f"- raw A minus raw F NCRE: {intervals['raw_shape_improvement']}",
        f"- checks: {checks}",
        "",
        "This is a real-only development gate. It is not a detector evaluation and does not unlock target data.",
    ]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps({"result": result, "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
