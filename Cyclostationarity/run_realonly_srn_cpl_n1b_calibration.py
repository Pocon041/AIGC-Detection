from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy import stats

from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    expand_all_targets,
)
from run_realonly_srn_cpl_n1_dev import (
    raw_token_levels,
    sha256_file,
    state_sha256,
)


NUM_LEVELS = 3
NUM_TARGETS = 3
NUM_BINS = 4
MODE_EMP_F = "empirical_F"
MODE_RAW_F = "raw_F"
MODE_RAW_N = "raw_N"
MODES = (MODE_EMP_F, MODE_RAW_F, MODE_RAW_N)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SRN-CPL N1b fixed-checkpoint real-only calibration gate."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("srn_cpl_n1b_calibration_protocol_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/realonly_srn_cpl_n1b_calibration"),
    )
    return parser.parse_args()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("N1b protocol is not frozen")
    if protocol.get("status") != "development_real_only_non_unlocking":
        raise RuntimeError("N1b must remain a non-unlocking real-only gate")
    return protocol


def selection_key(seed: str, source: str, content_sha256: str) -> str:
    payload = f"{seed}\0{source}\0{content_sha256}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def selection_digest(role: str, rows: Iterable[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{role},{row['source']},{row['content_sha256']}\n".encode("utf-8")
        )
    return digest.hexdigest()


def verify_frozen_inputs(protocol: dict[str, Any]) -> None:
    for name in ("real_crosswalk", "n1_protocol", "n1_checkpoint", "n1_metrics"):
        parent = protocol["parents"][name]
        path = Path(parent["path"])
        if not path.is_file() or sha256_file(path) != str(parent["sha256"]):
            raise RuntimeError(f"frozen N1b parent hash mismatch: {name}")

    metrics_parent = protocol["parents"]["n1_metrics"]
    metrics = json.loads(Path(metrics_parent["path"]).read_text(encoding="utf-8"))
    if metrics.get("result") != metrics_parent["required_result"]:
        raise RuntimeError("frozen N1 result changed")
    failed = sorted(name for name, passed in metrics.get("checks", {}).items() if not passed)
    if failed != [metrics_parent["required_only_failed_check"]]:
        raise RuntimeError(f"N1b requires exactly the frozen N1 upper-scale failure, got {failed}")

    implementations = protocol["implementation_hashes"]
    paths = {
        "runner": Path(__file__),
        "n1_runner": Path("run_realonly_srn_cpl_n1_dev.py"),
        "neural_core": Path("cyclo_pilot/srn_cpl_neural.py"),
        "range_null": Path("cyclo_pilot/srn_range_null.py"),
    }
    for name, path in paths.items():
        expected = str(implementations[name])
        if expected == "TO_BE_FROZEN" or sha256_file(path) != expected:
            raise RuntimeError(f"frozen N1b implementation hash mismatch: {name}")


def verify_protocol_constants(protocol: dict[str, Any]) -> None:
    calibration = protocol["calibration"]
    operator = protocol["frozen_operator"]
    preprocessing = protocol["preprocessing"]
    checks = {
        "levels": int(preprocessing["levels"]) == NUM_LEVELS,
        "targets": NUM_TARGETS == 3,
        "bins": len(calibration["scale_bin_quantiles"]) - 1 == NUM_BINS,
        "scale_quantiles": list(map(float, calibration["scale_bin_quantiles"]))
        == [0.0, 0.5, 0.9, 0.99, 1.0],
        "coverages": list(map(float, calibration["nominal_central_coverages"]))
        == [0.5, 0.8, 0.95],
        "df": float(operator["degrees_of_freedom"]) == 5.0,
        "scale_floor": float(operator["scale_floor"]) == 1.0e-3,
        "stride": int(preprocessing["stride"]) == 1,
        "no_training": bool(protocol["run_policy"]["training_forbidden"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"N1b protocol/code constant mismatch: {failed}")


def read_real_roles(
    protocol: dict[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    parent = protocol["parents"]["real_crosswalk"]
    with Path(parent["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int(parent["rows"]):
        raise RuntimeError("unexpected N1b crosswalk row count")
    required = {"path", "source", "label", "lpics_role", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("N1b crosswalk lacks required columns")
    if any(row["label"].strip().lower() != parent["required_label"] for row in rows):
        raise RuntimeError("N1b crosswalk contains a non-real row")
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError("duplicate path in N1b crosswalk")
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate content in N1b crosswalk")

    data = protocol["data"]
    sources = tuple(map(str, data["sources"]))
    role_column = str(data["role_column"])
    calibration_role = str(data["calibration_role"])
    gate_role = str(data["gate_role"])
    calibration_rows: list[dict[str, str]] = []
    gate_rows: list[dict[str, str]] = []
    for source in sources:
        source_calibration = sorted(
            [
                row
                for row in rows
                if row["source"] == source and row[role_column] == calibration_role
            ],
            key=lambda row: row["content_sha256"],
        )
        if len(source_calibration) != int(data["calibration_images_per_source"]):
            raise RuntimeError(f"unexpected N1b calibration count for {source}")
        calibration_rows.extend(source_calibration)

        candidates = [
            row
            for row in rows
            if row["source"] == source and row[role_column] == gate_role
        ]
        if len(candidates) != int(data["gate_candidates_per_source"]):
            raise RuntimeError(f"unexpected N1b gate candidate count for {source}")
        seed = str(data["gate_hash_seed"])
        candidates.sort(
            key=lambda row: (
                selection_key(seed, source, row["content_sha256"]),
                row["content_sha256"],
            )
        )
        gate_rows.extend(candidates[: int(data["gate_images_per_source"])])

    if selection_digest("calibration", calibration_rows) != str(
        data["calibration_selection_digest"]
    ):
        raise RuntimeError("N1b calibration selection digest mismatch")
    if selection_digest("gate", gate_rows) != str(data["gate_selection_digest"]):
        raise RuntimeError("N1b gate selection digest mismatch")

    calibration_paths = {row["path"].lower() for row in calibration_rows}
    calibration_content = {row["content_sha256"] for row in calibration_rows}
    if calibration_paths & {row["path"].lower() for row in gate_rows}:
        raise RuntimeError("N1b calibration/gate path overlap")
    if calibration_content & {row["content_sha256"] for row in gate_rows}:
        raise RuntimeError("N1b calibration/gate content overlap")
    used_roles = set(map(str, data["n1_used_roles"]))
    used_content = {
        row["content_sha256"] for row in rows if row[role_column] in used_roles
    }
    if used_content & (calibration_content | {row["content_sha256"] for row in gate_rows}):
        raise RuntimeError("N1b role overlaps content used by N1")

    # Verify registered content before any image decoder is invoked.
    for row in calibration_rows + gate_rows:
        path = Path(row["path"])
        if not path.is_file() or sha256_file(path) != row["content_sha256"]:
            raise RuntimeError(f"N1b registered real content mismatch: {path}")
    return calibration_rows, gate_rows


def load_frozen_operator(
    protocol: dict[str, Any], device: torch.device
) -> tuple[MaskedStudentTCPL, MaskedStudentTCPL, PerLevelRobustStandardizer]:
    checkpoint_path = Path(protocol["parents"]["n1_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required_protocol = protocol["parents"]["n1_checkpoint"][
        "required_protocol_sha256"
    ]
    if checkpoint.get("protocol_sha256") != required_protocol:
        raise RuntimeError("N1b checkpoint protocol anchor mismatch")
    model_n, model_f = MaskedStudentTCPL(), MaskedStudentTCPL()
    model_n.load_state_dict(checkpoint["model_n"], strict=True)
    model_f.load_state_dict(checkpoint["model_f"], strict=True)
    standardizer = PerLevelRobustStandardizer.from_state_dict(
        checkpoint["standardizer"]
    )
    model_n.to(device).eval()
    model_f.to(device).eval()
    for model in (model_n, model_f):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return model_n, model_f, standardizer


def _predict_batch(
    range_context: torch.Tensor,
    null: torch.Tensor,
    level: int,
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    level_index = torch.full((len(null),), level, dtype=torch.long)
    standardized_range, standardized_null = standardizer.transform(
        range_context, null, level_index
    )
    expanded = expand_all_targets(
        standardized_range, standardized_null, level_index
    )
    target = expanded.target_value.to(device)
    arguments = (
        expanded.range_context.to(device),
        expanded.null.to(device),
        expanded.level_index.to(device),
        expanded.target_index.to(device),
    )
    with torch.no_grad():
        mean_n, scale_n = model_n(*arguments, use_range=False)
        mean_f, scale_f = model_f(*arguments, use_range=True)
    z_n = (target - mean_n) / scale_n
    z_f = (target - mean_f) / scale_f
    values = {
        "target_index": expanded.target_index.numpy(),
        "scale_n": scale_n.cpu().numpy(),
        "scale_f": scale_f.cpu().numpy(),
        "abs_z_n": torch.abs(z_n).cpu().numpy(),
        "abs_z_f": torch.abs(z_f).cpu().numpy(),
    }
    if not all(np.all(np.isfinite(value)) for value in values.values()):
        raise FloatingPointError("non-finite N1b operator output")
    return values


def fit_calibration_cell(
    scales: np.ndarray,
    absolute_standardized_residuals: np.ndarray,
    *,
    scale_quantiles: np.ndarray,
    nominal_coverages: tuple[float, ...],
    minimum_tokens_per_bin: int,
) -> dict[str, Any]:
    """Fit one frozen scale-stratified empirical absolute-residual CDF."""

    scale_values = np.asarray(scales, dtype=np.float64)
    residual_values = np.asarray(absolute_standardized_residuals, dtype=np.float64)
    quantiles = np.asarray(scale_quantiles, dtype=np.float64)
    if scale_values.ndim != 1 or residual_values.shape != scale_values.shape:
        raise ValueError("N1b calibration arrays must be matched vectors")
    if not np.all(np.isfinite(scale_values)) or not np.all(
        np.isfinite(residual_values)
    ):
        raise FloatingPointError("non-finite N1b calibration vector")
    if np.any(scale_values <= 0.0) or np.any(residual_values < 0.0):
        raise ValueError("invalid N1b scale or absolute residual")
    if quantiles.tolist() != [0.0, 0.5, 0.9, 0.99, 1.0]:
        raise ValueError("N1b scale quantiles are not frozen")
    if tuple(map(float, nominal_coverages)) != (0.5, 0.8, 0.95):
        raise ValueError("N1b nominal coverages are not frozen")
    if minimum_tokens_per_bin < 1:
        raise ValueError("minimum_tokens_per_bin must be positive")

    full_quantiles = np.quantile(scale_values, quantiles, method="linear")
    operational_edges = full_quantiles[1:-1]
    bin_index = np.searchsorted(operational_edges, scale_values, side="right")
    thresholds = np.empty((NUM_BINS, len(nominal_coverages)), dtype=np.float64)
    counts = np.empty(NUM_BINS, dtype=np.int64)
    for bin_number in range(NUM_BINS):
        values = residual_values[bin_index == bin_number]
        counts[bin_number] = len(values)
        if len(values) == 0:
            thresholds[bin_number] = np.nan
        else:
            thresholds[bin_number] = np.quantile(
                values, nominal_coverages, method="higher"
            )
    return {
        "scale_quantiles": full_quantiles,
        "operational_edges": operational_edges,
        "empirical_abs_z_thresholds": thresholds,
        "bin_counts": counts,
        "scale_edges_strict": bool(np.all(np.diff(full_quantiles) > 0.0)),
        "thresholds_strict": bool(
            np.all(np.isfinite(thresholds))
            and np.all(np.diff(thresholds, axis=1) > 0.0)
        ),
        "minimum_support_met": bool(np.all(counts >= minimum_tokens_per_bin)),
    }


def collect_calibration(
    rows: list[dict[str, str]],
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    del model_n  # Empirical calibration is intentionally fitted to F only.
    batch_size = int(protocol["frozen_operator"]["token_batch_size"])
    stride = int(protocol["preprocessing"]["stride"])
    scale_chunks: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    residual_chunks: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for image_index, row in enumerate(rows, start=1):
        for level, (range_context, null) in enumerate(
            raw_token_levels(Path(row["path"]), protocol, stride=stride)
        ):
            for start in range(0, len(null), batch_size):
                stop = min(start + batch_size, len(null))
                level_index = torch.full((stop - start,), level, dtype=torch.long)
                standardized_range, standardized_null = standardizer.transform(
                    range_context[start:stop], null[start:stop], level_index
                )
                expanded = expand_all_targets(
                    standardized_range, standardized_null, level_index
                )
                with torch.no_grad():
                    mean_f, scale_f = model_f(
                        expanded.range_context.to(device),
                        expanded.null.to(device),
                        expanded.level_index.to(device),
                        expanded.target_index.to(device),
                        use_range=True,
                    )
                target = expanded.target_value.to(device)
                abs_z_f = torch.abs((target - mean_f) / scale_f)
                targets = expanded.target_index.numpy()
                scales = scale_f.cpu().numpy()
                residuals = abs_z_f.cpu().numpy()
                if not np.all(np.isfinite(scales)) or not np.all(np.isfinite(residuals)):
                    raise FloatingPointError("non-finite N1b calibration output")
                for target_index in range(NUM_TARGETS):
                    mask = targets == target_index
                    scale_chunks[(level, target_index)].append(
                        np.asarray(scales[mask], dtype=np.float32)
                    )
                    residual_chunks[(level, target_index)].append(
                        np.asarray(residuals[mask], dtype=np.float32)
                    )
        print(f"N1b calibration {image_index}/{len(rows)}", flush=True)

    quantiles = np.asarray(protocol["calibration"]["scale_bin_quantiles"], dtype=np.float64)
    coverages = tuple(
        map(float, protocol["calibration"]["nominal_central_coverages"])
    )
    minimum = int(protocol["calibration"]["minimum_calibration_tokens_per_cell_bin"])
    cells: dict[str, Any] = {}
    all_edges_strict = True
    all_thresholds_strict = True
    minimum_supports_met = True
    for level in range(NUM_LEVELS):
        for target_index in range(NUM_TARGETS):
            key = (level, target_index)
            scales = np.concatenate(scale_chunks.pop(key)).astype(np.float64)
            residuals = np.concatenate(residual_chunks.pop(key)).astype(np.float64)
            fitted = fit_calibration_cell(
                scales,
                residuals,
                scale_quantiles=quantiles,
                nominal_coverages=coverages,
                minimum_tokens_per_bin=minimum,
            )
            all_edges_strict &= fitted["scale_edges_strict"]
            all_thresholds_strict &= fitted["thresholds_strict"]
            minimum_supports_met &= fitted["minimum_support_met"]
            cells[f"level{level + 1}_target{target_index}"] = {
                "scale_quantiles": fitted["scale_quantiles"].tolist(),
                "operational_edges": fitted["operational_edges"].tolist(),
                "empirical_abs_z_thresholds": fitted[
                    "empirical_abs_z_thresholds"
                ].tolist(),
                "bin_counts": fitted["bin_counts"].tolist(),
            }
    return {
        "cells": cells,
        "all_scale_bin_edges_strict": all_edges_strict,
        "all_empirical_thresholds_strict": all_thresholds_strict,
        "minimum_supports_met": minimum_supports_met,
    }


def score_gate_image(
    row: dict[str, str],
    calibration: dict[str, Any],
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    coverages = np.asarray(
        protocol["calibration"]["nominal_central_coverages"], dtype=np.float64
    )
    df = float(protocol["frozen_operator"]["degrees_of_freedom"])
    raw_thresholds = stats.t.ppf((1.0 + coverages) / 2.0, df=df)
    floor = float(protocol["frozen_operator"]["scale_floor"])
    batch_size = int(protocol["frozen_operator"]["token_batch_size"])
    stride = int(protocol["preprocessing"]["stride"])
    counts = np.zeros((NUM_LEVELS, NUM_TARGETS, NUM_BINS), dtype=np.int64)
    hits = {
        mode: np.zeros((NUM_LEVELS, NUM_TARGETS, NUM_BINS, len(coverages)), dtype=np.int64)
        for mode in MODES
    }
    floor_count = {"N": 0, "F": 0}
    scale_count = {"N": 0, "F": 0}
    scale_min = {"N": math.inf, "F": math.inf}
    scale_max = {"N": -math.inf, "F": -math.inf}

    for level, (range_context, null) in enumerate(
        raw_token_levels(Path(row["path"]), protocol, stride=stride)
    ):
        for start in range(0, len(null), batch_size):
            stop = min(start + batch_size, len(null))
            predicted = _predict_batch(
                range_context[start:stop],
                null[start:stop],
                level,
                model_n,
                model_f,
                standardizer,
                device=device,
            )
            for name, field in (("N", "scale_n"), ("F", "scale_f")):
                values = predicted[field]
                floor_count[name] += int(np.count_nonzero(values <= 1.01 * floor))
                scale_count[name] += int(values.size)
                scale_min[name] = min(scale_min[name], float(values.min()))
                scale_max[name] = max(scale_max[name], float(values.max()))

            for target_index in range(NUM_TARGETS):
                target_mask = predicted["target_index"] == target_index
                scale_f = predicted["scale_f"][target_mask]
                abs_z_f = predicted["abs_z_f"][target_mask]
                abs_z_n = predicted["abs_z_n"][target_mask]
                cell = calibration["cells"][
                    f"level{level + 1}_target{target_index}"
                ]
                edges = np.asarray(cell["operational_edges"], dtype=np.float64)
                empirical_thresholds = np.asarray(
                    cell["empirical_abs_z_thresholds"], dtype=np.float64
                )
                bins = np.searchsorted(edges, scale_f, side="right")
                for bin_number in range(NUM_BINS):
                    mask = bins == bin_number
                    counts[level, target_index, bin_number] += int(np.count_nonzero(mask))
                    if not np.any(mask):
                        continue
                    hits[MODE_EMP_F][level, target_index, bin_number] += np.count_nonzero(
                        abs_z_f[mask, None]
                        <= empirical_thresholds[bin_number][None, :],
                        axis=0,
                    )
                    hits[MODE_RAW_F][level, target_index, bin_number] += np.count_nonzero(
                        abs_z_f[mask, None] <= raw_thresholds[None, :], axis=0
                    )
                    hits[MODE_RAW_N][level, target_index, bin_number] += np.count_nonzero(
                        abs_z_n[mask, None] <= raw_thresholds[None, :], axis=0
                    )
    return {
        "path": row["path"],
        "source": row["source"],
        "content_sha256": row["content_sha256"],
        "counts": counts,
        "hits": hits,
        "scale_floor_fraction_N": floor_count["N"] / max(scale_count["N"], 1),
        "scale_floor_fraction_F": floor_count["F"] / max(scale_count["F"], 1),
        "scale_min_N": scale_min["N"],
        "scale_max_N": scale_max["N"],
        "scale_min_F": scale_min["F"],
        "scale_max_F": scale_max["F"],
    }


def normalized_calibration_root_error(
    coverage: np.ndarray,
    nominal: np.ndarray,
    *,
    bins: slice | np.ndarray | None = None,
) -> float:
    values = np.asarray(coverage, dtype=np.float64)
    if bins is not None:
        values = values[:, :, bins, :]
    denominator = nominal * (1.0 - nominal)
    return float(np.sqrt(np.mean(np.square(values - nominal) / denominator)))


def aggregate_records(
    records: list[dict[str, Any]], sources: tuple[str, ...], nominal: np.ndarray
) -> dict[str, Any]:
    coverage_by_source: dict[str, dict[str, np.ndarray]] = {}
    counts_by_source: dict[str, np.ndarray] = {}
    for source in sources:
        subset = [record for record in records if record["source"] == source]
        if not subset:
            raise RuntimeError(f"N1b bootstrap draw has no image for {source}")
        counts = np.sum([record["counts"] for record in subset], axis=0)
        if np.any(counts <= 0):
            raise RuntimeError(f"N1b empty gate cell for source {source}")
        counts_by_source[source] = counts
        coverage_by_source[source] = {
            mode: np.sum([record["hits"][mode] for record in subset], axis=0)
            / counts[..., None]
            for mode in MODES
        }

    macro_coverage = {
        mode: np.mean(
            [coverage_by_source[source][mode] for source in sources], axis=0
        )
        for mode in MODES
    }
    source_metrics = {
        source: {
            mode: normalized_calibration_root_error(
                coverage_by_source[source][mode], nominal
            )
            for mode in MODES
        }
        for source in sources
    }
    metrics = {
        "empirical_F_NCRE": normalized_calibration_root_error(
            macro_coverage[MODE_EMP_F], nominal
        ),
        "empirical_F_tail_NCRE": normalized_calibration_root_error(
            macro_coverage[MODE_EMP_F], nominal, bins=np.asarray([NUM_BINS - 1])
        ),
        "empirical_F_worst_source_NCRE": max(
            source_metrics[source][MODE_EMP_F] for source in sources
        ),
        "raw_F_NCRE": normalized_calibration_root_error(
            macro_coverage[MODE_RAW_F], nominal
        ),
        "raw_N_NCRE": normalized_calibration_root_error(
            macro_coverage[MODE_RAW_N], nominal
        ),
    }
    metrics["raw_range_improvement"] = metrics["raw_N_NCRE"] - metrics["raw_F_NCRE"]
    metrics["empirical_transfer_improvement"] = (
        metrics["raw_F_NCRE"] - metrics["empirical_F_NCRE"]
    )
    return {
        "metrics": metrics,
        "source_metrics": source_metrics,
        "coverage_by_source": coverage_by_source,
        "macro_coverage": macro_coverage,
        "counts_by_source": counts_by_source,
    }


def stratified_image_bootstrap(
    records: list[dict[str, Any]],
    sources: tuple[str, ...],
    nominal: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    point = aggregate_records(records, sources, nominal)
    grouped = {
        source: [record for record in records if record["source"] == source]
        for source in sources
    }
    rng = np.random.default_rng(seed)
    names = tuple(point["metrics"])
    draws = {name: np.empty(replicates, dtype=np.float64) for name in names}
    for replicate in range(replicates):
        sampled: list[dict[str, Any]] = []
        for source in sources:
            values = grouped[source]
            indices = rng.integers(0, len(values), size=len(values))
            sampled.extend(values[index] for index in indices)
        metrics = aggregate_records(sampled, sources, nominal)["metrics"]
        for name in names:
            draws[name][replicate] = metrics[name]
    intervals = {}
    for name in names:
        low, high = np.quantile(draws[name], [0.025, 0.975])
        intervals[name] = {
            "point": float(point["metrics"][name]),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }
    return point, intervals


def write_cell_csv(
    path: Path,
    records: list[dict[str, Any]],
    coverages: tuple[float, ...],
) -> None:
    fieldnames = [
        "path",
        "source",
        "content_sha256",
        "level",
        "target",
        "scale_bin",
        "count",
    ] + [f"{mode}_coverage_{alpha:.2f}" for mode in MODES for alpha in coverages]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            for level in range(NUM_LEVELS):
                for target in range(NUM_TARGETS):
                    for bin_number in range(NUM_BINS):
                        count = int(record["counts"][level, target, bin_number])
                        row: dict[str, Any] = {
                            "path": record["path"],
                            "source": record["source"],
                            "content_sha256": record["content_sha256"],
                            "level": level + 1,
                            "target": target,
                            "scale_bin": bin_number,
                            "count": count,
                        }
                        for mode in MODES:
                            for alpha_index, alpha in enumerate(coverages):
                                row[f"{mode}_coverage_{alpha:.2f}"] = (
                                    record["hits"][mode][
                                        level, target, bin_number, alpha_index
                                    ]
                                    / count
                                    if count
                                    else math.nan
                                )
                        writer.writerow(row)


def serializable_aggregate(point: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": point["metrics"],
        "source_metrics": point["source_metrics"],
        "coverage_by_source": {
            source: {
                mode: values.tolist() for mode, values in modes.items()
            }
            for source, modes in point["coverage_by_source"].items()
        },
        "macro_coverage": {
            mode: values.tolist() for mode, values in point["macro_coverage"].items()
        },
        "counts_by_source": {
            source: values.tolist()
            for source, values in point["counts_by_source"].items()
        },
    }


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol)
    verify_protocol_constants(protocol)
    calibration_rows, gate_rows = read_real_roles(protocol)

    args.output.mkdir(parents=True, exist_ok=True)
    protected = tuple(
        args.output / name for name in protocol["run_policy"]["protected_outputs"]
    )
    if any(path.exists() for path in protected):
        raise RuntimeError("N1b protected output exists; overwrite is forbidden")
    lock_path = args.output / ".run.lock"
    try:
        lock_handle = lock_path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError("N1b exclusive lock exists; audit before removal") from error
    lock_handle.write(json.dumps({"protocol_sha256": sha256_file(args.protocol)}))
    lock_handle.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_n, model_f, standardizer = load_frozen_operator(protocol, device)
    initial_hashes = {"N": state_sha256(model_n), "F": state_sha256(model_f)}
    calibration = collect_calibration(
        calibration_rows,
        model_n,
        model_f,
        standardizer,
        protocol,
        device=device,
    )
    (args.output / "calibration.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    records = []
    for image_index, row in enumerate(gate_rows, start=1):
        records.append(
            score_gate_image(
                row,
                calibration,
                model_n,
                model_f,
                standardizer,
                protocol,
                device=device,
            )
        )
        print(f"N1b independent gate {image_index}/{len(gate_rows)}", flush=True)
    final_hashes = {"N": state_sha256(model_n), "F": state_sha256(model_f)}
    unchanged = initial_hashes == final_hashes

    sources = tuple(map(str, protocol["data"]["sources"]))
    coverages = tuple(
        map(float, protocol["calibration"]["nominal_central_coverages"])
    )
    nominal = np.asarray(coverages, dtype=np.float64)
    bootstrap_spec = protocol["bootstrap"]
    point, intervals = stratified_image_bootstrap(
        records,
        sources,
        nominal,
        replicates=int(bootstrap_spec["replicates"]),
        seed=int(bootstrap_spec["seed"]),
    )
    minimum_gate = int(
        protocol["calibration"]["minimum_gate_tokens_per_source_cell_bin"]
    )
    gate_supports_met = all(
        np.all(point["counts_by_source"][source] >= minimum_gate)
        for source in sources
    )
    maximum_floor = max(
        max(record["scale_floor_fraction_N"], record["scale_floor_fraction_F"])
        for record in records
    )
    all_finite = all(
        math.isfinite(float(value))
        for record in records
        for key, value in record.items()
        if key.startswith("scale_")
    ) and all(
        np.all(np.isfinite(array))
        for record in records
        for array in (record["counts"], *record["hits"].values())
    )

    pass_spec = protocol["pass"]
    source_raw_improvements = {
        source: point["source_metrics"][source][MODE_RAW_N]
        - point["source_metrics"][source][MODE_RAW_F]
        for source in sources
    }
    checks = {
        "empirical_F_NCRE": intervals["empirical_F_NCRE"]["ci95_high"]
        < float(pass_spec["empirical_F_NCRE_upper_ci_strictly_below"]),
        "empirical_F_tail_NCRE": intervals["empirical_F_tail_NCRE"]["ci95_high"]
        < float(pass_spec["empirical_F_tail_NCRE_upper_ci_strictly_below"]),
        "empirical_F_worst_source_NCRE": intervals[
            "empirical_F_worst_source_NCRE"
        ]["ci95_high"]
        < float(pass_spec["empirical_F_worst_source_NCRE_upper_ci_strictly_below"]),
        "raw_range_improvement": intervals["raw_range_improvement"]["ci95_low"]
        > float(pass_spec["raw_range_improvement_lower_ci_strictly_above"]),
        "raw_range_improvement_each_source": all(
            value
            > float(pass_spec["raw_range_improvement_each_source_point_strictly_above"])
            for value in source_raw_improvements.values()
        ),
        "empirical_transfer_improvement": intervals[
            "empirical_transfer_improvement"
        ]["ci95_low"]
        > float(pass_spec["empirical_transfer_improvement_lower_ci_strictly_above"]),
        "scale_floor": maximum_floor
        <= float(pass_spec["maximum_scale_floor_fraction"]),
        "scale_bin_edges": bool(calibration["all_scale_bin_edges_strict"])
        == bool(pass_spec["all_scale_bin_edges_strict"]),
        "empirical_thresholds": bool(
            calibration["all_empirical_thresholds_strict"]
        )
        == bool(pass_spec["all_empirical_thresholds_strict"]),
        "finite": all_finite == bool(pass_spec["all_values_finite"]),
        "supports": (
            bool(calibration["minimum_supports_met"]) and gate_supports_met
        )
        == bool(pass_spec["minimum_supports_met"]),
        "checkpoint_unchanged": unchanged,
    }
    passed = all(checks.values())

    write_cell_csv(args.output / "gate_cells.csv", records, coverages)
    image_audit = [
        {
            key: value
            for key, value in record.items()
            if key not in {"counts", "hits"}
        }
        for record in records
    ]
    metrics = {
        "protocol": {
            "path": str(args.protocol),
            "sha256": sha256_file(args.protocol),
            "status": protocol["status"],
        },
        "result": protocol["decision"]["success_label"]
        if passed
        else protocol["decision"]["failure_label"],
        "non_unlocking": True,
        "checks": checks,
        "bootstrap": intervals,
        "point": serializable_aggregate(point),
        "source_raw_range_improvements": source_raw_improvements,
        "maximum_scale_floor_fraction": maximum_floor,
        "gate_supports_met": gate_supports_met,
        "checkpoint": {
            "initial_state_sha256": initial_hashes,
            "final_state_sha256": final_hashes,
            "unchanged": unchanged,
        },
        "image_audit": image_audit,
        "selection": {
            "calibration_digest": selection_digest("calibration", calibration_rows),
            "gate_digest": selection_digest("gate", gate_rows),
            "calibration_images": len(calibration_rows),
            "gate_images": len(gate_rows),
        },
        "access_audit": {
            "unique_real_images": len(calibration_rows) + len(gate_rows),
            "real_decodes": len(calibration_rows) + len(gate_rows),
            "fake_images": 0,
            "genimage_evaluation_images": 0,
            "chameleon_images": 0,
            "dda_coco_images": 0,
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = [
        "# SRN-CPL N1b fixed-operator real-only calibration gate",
        "",
        f"Result: **{metrics['result']}**.",
        "",
        "N1 remains failed; this result cannot retroactively change N1.",
        "",
        f"Bootstrap metrics: {intervals}",
        f"Per-source raw N-minus-F improvements: {source_raw_improvements}",
        f"Checks: {checks}",
        "",
        "No parameter changed and no fake, GenImage evaluation, Chameleon, or DDA-COCO image was loaded.",
    ]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps({"result": metrics["result"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
