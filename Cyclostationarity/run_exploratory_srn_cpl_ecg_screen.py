"""Quick, non-unlocking GenImage screen for frozen SRN-CPL coding gaps.

All candidate scores share one frozen-operator feature extraction per image.
Only fresh real ``score_fit`` rows fit score centers, scales, and covariance.
The historical Nyquist CSV is used strictly as a three-column path/label/
generator manifest; none of its historical feature or score columns is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf

from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    STUDENT_T_DF,
    expand_all_targets,
)
from run_realonly_srn_cpl_n1_dev import raw_token_levels


ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = ROOT / "srn_cpl_ecg_exploratory_screen_v1.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "exploratory_srn_cpl_ecg_screen"
ROBUST_SCALE_FACTOR = 1.4826
ROBUST_SCALE_FLOOR = 1.0e-6
WINSOR_QUANTILES = (0.01, 0.99)
PRIMARY_SCORES = ("ECG12", "ECG1C", "ECG2D")
DIAGNOSTIC_SCORES = ("ECG2D_envelope", "D1_diagnostic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exploratory frozen SRN-CPL entropy coding-gap screen."
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if (
        protocol.get("version") != "1.0-frozen"
        or not protocol.get("locked")
        or protocol.get("status") != "exploratory_non_unlocking"
    ):
        raise RuntimeError("ECG exploratory protocol is not frozen/non-unlocking")
    return protocol


def verify_parent(path_spec: Mapping[str, Any], name: str) -> Path:
    path = ROOT / str(path_spec["path"])
    if not path.is_file():
        raise RuntimeError(f"missing frozen ECG parent: {name}")
    observed = sha256_file(path)
    if observed != str(path_spec["sha256"]):
        raise RuntimeError(f"frozen ECG parent hash mismatch: {name}")
    return path


def verify_frozen_inputs(protocol: Mapping[str, Any]) -> dict[str, Path]:
    parents = protocol["parents"]
    paths = {
        name: verify_parent(parents[name], name)
        for name in (
            "checkpoint",
            "n1_protocol",
            "fresh_real_manifest",
            "genimage_metadata",
        )
    }
    expected_runner_hash = str(protocol["implementation"]["runner_sha256"])
    if expected_runner_hash == "TO_BE_FROZEN" or sha256_file(Path(__file__)) != expected_runner_hash:
        raise RuntimeError("ECG exploratory runner hash is not frozen or mismatched")
    return paths


def read_score_fit_rows(
    manifest_path: Path, protocol: Mapping[str, Any]
) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"path", "source", "role", "label", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("fresh-real manifest lacks required columns")
    spec = protocol["parents"]["fresh_real_manifest"]
    selected = [row for row in rows if row["role"] == spec["role"]]
    sources = tuple(map(str, spec["sources"]))
    expected = int(spec["images_per_source"])
    counts = Counter(row["source"] for row in selected)
    if set(counts) != set(sources) or any(counts[source] != expected for source in sources):
        raise RuntimeError(f"unexpected score-fit source counts: {dict(counts)}")
    if len(selected) != int(spec["total_images"]):
        raise RuntimeError("unexpected total score-fit image count")
    if any(row["label"].strip().lower() != "real" for row in selected):
        raise RuntimeError("score-fit role is not real-only")
    if len({row["path"].casefold() for row in selected}) != len(selected):
        raise RuntimeError("duplicate score-fit path")
    if len({row["content_sha256"] for row in selected}) != len(selected):
        raise RuntimeError("duplicate score-fit content")
    return selected


def read_genimage_rows(
    metadata_path: Path, protocol: Mapping[str, Any]
) -> list[dict[str, str]]:
    # usecols is a scientific boundary: historical feature/score columns in
    # this CSV are deliberately never materialized by this runner.
    allowed_columns = ["path", "label", "generator"]
    frame = pd.read_csv(
        metadata_path,
        usecols=allowed_columns,
        dtype={column: "string" for column in allowed_columns},
        keep_default_na=False,
    )
    if list(frame.columns) != allowed_columns:
        raise RuntimeError("GenImage metadata columns differ from frozen boundary")
    rows = frame.astype(str).to_dict(orient="records")
    spec = protocol["parents"]["genimage_metadata"]
    real = [row for row in rows if row["label"].strip().lower() == "real"]
    fake = [row for row in rows if row["label"].strip().lower() == "fake"]
    if len(real) != int(spec["real_images"]):
        raise RuntimeError("unexpected GenImage real count")
    if any(row["generator"] != "real" for row in real):
        raise RuntimeError("GenImage real metadata has a non-real generator")
    expected_per_generator = int(spec["fake_images_per_generator"])
    generators = tuple(map(str, spec["generators"]))
    counts = Counter(row["generator"] for row in fake)
    if set(counts) != set(generators) or any(
        counts[generator] != expected_per_generator for generator in generators
    ):
        raise RuntimeError(f"unexpected GenImage generator counts: {dict(counts)}")
    if len({row["path"].casefold() for row in rows}) != len(rows):
        raise RuntimeError("duplicate GenImage path")
    return rows


def verify_image_paths(
    score_fit_rows: Sequence[Mapping[str, str]],
    genimage_rows: Sequence[Mapping[str, str]],
) -> None:
    fit_paths = {str(row["path"]).casefold() for row in score_fit_rows}
    target_paths = {str(row["path"]).casefold() for row in genimage_rows}
    if fit_paths & target_paths:
        raise RuntimeError("score-fit/GenImage path overlap")
    for row in (*score_fit_rows, *genimage_rows):
        if not Path(str(row["path"])).is_file():
            raise RuntimeError(f"missing registered ECG image: {row['path']}")


def load_frozen_operator(
    checkpoint_path: Path,
    expected_protocol_sha256: str,
    device: torch.device,
) -> tuple[MaskedStudentTCPL, PerLevelRobustStandardizer]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("protocol_sha256") != expected_protocol_sha256:
        raise RuntimeError("ECG checkpoint protocol anchor mismatch")
    model = MaskedStudentTCPL()
    model.load_state_dict(checkpoint["model_f"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(
        checkpoint["standardizer"]
    )
    return model, standardizer


def student_t_coding_gap(z: torch.Tensor, *, df: float = STUDENT_T_DF) -> torch.Tensor:
    """Return NLL minus differential entropy for a location-scale Student-t.

    The location and scale normalizer cancels analytically, leaving only the
    standardized residual.  Its expectation is zero under the fitted law.
    """

    if df <= 0 or not math.isfinite(df):
        raise ValueError("df must be finite and positive")
    nu = torch.as_tensor(df, dtype=z.dtype, device=z.device)
    constant = torch.digamma(0.5 * (nu + 1.0)) - torch.digamma(0.5 * nu)
    return 0.5 * (nu + 1.0) * (torch.log1p(z.square() / nu) - constant)


def image_coding_features(
    path: Path,
    model: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    stride: int,
    device: torch.device,
) -> dict[str, float]:
    level_gaps: list[float] = []
    batch_size = int(n1_protocol["models"]["token_batch_size"])
    with torch.no_grad():
        for level, (range_context, null) in enumerate(
            raw_token_levels(path, dict(n1_protocol), stride=stride)
        ):
            level_index = torch.full((len(null),), level, dtype=torch.long)
            standardized_range, standardized_null = standardizer.transform(
                range_context, null, level_index
            )
            target_sums = np.zeros(3, dtype=np.float64)
            target_counts = np.zeros(3, dtype=np.int64)
            for start in range(0, len(null), batch_size):
                stop = min(start + batch_size, len(null))
                expanded = expand_all_targets(
                    standardized_range[start:stop],
                    standardized_null[start:stop],
                    level_index[start:stop],
                )
                mean, scale = model(
                    expanded.range_context.to(device),
                    expanded.null.to(device),
                    expanded.level_index.to(device),
                    expanded.target_index.to(device),
                    use_range=True,
                )
                target = expanded.target_value.to(device)
                gap = student_t_coding_gap((target - mean) / scale).cpu().numpy()
                target_index = expanded.target_index.numpy()
                for target_id in range(3):
                    mask = target_index == target_id
                    target_sums[target_id] += float(np.sum(gap[mask], dtype=np.float64))
                    target_counts[target_id] += int(np.count_nonzero(mask))
            if np.any(target_counts == 0):
                raise RuntimeError("empty ECG target cell")
            level_gaps.append(float(np.mean(target_sums / target_counts)))
    if len(level_gaps) != 3 or not np.all(np.isfinite(level_gaps)):
        raise FloatingPointError("invalid ECG level gaps")
    d1, d2, d3 = level_gaps
    return {
        "D1": d1,
        "D2": d2,
        "D3": d3,
        "G12": d1 - d2,
        "G1C": d1 - 0.5 * (d2 + d3),
        "G23": d2 - d3,
    }


def extract_rows(
    rows: Sequence[Mapping[str, str]],
    model: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    stride: int,
    device: torch.device,
    phase: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        features = image_coding_features(
            Path(str(row["path"])),
            model,
            standardizer,
            n1_protocol,
            stride=stride,
            device=device,
        )
        output.append({**dict(row), **features})
        if index % 16 == 0 or index == len(rows):
            print(f"ECG {phase} shared forward {index}/{len(rows)}", flush=True)
    return output


def fit_robust_univariate(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("robust univariate fit requires finite 1D data")
    center = float(np.median(values))
    scale = max(
        float(ROBUST_SCALE_FACTOR * np.median(np.abs(values - center))),
        ROBUST_SCALE_FLOOR,
    )
    return {"center": center, "scale": scale}


def robust_abs_z(values: np.ndarray, fitted: Mapping[str, float]) -> np.ndarray:
    return np.abs(
        (np.asarray(values, dtype=np.float64) - float(fitted["center"]))
        / float(fitted["scale"])
    )


def fit_robust_2d(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        raise ValueError("robust 2D fit requires an Nx2 array")
    if not np.all(np.isfinite(values)):
        raise ValueError("robust 2D fit requires finite values")
    center = np.median(values, axis=0)
    scale = ROBUST_SCALE_FACTOR * np.median(np.abs(values - center), axis=0)
    scale = np.maximum(scale, ROBUST_SCALE_FLOOR)
    standardized = (values - center) / scale
    lower, upper = np.quantile(
        standardized, WINSOR_QUANTILES, axis=0, method="linear"
    )
    winsorized = np.clip(standardized, lower, upper)
    estimator = LedoitWolf(assume_centered=True).fit(winsorized)
    precision = np.asarray(estimator.precision_, dtype=np.float64)
    if not np.all(np.isfinite(precision)) or np.any(np.linalg.eigvalsh(precision) <= 0):
        raise FloatingPointError("invalid ECG Ledoit-Wolf precision")
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "winsor_lower": lower.tolist(),
        "winsor_upper": upper.tolist(),
        "covariance": np.asarray(estimator.covariance_).tolist(),
        "precision": precision.tolist(),
        "shrinkage": float(estimator.shrinkage_),
    }


def robust_2d_distance(values: np.ndarray, fitted: Mapping[str, Any]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    center = np.asarray(fitted["center"], dtype=np.float64)
    scale = np.asarray(fitted["scale"], dtype=np.float64)
    precision = np.asarray(fitted["precision"], dtype=np.float64)
    standardized = (values - center) / scale
    squared = np.einsum("ni,ij,nj->n", standardized, precision, standardized)
    return np.sqrt(np.maximum(squared, 0.0))


def fit_score_model(rows: Sequence[Mapping[str, Any]], sources: Sequence[str]) -> dict[str, Any]:
    g12 = np.asarray([float(row["G12"]) for row in rows])
    g1c = np.asarray([float(row["G1C"]) for row in rows])
    d1 = np.asarray([float(row["D1"]) for row in rows])
    geometry = np.asarray(
        [[float(row["G12"]), float(row["G23"])] for row in rows],
        dtype=np.float64,
    )
    per_source: dict[str, Any] = {}
    for source in sources:
        indices = [index for index, row in enumerate(rows) if row["source"] == source]
        if not indices:
            raise RuntimeError(f"no score-fit rows for source {source}")
        per_source[source] = fit_robust_2d(geometry[indices])
    return {
        "ECG12": fit_robust_univariate(g12),
        "ECG1C": fit_robust_univariate(g1c),
        "D1_diagnostic": fit_robust_univariate(d1),
        "ECG2D": fit_robust_2d(geometry),
        "ECG2D_envelope": per_source,
        "fit_images": len(rows),
        "fit_sources": list(sources),
    }


def apply_score_model(
    rows: Sequence[Mapping[str, Any]], fitted: Mapping[str, Any]
) -> list[dict[str, Any]]:
    g12 = np.asarray([float(row["G12"]) for row in rows])
    g1c = np.asarray([float(row["G1C"]) for row in rows])
    d1 = np.asarray([float(row["D1"]) for row in rows])
    geometry = np.asarray(
        [[float(row["G12"]), float(row["G23"])] for row in rows],
        dtype=np.float64,
    )
    scores = {
        "ECG12": robust_abs_z(g12, fitted["ECG12"]),
        "ECG1C": robust_abs_z(g1c, fitted["ECG1C"]),
        "ECG2D": robust_2d_distance(geometry, fitted["ECG2D"]),
        "D1_diagnostic": robust_abs_z(d1, fitted["D1_diagnostic"]),
    }
    envelope_distances = np.column_stack(
        [
            robust_2d_distance(geometry, source_model)
            for source_model in fitted["ECG2D_envelope"].values()
        ]
    )
    scores["ECG2D_envelope"] = np.min(envelope_distances, axis=1)
    output = []
    for index, row in enumerate(rows):
        output.append(
            {
                **dict(row),
                **{name: float(values[index]) for name, values in scores.items()},
            }
        )
    return output


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("AUROC inputs must be matching vectors")
    positive = labels == 1
    negative = labels == 0
    if not np.any(positive) or not np.any(negative) or not np.all(np.isfinite(scores)):
        raise ValueError("AUROC requires finite scores and both classes")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start + 1
        while stop < len(scores) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    n_pos, n_neg = int(np.sum(positive)), int(np.sum(negative))
    return float((np.sum(ranks[positive]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate_scores(
    rows: Sequence[Mapping[str, Any]], score_names: Sequence[str]
) -> dict[str, Any]:
    real = [row for row in rows if str(row["label"]).lower() == "real"]
    fake = [row for row in rows if str(row["label"]).lower() == "fake"]
    generators = sorted({str(row["generator"]) for row in fake})
    output: dict[str, Any] = {}
    for score_name in score_names:
        real_scores = np.asarray([float(row[score_name]) for row in real])
        by_generator: dict[str, float] = {}
        for generator in generators:
            generator_scores = np.asarray(
                [float(row[score_name]) for row in fake if row["generator"] == generator]
            )
            by_generator[generator] = binary_auroc(
                np.r_[np.zeros(len(real_scores)), np.ones(len(generator_scores))],
                np.r_[real_scores, generator_scores],
            )
        fake_scores = np.asarray([float(row[score_name]) for row in fake])
        output[score_name] = {
            "macro_auroc": float(np.mean(list(by_generator.values()))),
            "minimum_generator_auroc": float(min(by_generator.values())),
            "maximum_generator_auroc": float(max(by_generator.values())),
            "pooled_auroc": binary_auroc(
                np.r_[np.zeros(len(real_scores)), np.ones(len(fake_scores))],
                np.r_[real_scores, fake_scores],
            ),
            "by_generator_auroc": by_generator,
        }
    return output


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty ECG CSV")
    columns = list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    paths = verify_frozen_inputs(protocol)
    score_fit_rows = read_score_fit_rows(paths["fresh_real_manifest"], protocol)
    genimage_rows = read_genimage_rows(paths["genimage_metadata"], protocol)
    verify_image_paths(score_fit_rows, genimage_rows)

    protected = tuple(
        args.output / name
        for name in ("metrics.json", "genimage_scores.csv", "access_audit.json")
    )
    if any(path.exists() for path in protected):
        raise RuntimeError("ECG exploratory protected output exists; overwrite forbidden")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".run.lock"
    try:
        lock.write_text("running", encoding="utf-8", errors="strict")
    except FileExistsError as exc:  # pragma: no cover - defensive on old Python.
        raise RuntimeError("ECG exploratory run lock exists") from exc

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(20260731)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20260731)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n1_protocol = json.loads(paths["n1_protocol"].read_text(encoding="utf-8"))
    checkpoint_spec = protocol["parents"]["checkpoint"]
    model, standardizer = load_frozen_operator(
        paths["checkpoint"], str(checkpoint_spec["n1_protocol_sha256"]), device
    )
    stride = int(protocol["feature"]["token_stride"])

    fit_features = extract_rows(
        score_fit_rows,
        model,
        standardizer,
        n1_protocol,
        stride=stride,
        device=device,
        phase="real score-fit",
    )
    sources = tuple(protocol["parents"]["fresh_real_manifest"]["sources"])
    score_model = fit_score_model(fit_features, sources)
    fit_scored = apply_score_model(fit_features, score_model)
    target_features = extract_rows(
        genimage_rows,
        model,
        standardizer,
        n1_protocol,
        stride=stride,
        device=device,
        phase="GenImage exploratory",
    )
    target_scored = apply_score_model(target_features, score_model)
    score_names = (*PRIMARY_SCORES, *DIAGNOSTIC_SCORES)
    results = evaluate_scores(target_scored, score_names)

    write_csv(args.output / "score_fit_features.csv", fit_scored)
    write_csv(args.output / "genimage_scores.csv", target_scored)
    (args.output / "score_model.json").write_text(
        json.dumps(score_model, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics = {
        "status": "EXPLORATORY_NON_UNLOCKING",
        "protocol_sha256": sha256_file(args.protocol),
        "device": str(device),
        "token_stride": stride,
        "primary_scores": list(PRIMARY_SCORES),
        "diagnostic_scores": list(DIAGNOSTIC_SCORES),
        "results": results,
        "selection_forbidden": True,
        "chameleon_accessed": False,
        "dda_coco_accessed": False,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    gen_spec = protocol["parents"]["genimage_metadata"]
    access_audit = {
        "status": "EXPLORATORY_NON_UNLOCKING",
        "score_fit_real_images_decoded": len(score_fit_rows),
        "genimage_real_images_decoded": sum(
            row["label"].lower() == "real" for row in genimage_rows
        ),
        "genimage_fake_images_decoded": sum(
            row["label"].lower() == "fake" for row in genimage_rows
        ),
        "total_unique_images_decoded": len(score_fit_rows) + len(genimage_rows),
        "shared_forward_per_image": True,
        "genimage_metadata_columns_loaded": list(gen_spec["columns_loaded"]),
        "historical_score_columns_loaded": [],
        "score_fit_source_counts": dict(Counter(row["source"] for row in score_fit_rows)),
        "genimage_generator_counts": dict(Counter(row["generator"] for row in genimage_rows)),
        "chameleon_images": 0,
        "dda_coco_images": 0,
        "parent_hashes": {name: sha256_file(path) for name, path in paths.items()},
    }
    (args.output / "access_audit.json").write_text(
        json.dumps(access_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# SRN-CPL ECG exploratory GenImage screen",
        "",
        "Status: **EXPLORATORY / NON-UNLOCKING**.",
        "",
        f"All scores share one frozen F-model forward per image at token stride {stride}.",
        "Score parameters use only 320 fresh real `score_fit` images.",
        "",
        "| score | role | macro AUROC | min generator | pooled AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in score_names:
        values = results[name]
        role = "primary" if name in PRIMARY_SCORES else "diagnostic"
        lines.append(
            f"| {name} | {role} | {values['macro_auroc']:.6f} | "
            f"{values['minimum_generator_auroc']:.6f} | {values['pooled_auroc']:.6f} |"
        )
    lines.extend(["", "## Per-generator AUROC", ""])
    for name in score_names:
        entries = ", ".join(
            f"{generator}={value:.6f}"
            for generator, value in results[name]["by_generator_auroc"].items()
        )
        lines.append(f"- {name}: {entries}")
    lines.extend(
        [
            "",
            "No Chameleon or DDA-COCO item was accessed. These results may rank "
            "exploratory candidates, but cannot serve as confirmatory evidence.",
        ]
    )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock.unlink(missing_ok=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
