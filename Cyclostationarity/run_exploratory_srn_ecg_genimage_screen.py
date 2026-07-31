from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy.special import digamma
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    expand_all_targets,
)
from run_realonly_srn_cpl_n1_dev import raw_token_levels, sha256_file


SOURCES = ("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")
GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
DF = 5.0
MAD_TO_SIGMA = 1.482602218505602


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exploratory real-fit SRN entropy-coding-gap GenImage screen."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("srn_ecg_genimage_exploratory_screen_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/exploratory_srn_ecg_genimage_screen"),
    )
    return parser.parse_args()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("ECG screen protocol is not frozen")
    if protocol.get("status") != "exploratory_non_unlocking":
        raise RuntimeError("ECG screen must remain exploratory and non-unlocking")
    return protocol


def verify_parents(protocol: dict[str, Any]) -> None:
    for name, parent in protocol["parents"].items():
        path = Path(parent["path"])
        if not path.is_file() or sha256_file(path) != parent["sha256"]:
            raise RuntimeError(f"ECG screen parent hash mismatch: {name}")
    expected = protocol["implementation"]["runner_sha256"]
    if expected == "TO_BE_FROZEN" or sha256_file(Path(__file__)) != expected:
        raise RuntimeError("ECG screen runner hash mismatch")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_score_fit(protocol: dict[str, Any]) -> list[dict[str, str]]:
    parent = protocol["parents"]["fresh_real_manifest"]
    rows = read_csv(Path(parent["path"]))
    selected = [row for row in rows if row["role"] == "score_fit"]
    counts = Counter(row["source"] for row in selected)
    expected = int(protocol["data"]["score_fit_images_per_source"])
    if counts != Counter({source: expected for source in SOURCES}):
        raise RuntimeError(f"unexpected ECG score-fit counts: {dict(counts)}")
    if any(row["label"].lower() != "real" for row in selected):
        raise RuntimeError("ECG score-fit contains a non-real row")
    if len({row["content_sha256"] for row in selected}) != len(selected):
        raise RuntimeError("duplicate ECG score-fit content")
    return sorted(selected, key=lambda row: (SOURCES.index(row["source"]), row["content_sha256"]))


def read_genimage_metadata(protocol: dict[str, Any]) -> list[dict[str, str]]:
    parent = protocol["parents"]["genimage_metadata"]
    raw = read_csv(Path(parent["path"]))
    # Deliberately copy only identity/label columns. Historical score columns are ignored.
    rows = [
        {"path": row["path"], "label": row["label"].lower(), "generator": row["generator"]}
        for row in raw
    ]
    if len(rows) != int(protocol["data"]["genimage_rows"]):
        raise RuntimeError("unexpected ECG GenImage row count")
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError("duplicate ECG GenImage path")
    counts = Counter((row["label"], row["generator"]) for row in rows)
    expected = {("real", "real"): 128}
    expected.update({("fake", generator): 128 for generator in GENERATORS})
    if counts != Counter(expected):
        raise RuntimeError(f"unexpected ECG GenImage composition: {dict(counts)}")
    if any(not Path(row["path"]).is_file() for row in rows):
        raise RuntimeError("missing ECG GenImage image")
    return rows


def load_frozen_f_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[MaskedStudentTCPL, PerLevelRobustStandardizer, dict[str, Any]]:
    n1_protocol = json.loads(
        Path(protocol["parents"]["n1_protocol"]["path"]).read_text(encoding="utf-8")
    )
    checkpoint = torch.load(
        protocol["parents"]["n1_checkpoint"]["path"],
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("protocol_sha256") != sha256_file(
        Path(protocol["parents"]["n1_protocol"]["path"])
    ):
        raise RuntimeError("ECG checkpoint/protocol anchor mismatch")
    model = MaskedStudentTCPL()
    model.load_state_dict(checkpoint["model_f"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(checkpoint["standardizer"])
    return model, standardizer, n1_protocol


def entropy_centered_student_t(z: torch.Tensor, df: float = DF) -> torch.Tensor:
    """Student-t surprisal minus its own differential entropy."""

    constant = float(digamma((df + 1.0) / 2.0) - digamma(df / 2.0))
    return 0.5 * (df + 1.0) * (torch.log1p(torch.square(z) / df) - constant)


def image_level_gaps(
    path: Path,
    model: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: dict[str, Any],
    *,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    level_values: list[float] = []
    with torch.no_grad():
        for level, (range_context, null) in enumerate(
            raw_token_levels(path, n1_protocol, stride=stride)
        ):
            sums = np.zeros(3, dtype=np.float64)
            counts = np.zeros(3, dtype=np.int64)
            for start in range(0, len(null), batch_size):
                stop = min(start + batch_size, len(null))
                level_index = torch.full((stop - start,), level, dtype=torch.long)
                standardized_range, standardized_null = standardizer.transform(
                    range_context[start:stop], null[start:stop], level_index
                )
                expanded = expand_all_targets(
                    standardized_range, standardized_null, level_index
                )
                target = expanded.target_value.to(device)
                mean, scale = model(
                    expanded.range_context.to(device),
                    expanded.null.to(device),
                    expanded.level_index.to(device),
                    expanded.target_index.to(device),
                    use_range=True,
                )
                values = entropy_centered_student_t((target - mean) / scale)
                targets = expanded.target_index.cpu().numpy()
                values_np = values.cpu().numpy().astype(np.float64)
                for target_index in range(3):
                    mask = targets == target_index
                    sums[target_index] += float(values_np[mask].sum())
                    counts[target_index] += int(np.count_nonzero(mask))
            if np.any(counts == 0):
                raise RuntimeError("empty ECG level/target cell")
            level_values.append(float(np.mean(sums / counts)))
    values = np.asarray(level_values, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise FloatingPointError("non-finite ECG image statistic")
    return {
        "D1": float(values[0]),
        "D2": float(values[1]),
        "D3": float(values[2]),
        "G12": float(values[0] - values[1]),
        "G1C": float(values[0] - 0.5 * (values[1] + values[2])),
        "G23": float(values[1] - values[2]),
    }


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    center = float(np.median(array))
    scale = float(MAD_TO_SIGMA * np.median(np.abs(array - center)))
    return center, max(scale, 1.0e-6)


def fit_robust_2d(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix = np.asarray([[row["G12"], row["G23"]] for row in rows], dtype=np.float64)
    center = np.median(matrix, axis=0)
    scale = MAD_TO_SIGMA * np.median(np.abs(matrix - center), axis=0)
    scale = np.maximum(scale, 1.0e-6)
    standardized = (matrix - center) / scale
    winsorized = np.clip(standardized, -5.0, 5.0)
    estimator = LedoitWolf(assume_centered=True).fit(winsorized)
    return {
        "center": center,
        "scale": scale,
        "precision": np.asarray(estimator.precision_, dtype=np.float64),
    }


def robust_2d_distance(g12: float, g23: float, fit: dict[str, Any]) -> float:
    vector = (np.asarray([g12, g23], dtype=np.float64) - fit["center"]) / fit["scale"]
    squared = float(vector @ fit["precision"] @ vector)
    return math.sqrt(max(squared, 0.0))


def fit_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    g12_center, g12_scale = robust_location_scale(np.asarray([row["G12"] for row in rows]))
    g1c_center, g1c_scale = robust_location_scale(np.asarray([row["G1C"] for row in rows]))
    global_2d = fit_robust_2d(rows)
    source_2d = {
        source: fit_robust_2d([row for row in rows if row["source"] == source])
        for source in SOURCES
    }
    return {
        "g12_center": g12_center,
        "g12_scale": g12_scale,
        "g1c_center": g1c_center,
        "g1c_scale": g1c_scale,
        "global_2d": global_2d,
        "source_2d": source_2d,
    }


def apply_scores(row: dict[str, Any], fit: dict[str, Any]) -> dict[str, float]:
    return {
        "ECG12": abs((row["G12"] - fit["g12_center"]) / fit["g12_scale"]),
        "ECG1C": abs((row["G1C"] - fit["g1c_center"]) / fit["g1c_scale"]),
        "ECG2D": robust_2d_distance(row["G12"], row["G23"], fit["global_2d"]),
        "ECG2D_envelope": min(
            robust_2d_distance(row["G12"], row["G23"], source_fit)
            for source_fit in fit["source_2d"].values()
        ),
    }


def auc_table(rows: list[dict[str, Any]], score_names: Iterable[str]) -> dict[str, Any]:
    real = [row for row in rows if row["label"] == "real"]
    result: dict[str, Any] = {}
    for score_name in score_names:
        per_generator = {}
        for generator in GENERATORS:
            subset = real + [
                row for row in rows if row["label"] == "fake" and row["generator"] == generator
            ]
            labels = np.asarray([row["label"] == "fake" for row in subset], dtype=np.int64)
            scores = np.asarray([row[score_name] for row in subset], dtype=np.float64)
            per_generator[generator] = float(roc_auc_score(labels, scores))
        result[score_name] = {
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
        }
    return result


def serializable_fit(fit: dict[str, Any]) -> dict[str, Any]:
    return {
        "g12_center": fit["g12_center"],
        "g12_scale": fit["g12_scale"],
        "g1c_center": fit["g1c_center"],
        "g1c_scale": fit["g1c_scale"],
        "global_2d": {key: value.tolist() for key, value in fit["global_2d"].items()},
        "source_2d": {
            source: {key: value.tolist() for key, value in values.items()}
            for source, values in fit["source_2d"].items()
        },
    }


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_parents(protocol)
    score_fit_rows = read_score_fit(protocol)

    args.output.mkdir(parents=True, exist_ok=True)
    protected = (args.output / "metrics.json", args.output / "genimage_scores.csv")
    if any(path.exists() for path in protected):
        raise RuntimeError("ECG screen output exists; overwrite is forbidden")
    lock_path = args.output / ".run.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write("locked\n")
    except FileExistsError as error:
        raise RuntimeError("ECG screen lock exists") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, standardizer, n1_protocol = load_frozen_f_model(protocol, device)
    stride = int(protocol["scoring"]["stride"])
    batch_size = int(protocol["scoring"]["batch_size"])

    real_statistics: list[dict[str, Any]] = []
    for index, row in enumerate(score_fit_rows, start=1):
        statistics = image_level_gaps(
            Path(row["path"]), model, standardizer, n1_protocol,
            stride=stride, batch_size=batch_size, device=device,
        )
        real_statistics.append({"path": row["path"], "source": row["source"], **statistics})
        if index % 20 == 0 or index == len(score_fit_rows):
            print(f"ECG real score-fit {index}/{len(score_fit_rows)}", flush=True)
    fit = fit_scores(real_statistics)

    # Target metadata is opened only after every real-only score parameter is fixed.
    target_rows = read_genimage_metadata(protocol)
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(target_rows, start=1):
        statistics = image_level_gaps(
            Path(row["path"]), model, standardizer, n1_protocol,
            stride=stride, batch_size=batch_size, device=device,
        )
        base = {**row, **statistics}
        scored.append({**base, **apply_scores(base, fit)})
        if index % 32 == 0 or index == len(target_rows):
            print(f"ECG GenImage {index}/{len(target_rows)}", flush=True)

    score_names = ("ECG12", "ECG1C", "ECG2D", "ECG2D_envelope")
    results = auc_table(scored, score_names)
    with (args.output / "genimage_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(scored[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored)
    metrics = {
        "status": "exploratory_non_unlocking",
        "reason": "N1b source-calibration gate failed before this user-requested AUROC screen.",
        "protocol": {"path": str(args.protocol), "sha256": sha256_file(args.protocol)},
        "results": results,
        "real_only_fit": serializable_fit(fit),
        "access_audit": {
            "score_fit_real_images": len(score_fit_rows),
            "genimage_real_images": sum(row["label"] == "real" for row in scored),
            "genimage_fake_images": sum(row["label"] == "fake" for row in scored),
            "historical_score_columns_loaded": 0,
            "chameleon_images": 0,
            "dda_coco_images": 0,
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Exploratory SRN entropy-coding-gap GenImage screen",
        "",
        "This is non-unlocking exploratory evidence because frozen N1b failed its worst-source calibration CI.",
        "",
        "| Score | Macro AUROC | Minimum generator AUROC |",
        "|---|---:|---:|",
    ]
    for name in score_names:
        item = results[name]
        lines.append(f"| {name} | {item['macro_auroc']:.6f} | {item['minimum_generator_auroc']:.6f} |")
    lines.extend(["", "Per-generator values are stored in metrics.json."])
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
