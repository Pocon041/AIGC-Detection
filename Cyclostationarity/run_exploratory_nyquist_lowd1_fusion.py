from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import run_cise_p3_dev as p3
import run_realonly_nyquist_surrogate as nyquist
from run_exploratory_srn_ecg_genimage_screen import image_level_gaps, load_frozen_f_model
from run_realonly_srn_cpl_n1_dev import sha256_file


GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
SOURCES = ("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")
MAD_TO_SIGMA = 1.482602218505602


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("Nyquist-lowD1 fusion protocol is not frozen")
    if protocol.get("status") != "exploratory_real_only_fixed_fusion":
        raise RuntimeError("unexpected fusion status")
    for name, parent in protocol["parents"].items():
        candidate = Path(parent["path"])
        if not candidate.is_file() or sha256_file(candidate) != parent["sha256"]:
            raise RuntimeError(f"fusion parent hash mismatch: {name}")
    expected = protocol["implementation"]["runner_sha256"]
    if expected == "TO_BE_FROZEN" or sha256_file(Path(__file__)) != expected:
        raise RuntimeError("fusion runner hash mismatch")
    return protocol


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def robust_fit(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    center = float(np.median(values))
    scale = float(MAD_TO_SIGMA * np.median(np.abs(values - center)))
    return center, max(scale, 1.0e-6)


def load_nyquist_operator(
    protocol: dict[str, Any], device: torch.device
) -> tuple[Any, dict[str, np.ndarray], dict[str, np.ndarray]]:
    model, transforms = nyquist.load_predictor(
        Path(protocol["parents"]["nyquist_predictor"]["path"]), device
    )
    archive = np.load(protocol["parents"]["nyquist_projection"]["path"])
    projection = {name: np.asarray(archive[name]) for name in ("center", "scale", "weight")}
    return model, transforms, projection


def nyquist_scores(
    rows: list[dict[str, Any]],
    model: Any,
    transforms: dict[str, np.ndarray],
    projection: dict[str, np.ndarray],
    device: torch.device,
    *,
    workers: int,
) -> np.ndarray:
    metadata = pd.DataFrame({"path": [row["path"] for row in rows]})
    tokens = p3.extract_tokens(
        metadata["path"].astype(str).tolist(), 256, workers, "fusion native Q75"
    )
    features = p3.tokens_to_image_features(tokens, model, transforms, device)
    frame = pd.DataFrame(features, columns=nyquist.FEATURES)
    return nyquist.raw_score(frame, projection)


def low_d1_scores(
    rows: list[dict[str, Any]],
    model: Any,
    standardizer: Any,
    n1_protocol: dict[str, Any],
    device: torch.device,
    *,
    stride: int,
    batch_size: int,
) -> np.ndarray:
    values = []
    for index, row in enumerate(rows, start=1):
        gaps = image_level_gaps(
            Path(row["path"]), model, standardizer, n1_protocol,
            stride=stride, batch_size=batch_size, device=device,
        )
        values.append(-gaps["D1"])
        if index % 32 == 0 or index == len(rows):
            print(f"fusion fresh-real low-D1 {index}/{len(rows)}", flush=True)
    return np.asarray(values, dtype=np.float64)


def generator_metrics(frame: pd.DataFrame, scores: tuple[str, ...]) -> dict[str, Any]:
    real = frame.loc[frame["label"].eq("real")]
    result = {}
    for score in scores:
        per_generator = {}
        for generator in GENERATORS:
            subset = pd.concat(
                (real, frame.loc[frame["generator"].eq(generator)]), ignore_index=True
            )
            labels = subset["label"].eq("fake").astype(int)
            per_generator[generator] = float(roc_auc_score(labels, subset[score]))
        result[score] = {
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
        }
    return result


def main() -> None:
    protocol_path = Path("nyquist_lowd1_fusion_exploratory_protocol_v1.json")
    output = Path("outputs/exploratory_nyquist_lowd1_fusion")
    protocol = read_protocol(protocol_path)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("metrics.json", "scores.csv")):
        raise RuntimeError("fusion output exists; overwrite forbidden")
    lock = output / ".run.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(sha256_file(protocol_path))

    manifest = read_rows(Path(protocol["parents"]["fresh_real_manifest"]["path"]))
    real_rows = [row for row in manifest if row["role"] == "score_fit"]
    counts = {source: sum(row["source"] == source for row in real_rows) for source in SOURCES}
    if counts != {source: 64 for source in SOURCES}:
        raise RuntimeError(f"fusion fresh-real count mismatch: {counts}")
    target_rows = read_rows(Path(protocol["parents"]["independent_ecg_scores"]["path"]))
    if len(target_rows) != 896:
        raise RuntimeError("fusion target row count mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_screen = json.loads(
        Path("srn_ecg_genimage_exploratory_screen_v1.json").read_text(encoding="utf-8")
    )
    srn_model, standardizer, n1_protocol = load_frozen_f_model(parent_screen, device)
    nyq_model, transforms, projection = load_nyquist_operator(protocol, device)

    real_low = low_d1_scores(
        real_rows, srn_model, standardizer, n1_protocol, device,
        stride=2, batch_size=4096,
    )
    real_nyq = nyquist_scores(
        real_rows, nyq_model, transforms, projection, device,
        workers=int(protocol["runtime"]["workers"]),
    )
    low_center, low_scale = robust_fit(real_low)
    nyq_center, nyq_scale = robust_fit(real_nyq)

    target_nyq = nyquist_scores(
        target_rows, nyq_model, transforms, projection, device,
        workers=int(protocol["runtime"]["workers"]),
    )
    # low_D1 is loaded from the independently generated parent score file; no repeated SRN pass.
    target_low = np.asarray([float(row["low_D1"]) for row in target_rows], dtype=np.float64)
    z_low = np.clip((target_low - low_center) / low_scale, -8.0, 8.0)
    z_nyq = np.clip((target_nyq - nyq_center) / nyq_scale, -8.0, 8.0)
    frame = pd.DataFrame(
        {
            "path": [row["path"] for row in target_rows],
            "label": [row["label"] for row in target_rows],
            "generator": [row["generator"] for row in target_rows],
            "low_D1_z": z_low,
            "nyquist_z": z_nyq,
            "fusion_mean": 0.5 * (z_low + z_nyq),
            "fusion_max": np.maximum(z_low, z_nyq),
        }
    )
    score_names = ("low_D1_z", "nyquist_z", "fusion_mean", "fusion_max")
    results = generator_metrics(frame, score_names)
    frame.to_csv(output / "scores.csv", index=False)
    metrics = {
        "status": protocol["status"],
        "results": results,
        "real_only_fit": {
            "low_D1_center": low_center,
            "low_D1_scale": low_scale,
            "nyquist_center": nyq_center,
            "nyquist_scale": nyq_scale,
            "images": len(real_rows),
        },
        "access_audit": {
            "fresh_real_fit_images": len(real_rows),
            "independent_target_images": len(target_rows),
            "fake_labels_used_for_weights": 0,
            "chameleon_images": 0,
            "dda_coco_images": 0,
        },
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Exploratory fixed Nyquist / low-D1 fusion",
        "",
        "Both branches were independently real-only standardized; fusion weights were fixed before target scoring.",
        "",
        "| Score | Macro AUROC | Minimum generator AUROC |",
        "|---|---:|---:|",
    ]
    for name, item in results.items():
        lines.append(f"| {name} | {item['macro_auroc']:.6f} | {item['minimum_generator_auroc']:.6f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock.unlink()
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
