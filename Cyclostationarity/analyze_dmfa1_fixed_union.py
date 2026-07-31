from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_dmfa0 as dmfa


ROOT = Path("outputs/dmfa1_conditional_gain")
OUTPUT = Path("outputs/dmfa1_fixed_union")


def robust_scalar(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


def smooth_max(values: list[np.ndarray]) -> np.ndarray:
    matrix = np.stack(values, axis=1)
    maximum = np.max(matrix, axis=1, keepdims=True)
    return (
        np.log(np.mean(np.exp(np.clip(matrix - maximum, -40, 0)), axis=1))
        + maximum[:, 0]
    )


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = {
        "fit": pd.read_csv(ROOT / "real_image_fit_scores.csv"),
        "calibration": pd.read_csv(ROOT / "real_calibration_scores.csv"),
        "heldout": pd.read_csv(ROOT / "real_heldout_scores.csv"),
        "genimage": pd.read_csv(ROOT / "genimage_scores.csv"),
        "chameleon_a": pd.read_csv(ROOT / "chameleon_a_scores.csv"),
        "chameleon_b": pd.read_csv(ROOT / "chameleon_b_scores.csv"),
    }
    bases = {
        "gain_low": ("conditional_gain_mean", -1.0),
        "parallel_high": ("parallel_energy_mean", 1.0),
        "perp_high": ("perp_energy_mean", 1.0),
        "nll_high": ("conditional_nll_mean", 1.0),
    }
    calibration = {}
    for name, (column, direction) in bases.items():
        center, scale = robust_scalar(frames["fit"][column].to_numpy(dtype=np.float64))
        calibration[name] = {"center": center, "scale": scale, "direction": direction}
        for frame in frames.values():
            frame[f"Z_{name}"] = direction * (
                frame[column].to_numpy(dtype=np.float64) - center
            ) / scale
    unions = {
        "S_geometry_union": ["parallel_high", "perp_high"],
        "S_tube_union": ["gain_low", "parallel_high", "perp_high"],
        "S_density_tube_union": ["gain_low", "parallel_high", "perp_high", "nll_high"],
    }
    results = {
        "status": "post-hoc fixed-form diagnostic; no weight, sign, or temperature search",
        "calibration": calibration,
        "scores": {},
    }
    combined = pd.concat(
        [frames["chameleon_a"], frames["chameleon_b"]], ignore_index=True
    )
    for score, branches in unions.items():
        for frame in list(frames.values()) + [combined]:
            frame[score] = smooth_max([frame[f"Z_{branch}"].to_numpy() for branch in branches])
        threshold, _ = dmfa.source_worst_threshold(frames["calibration"], score, 0.95)
        gen = generator_metrics(frames["genimage"], score)
        results["scores"][score] = {
            "branches": branches,
            "threshold": threshold,
            "heldout_fpr": dmfa.real_fpr(frames["heldout"], score, threshold),
            "genimage_macro": gen["macro"],
            "genimage_minimum": gen["minimum"],
            "genimage_by_generator": gen["by_generator"],
            "chameleon_a": auc(frames["chameleon_a"], score),
            "chameleon_b": auc(frames["chameleon_b"], score),
            "chameleon_combined": auc(combined, score),
        }
    with (OUTPUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    lines = ["# DMFA1 fixed union diagnostic", ""]
    for score, values in results["scores"].items():
        lines.append(
            f"- {score}: GenImage {values['genimage_macro']:.4f}, "
            f"minimum {values['genimage_minimum']:.4f}, "
            f"Chameleon {values['chameleon_combined']:.4f}, "
            f"heldout FPR {values['heldout_fpr']['overall']:.4f}"
        )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
