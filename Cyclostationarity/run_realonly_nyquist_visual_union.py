from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import run_dmfa0 as dmfa


def robust_scalar(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


def smooth_max(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    maximum = np.maximum(first, second)
    return maximum + np.log(
        0.5 * (np.exp(np.clip(first - maximum, -40, 0)) + np.exp(np.clip(second - maximum, -40, 0)))
    )


def merge_scores(left_path: Path, right_path: Path) -> pd.DataFrame:
    left, right = pd.read_csv(left_path), pd.read_csv(right_path)
    left["_key"] = left["path"].astype(str).str.lower()
    right["_key"] = right["path"].astype(str).str.lower()
    if left["_key"].duplicated().any() or right["_key"].duplicated().any():
        raise RuntimeError("Duplicate expert-score path")
    merged = left.merge(
        right[["_key", "S_nyquist_surrogate"]], on="_key", validate="one_to_one"
    )
    if len(merged) != len(left):
        raise RuntimeError("The real-only expert score paths do not match")
    return merged.drop(columns="_key")


def fit_calibration(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    output = {}
    for name, column in (
        ("nyquist", "S_nyquist_surrogate"),
        ("visual", "visual_local_distance"),
    ):
        center, scale = robust_scalar(frame[column].to_numpy(np.float64))
        output[name] = {"column": column, "center": center, "scale": scale}
    return output


def add_scores(frame: pd.DataFrame, calibration: dict[str, dict[str, float]]) -> None:
    for name in ("nyquist", "visual"):
        config = calibration[name]
        frame[f"S_{name}"] = (
            frame[str(config["column"])].to_numpy(np.float64)
            - float(config["center"])
        ) / float(config["scale"])
    frame["S_nv_union"] = smooth_max(
        frame["S_nyquist"].to_numpy(), frame["S_visual"].to_numpy()
    )


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred parent mismatch: {path}")


def binary_metrics(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, float]:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(np.float64)
    decision = values > threshold
    real, fake = labels == 0, labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    results = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat((real, fake), ignore_index=True)
        labels = pair["label"].astype(str).str.lower().eq("fake").astype(int)
        results[str(generator)] = float(roc_auc_score(labels, pair[score]))
    return {
        "by_generator": results,
        "macro": float(np.mean(list(results.values()))),
        "minimum": float(min(results.values())),
    }


def main() -> None:
    protocol_path = Path("realonly_nyquist_visual_union_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_nyquist_visual_union")
    output.mkdir(parents=True, exist_ok=True)
    real_frames = {
        name: merge_scores(Path(paths["visual"]), Path(paths["nyquist"]))
        for name, paths in protocol["real_scores"].items()
    }
    calibration = fit_calibration(real_frames["branch_fit"])
    for frame in real_frames.values():
        add_scores(frame, calibration)
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], primary, threshold)
    gate = protocol["real_only_gate"]
    passed = bool(
        fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_score_files_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "calibration": calibration,
    }
    (output / "real_only_metrics.json").write_text(
        json.dumps(real_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not passed:
        (output / "report.md").write_text(
            "# Nyquist-visual real-only union\n\nReal gate failed; no fake score file was read.\n",
            encoding="utf-8",
        )
        return
    verify_deferred(protocol)
    test_frames = {
        name: merge_scores(Path(paths["visual"]), Path(paths["nyquist"]))
        for name, paths in protocol["evaluation_scores"].items()
    }
    for name, frame in test_frames.items():
        add_scores(frame, calibration)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
    combined = pd.concat(
        (test_frames["chameleon_a"], test_frames["chameleon_b"]), ignore_index=True
    )
    result: dict[str, object] = {"scores": {}}
    for score in ("S_nv_union", "S_nyquist", "S_visual"):
        score_threshold, _ = dmfa.source_worst_threshold(
            real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        result["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(real_frames["heldout"], score, score_threshold),
            "genimage": {
                **binary_metrics(test_frames["genimage"], score, score_threshold),
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
                "by_generator_auroc": gen["by_generator"],
            },
            "chameleon_a": binary_metrics(test_frames["chameleon_a"], score, score_threshold),
            "chameleon_b": binary_metrics(test_frames["chameleon_b"], score, score_threshold),
            "chameleon_combined": binary_metrics(combined, score, score_threshold),
        }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    chosen = result["scores"][primary]
    report = (
        "# Nyquist-surrogate plus visual-local union\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{chosen['genimage']['macro_auroc']:.4f}**, "
        f"minimum **{chosen['genimage']['minimum_generator_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{chosen['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
