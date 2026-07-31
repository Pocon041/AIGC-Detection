from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("outputs/realonly_visual_frequency_union")
OUTPUT = Path("outputs/realonly_vf_conformal_union")
EXPERTS = ("S_frequency_geometry", "S_visual_local")


def upper_p(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    return (1 + np.sum(reference[None, :] >= values[:, None], axis=1)) / (
        len(reference) + 1
    )


def add_scores(frame: pd.DataFrame, calibration: pd.DataFrame) -> None:
    expert_p = []
    for expert in EXPERTS:
        source_p = []
        for _, group in calibration.groupby("source", sort=True):
            source_p.append(
                upper_p(
                    group[expert].to_numpy(dtype=np.float64),
                    frame[expert].to_numpy(dtype=np.float64),
                )
            )
        p_value = np.max(np.stack(source_p, axis=1), axis=1)
        frame[f"p_{expert}"] = p_value
        frame[f"T_{expert}"] = -np.log(p_value)
        expert_p.append(p_value)
    frame["p_vf_union"] = np.minimum(
        1.0, len(EXPERTS) * np.min(np.stack(expert_p, axis=1), axis=1)
    )
    frame["T_vf_union"] = -np.log(frame["p_vf_union"])


def metrics(frame: pd.DataFrame, score: str) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    decision = values > -np.log(0.05)
    real, fake = label == 0, label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        label = pair["label"].astype(str).str.lower().eq("fake").astype(int)
        by_generator[str(generator)] = float(roc_auc_score(label, pair[score]))
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = {
        "calibration": pd.read_csv(ROOT / "real_calibration_scores.csv"),
        "heldout": pd.read_csv(ROOT / "real_heldout_scores.csv"),
        "genimage": pd.read_csv(ROOT / "genimage_scores.csv"),
        "chameleon_a": pd.read_csv(ROOT / "chameleon_a_scores.csv"),
        "chameleon_b": pd.read_csv(ROOT / "chameleon_b_scores.csv"),
    }
    calibration = frames["calibration"]
    for frame in frames.values():
        add_scores(frame, calibration)
    heldout = frames["heldout"]
    heldout_fpr = float(np.mean(heldout["p_vf_union"] < 0.05))
    fpr_by_source = {
        str(source): float(np.mean(group["p_vf_union"] < 0.05))
        for source, group in heldout.groupby("source")
    }
    combined = pd.concat(
        [frames["chameleon_a"], frames["chameleon_b"]], ignore_index=True
    )
    gen = generator_metrics(frames["genimage"], "T_vf_union")
    result = {
        "status": "post-hoc fixed statistical-union diagnostic; not independent confirmation",
        "formula": "max-source empirical p per expert; Bonferroni 2*min-p union",
        "heldout_real_fpr": heldout_fpr,
        "heldout_fpr_by_source": fpr_by_source,
        "genimage": {
            **metrics(frames["genimage"], "T_vf_union"),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": metrics(frames["chameleon_a"], "T_vf_union"),
        "chameleon_b": metrics(frames["chameleon_b"], "T_vf_union"),
        "chameleon_combined": metrics(combined, "T_vf_union"),
    }
    with (OUTPUT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    report = (
        "# Real-only visual-frequency conformal union\n\n"
        f"Heldout real FPR: **{heldout_fpr:.4f}**.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
