from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import sha256


def main() -> None:
    cise_path = Path(
        "outputs/cise_p1_chameleon_confirmation/scores.csv"
    )
    e0_path = Path("outputs/cise_p1_e0_baseline/zero_shot_scores.csv")
    cise = pd.read_csv(cise_path)[
        ["path", "label", "S_cond", "S_tail", "S_CISE"]
    ]
    e0 = pd.read_csv(e0_path)[["path", "label", "T_CRPT"]]
    merged = cise.merge(
        e0,
        on=["path", "label"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(cise) or len(merged) != len(e0):
        raise RuntimeError("CISE and E0 paired paths differ")
    real = merged[merged["label"] == "real"].reset_index(drop=True)
    fake = merged[merged["label"] == "fake"].reset_index(drop=True)
    score_names = ("S_cond", "S_tail", "S_CISE", "T_CRPT")

    def auc(score: str, real_index=None, fake_index=None) -> float:
        real_values = real[score].to_numpy()
        fake_values = fake[score].to_numpy()
        if real_index is not None:
            real_values = real_values[real_index]
            fake_values = fake_values[fake_index]
        return global_v2.auc(real_values, fake_values)

    point = {score: auc(score) for score in score_names}
    comparisons = {
        "CISE_minus_E0": ("S_CISE", "T_CRPT"),
        "CISE_minus_tail": ("S_CISE", "S_tail"),
        "CISE_minus_conditional": ("S_CISE", "S_cond"),
    }
    replicates = 5000
    rng = np.random.default_rng(20260904 + 12000)
    bootstrap = {
        name: np.empty(replicates, dtype=np.float64)
        for name in comparisons
    }
    for replicate in range(replicates):
        real_index = rng.integers(0, len(real), size=len(real))
        fake_index = rng.integers(0, len(fake), size=len(fake))
        sampled = {
            score: auc(score, real_index, fake_index)
            for score in score_names
        }
        for name, (left, right) in comparisons.items():
            bootstrap[name][replicate] = (
                sampled[left] - sampled[right]
            )
    comparison_metrics = {
        name: {
            "point": point[left] - point[right],
            "ci95": np.quantile(
                bootstrap[name], (0.025, 0.975)
            ).tolist(),
            "exploratory": True,
        }
        for name, (left, right) in comparisons.items()
    }
    output = {
        "role": "paired post-confirmation baseline and branch audit",
        "primary_confirmation_changed": False,
        "path_count_per_label": len(real),
        "auroc": point,
        "paired_bootstrap_replicates": replicates,
        "comparisons": comparison_metrics,
        "interpretation": (
            "CISE-P1 confirmation gates remain the pre-registered primary "
            "analysis. E0 and branch differences were requested after the "
            "CISE result and are exploratory paired effect estimates."
        ),
        "cise_scores_sha256": sha256(cise_path),
        "e0_scores_sha256": sha256(e0_path),
    }
    output_path = Path(
        "outputs/cise_p1_chameleon_confirmation/paired_audit.json"
    )
    output_path.write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
