from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import sha256


P3_FIRST = Path("outputs/cise_p3_confirmation/scores.csv")
P3_SECOND = Path("outputs/cise_p3_on_p5_holdout/scores.csv")
P5_SECOND = Path("outputs/cise_p5_confirmation/scores.csv")
OUTPUT = Path("outputs/cise_p5_confirmation/paired_p3_audit.json")


def auc(frame: pd.DataFrame, column: str) -> float:
    return global_v2.auc(
        frame[frame["label"] == "real"][column].to_numpy(),
        frame[frame["label"] == "fake"][column].to_numpy(),
    )


def main() -> None:
    p3_first = pd.read_csv(P3_FIRST, usecols=["path", "label", "S_P3"])
    p3_second = pd.read_csv(
        P3_SECOND, usecols=["path", "label", "S_P3"]
    )
    p5_second = pd.read_csv(
        P5_SECOND, usecols=["path", "label", "S_P5"]
    )
    merged = p3_second.merge(
        p5_second,
        on=["path", "label"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(p3_second):
        raise RuntimeError("P3 and P5 fifth-holdout paths differ")
    p3_point = auc(merged, "S_P3")
    p5_point = auc(merged, "S_P5")
    real = merged[merged["label"] == "real"].reset_index(drop=True)
    fake = merged[merged["label"] == "fake"].reset_index(drop=True)
    rng = np.random.default_rng(20261215)
    differences = np.empty(5000, dtype=np.float64)
    for index in range(len(differences)):
        real_index = rng.integers(0, len(real), len(real))
        fake_index = rng.integers(0, len(fake), len(fake))
        p3_boot = global_v2.auc(
            real["S_P3"].to_numpy()[real_index],
            fake["S_P3"].to_numpy()[fake_index],
        )
        p5_boot = global_v2.auc(
            real["S_P5"].to_numpy()[real_index],
            fake["S_P5"].to_numpy()[fake_index],
        )
        differences[index] = p5_boot - p3_boot
    combined_p3 = pd.concat(
        [p3_first, p3_second], ignore_index=True
    )
    result = {
        "role": "post-P5-failure evidence calibration",
        "fifth_holdout": {
            "p3_auroc": p3_point,
            "p5_auroc": p5_point,
            "p5_minus_p3": {
                "point": p5_point - p3_point,
                "paired_ci95": np.quantile(
                    differences, (0.025, 0.975)
                ).tolist(),
            },
        },
        "p3_across_two_disjoint_holdouts": {
            "first_auroc": auc(p3_first, "S_P3"),
            "second_auroc": auc(p3_second, "S_P3"),
            "pooled_auroc": auc(combined_p3, "S_P3"),
            "real_count": int(
                np.sum(combined_p3["label"] == "real")
            ),
            "fake_count": int(
                np.sum(combined_p3["label"] == "fake")
            ),
        },
        "hashes": {
            "p3_first": sha256(P3_FIRST),
            "p3_second": sha256(P3_SECOND),
            "p5_second": sha256(P5_SECOND),
        },
    }
    OUTPUT.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
