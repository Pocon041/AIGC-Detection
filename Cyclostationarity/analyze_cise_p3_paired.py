from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired post-confirmation audit of frozen P3 branches."
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("outputs/cise_p3_confirmation/scores.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/cise_p3_confirmation/paired_audit.json"
        ),
    )
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20270104)
    return parser.parse_args()


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    return global_v2.auc(real, fake)


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(
        args.scores,
        usecols=["label", "S_condlocal", "S_tail", "S_P3"],
    )
    columns = ("S_condlocal", "S_tail", "S_P3")
    real = {
        column: frame[frame["label"] == "real"][column].to_numpy()
        for column in columns
    }
    fake = {
        column: frame[frame["label"] == "fake"][column].to_numpy()
        for column in columns
    }
    point = {column: auc(real[column], fake[column]) for column in columns}
    comparisons = (
        ("S_P3_minus_S_tail", "S_P3", "S_tail"),
        ("S_P3_minus_S_condlocal", "S_P3", "S_condlocal"),
        (
            "S_condlocal_minus_S_tail",
            "S_condlocal",
            "S_tail",
        ),
    )
    rng = np.random.default_rng(args.seed)
    samples = {
        name: np.empty(args.replicates, dtype=np.float64)
        for name, _, _ in comparisons
    }
    for index in range(args.replicates):
        real_index = rng.integers(
            0, len(next(iter(real.values()))), len(next(iter(real.values())))
        )
        fake_index = rng.integers(
            0, len(next(iter(fake.values()))), len(next(iter(fake.values())))
        )
        bootstrap_auc = {
            column: auc(
                real[column][real_index], fake[column][fake_index]
            )
            for column in columns
        }
        for name, first, second in comparisons:
            samples[name][index] = (
                bootstrap_auc[first] - bootstrap_auc[second]
            )
    differences = {
        name: {
            "point": point[first] - point[second],
            "ci95": np.quantile(values, (0.025, 0.975)).tolist(),
        }
        for (name, first, second), values in zip(
            comparisons, samples.values(), strict=True
        )
    }
    result = {
        "role": "post-confirmation paired audit; no method selection",
        "replicates": args.replicates,
        "score_auroc": point,
        "paired_differences": differences,
        "scores_sha256": sha256(args.scores),
    }
    args.output.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
