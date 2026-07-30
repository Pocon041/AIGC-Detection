from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256


PROTOCOL = Path("scpg_v4_1k_genimage_protocol.json")
NEW_SCORES = Path("outputs/scpg_v4_1k_genimage/validation_scores.csv")
OUTPUT = Path("outputs/scpg_v4_1k_genimage/paired_comparisons.json")


def paired_comparison(
    paired: pd.DataFrame,
    generators: list[str],
    new_column: str,
    old_column: str,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    real = paired[paired["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: paired[
            (paired["label"] == "fake")
            & (paired["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    per_generator = {}
    for generator, frame in fake.items():
        new_auc = global_v2.auc(
            real[new_column].to_numpy(),
            frame[new_column].to_numpy(),
        )
        old_auc = global_v2.auc(
            real[old_column].to_numpy(),
            frame[old_column].to_numpy(),
        )
        per_generator[generator] = {
            "new_auc": new_auc,
            "old_auc": old_auc,
            "delta": new_auc - old_auc,
        }
    point_new = float(
        np.mean([row["new_auc"] for row in per_generator.values()])
    )
    point_old = float(
        np.mean([row["old_auc"] for row in per_generator.values()])
    )
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_index = rng.integers(0, len(real), size=len(real))
        generator_deltas = []
        for frame in fake.values():
            fake_index = rng.integers(0, len(frame), size=len(frame))
            generator_deltas.append(
                global_v2.auc(
                    real[new_column].to_numpy()[real_index],
                    frame[new_column].to_numpy()[fake_index],
                )
                - global_v2.auc(
                    real[old_column].to_numpy()[real_index],
                    frame[old_column].to_numpy()[fake_index],
                )
            )
        deltas[replicate] = float(np.mean(generator_deltas))
    ci = np.quantile(deltas, (0.025, 0.975)).tolist()
    delta = point_new - point_old
    return {
        "new_column": new_column,
        "old_column": old_column,
        "new_macro_auc": point_new,
        "old_macro_auc": point_old,
        "delta": delta,
        "delta_ci95": ci,
        "lower_ci_above_zero": ci[0] > 0.0,
        "per_generator": per_generator,
    }


def main() -> None:
    protocol = protocol_from_json(PROTOCOL)
    old_path = Path(str(protocol["parent"]["old_expert_scores"]))
    if sha256(old_path).lower() != str(
        protocol["parent"]["old_expert_scores_sha256"]
    ).lower():
        raise RuntimeError("Old validation-score hash mismatch")
    metrics = json.loads(
        Path("outputs/scpg_v4_1k_genimage/metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if sha256(NEW_SCORES) != metrics["validation_scores_sha256"]:
        raise RuntimeError("New validation-score hash mismatch")
    keys = ["path", "label", "generator"]
    new = pd.read_csv(NEW_SCORES)
    old = pd.read_csv(old_path)
    paired = new.merge(
        old[
            keys
            + [
                "SCPG_v2",
                "SCPG_experts",
                "T_GM",
                "T_GMN",
            ]
        ].rename(
            columns={
                "SCPG_v2": "old_SCPG_global",
                "SCPG_experts": "old_SCPG_experts",
                "T_GM": "old_T_GM",
                "T_GMN": "old_T_GMN",
            }
        ),
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != len(new):
        raise RuntimeError("Old/new validation rows do not pair exactly")
    generators = list(protocol["data"]["generators"])
    replicates = int(
        protocol["primary_endpoint"]["paired_bootstrap_replicates"]
    )
    comparisons = {
        "global_new_vs_global_old": paired_comparison(
            paired,
            generators,
            "SCPG_global",
            "old_SCPG_global",
            replicates,
            int(protocol["seed"]) + 92000,
        ),
        "global_new_vs_best_old_experts": paired_comparison(
            paired,
            generators,
            "SCPG_global",
            "old_SCPG_experts",
            replicates,
            int(protocol["seed"]) + 93000,
        ),
        "experts_new_vs_experts_old": paired_comparison(
            paired,
            generators,
            "SCPG_experts",
            "old_SCPG_experts",
            replicates,
            int(protocol["seed"]) + 94000,
        ),
        "radial_gm_new_vs_old": paired_comparison(
            paired,
            generators,
            "T_GM",
            "old_T_GM",
            replicates,
            int(protocol["seed"]) + 95000,
        ),
        "radial_gmn_new_vs_old": paired_comparison(
            paired,
            generators,
            "T_GMN",
            "old_T_GMN",
            replicates,
            int(protocol["seed"]) + 96000,
        ),
    }
    output = {
        "paired_rows": len(paired),
        "bootstrap_replicates": replicates,
        "comparisons": comparisons,
        "protocol_sha256": sha256(PROTOCOL),
        "new_scores_sha256": sha256(NEW_SCORES),
        "old_scores_sha256": sha256(old_path),
    }
    OUTPUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        name: {
            "new": row["new_macro_auc"],
            "old": row["old_macro_auc"],
            "delta": row["delta"],
            "ci95": row["delta_ci95"],
        }
        for name, row in comparisons.items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
