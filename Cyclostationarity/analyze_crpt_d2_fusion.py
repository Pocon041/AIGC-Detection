from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import sha256


def empirical_percentile(
    calibration: np.ndarray, values: np.ndarray
) -> np.ndarray:
    reference = np.sort(np.asarray(calibration, dtype=np.float64))
    return np.searchsorted(
        reference,
        np.asarray(values, dtype=np.float64),
        side="right",
    ) / (len(reference) + 1.0)


def per_generator(
    frame: pd.DataFrame, score: str
) -> dict[str, float]:
    real = frame[frame["label"] == "real"][score].to_numpy()
    output: dict[str, float] = {}
    for generator, fake in frame[
        frame["label"] == "fake"
    ].groupby("generator"):
        labels = np.concatenate(
            (
                np.zeros(len(real), dtype=np.int64),
                np.ones(len(fake), dtype=np.int64),
            )
        )
        output[str(generator)] = float(
            roc_auc_score(
                labels,
                np.concatenate((real, fake[score].to_numpy())),
            )
        )
    return output


def fuse(
    detailed_path: Path,
    baseline_path: Path,
    detailed_column: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    detailed = pd.read_csv(detailed_path)
    baseline = pd.read_csv(baseline_path)[["path", "T_GM"]]
    frame = detailed.merge(
        baseline, on="path", how="inner", validate="one_to_one"
    )
    real = frame[frame["label"] == "real"]
    frame["D2_TGM_equal_percentile_fusion"] = (
        empirical_percentile(
            real[detailed_column].to_numpy(),
            frame[detailed_column].to_numpy(),
        )
        + empirical_percentile(
            real["T_GM"].to_numpy(),
            frame["T_GM"].to_numpy(),
        )
    )
    by_generator = per_generator(
        frame, "D2_TGM_equal_percentile_fusion"
    )
    return frame, {
        "by_generator_auroc": by_generator,
        "macro_auroc": float(np.mean(list(by_generator.values()))),
        "minimum_generator_auroc": float(
            np.min(list(by_generator.values()))
        ),
    }


def main() -> None:
    gen_detailed = Path(
        "outputs/crpt_d2_detailed_genimage/scores.csv"
    )
    gen_baseline = Path(
        "outputs/crpt_d1_dda/genimage_scores.csv"
    )
    dda_detailed = Path(
        "outputs/crpt_d2_detailed_dev/development_scores.csv"
    )
    dda_baseline = Path("outputs/crpt_d1_dda/dda_scores.csv")
    gen_frame, gen_metrics = fuse(
        gen_detailed,
        gen_baseline,
        "D2_detailed_logit",
    )
    dda_frame, dda_metrics = fuse(
        dda_detailed,
        dda_baseline,
        "detailed_logistic_oof",
    )
    output = Path("outputs/crpt_d2_fusion_exploratory")
    output.mkdir(parents=True, exist_ok=True)
    gen_path = output / "genimage_scores.csv"
    dda_path = output / "dda_oof_scores.csv"
    gen_frame.to_csv(gen_path, index=False)
    dda_frame.to_csv(dda_path, index=False)
    metrics = {
        "role": "post-hoc exploratory complementarity audit",
        "confirmatory": False,
        "target_real_ecdf_used": True,
        "fixed_threshold_authorized": False,
        "weight_search": False,
        "rule": (
            "equal sum of target-real empirical percentiles for frozen "
            "D2 detailed logit and T_GM"
        ),
        "genimage": gen_metrics,
        "dda_grouped_oof": dda_metrics,
        "inputs": {
            str(path): sha256(path)
            for path in (
                gen_detailed,
                gen_baseline,
                dda_detailed,
                dda_baseline,
            )
        },
        "genimage_scores_sha256": sha256(gen_path),
        "dda_oof_scores_sha256": sha256(dda_path),
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
