from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import sha256
from cyclo_pilot.pivot import PIVOT_FEATURE_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run score-preserving post-hoc diagnostics for CRPT E0. "
            "This script does not refit or select a detector."
        )
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path(
            "outputs/crpt_e0_chameleon/zero_shot_scores.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/crpt_e0_chameleon/posthoc_diagnostics.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.scores)
    labels = (frame["label"] == "fake").to_numpy(dtype=np.int64)
    components = np.column_stack(
        [
            frame[f"component_{name}"].to_numpy(dtype=np.float64)
            for name in PIVOT_FEATURE_NAMES
        ]
    )
    component_auc: dict[str, float] = {}
    leave_one_out_auc: dict[str, float] = {}
    cap_rate: dict[str, dict[str, float]] = {}
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        component_auc[name] = float(
            roc_auc_score(labels, components[:, index])
        )
        leave_one_out_auc[name] = float(
            roc_auc_score(
                labels,
                np.mean(
                    np.delete(components, index, axis=1), axis=1
                ),
            )
        )
        cap_rate[name] = {
            "real": float(
                np.mean(components[labels == 0, index] >= 25.0)
            ),
            "fake": float(
                np.mean(components[labels == 1, index] >= 25.0)
            ),
        }
    diagnostics = {
        "posthoc_only": True,
        "detector_refit": False,
        "score_changed": False,
        "scores_sha256": sha256(args.scores),
        "component_auroc": component_auc,
        "leave_one_component_out_auroc": leave_one_out_auc,
        "winsorization_cap_rate": cap_rate,
        "score_correlations": {
            "T_CRPT_with_T_GM": float(
                np.corrcoef(frame["T_CRPT"], frame["T_GM"])[0, 1]
            ),
            "T_CRPT_with_T_GMN": float(
                np.corrcoef(frame["T_CRPT"], frame["T_GMN"])[0, 1]
            ),
        },
        "T_CRPT_distribution": {
            label: {
                "mean": float(
                    frame.loc[
                        frame["label"] == label, "T_CRPT"
                    ].mean()
                ),
                "median": float(
                    frame.loc[
                        frame["label"] == label, "T_CRPT"
                    ].median()
                ),
            }
            for label in ("real", "fake")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
