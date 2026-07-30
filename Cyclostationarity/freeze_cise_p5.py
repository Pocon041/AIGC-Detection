from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_cise_p3_dev as p3
import run_scpg_v2_genimage as global_v2
from cyclo_pilot.conditional_spectral import (
    conditional_residual_feature_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.pivot import worst_source_quantile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze P5 before selecting new confirmation images."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p5_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p5")
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p4_protocol", "p4_protocol_sha256"),
        ("p4_predictor", "p4_predictor_sha256"),
        ("p4_predictor_gate", "p4_predictor_gate_sha256"),
        ("p4_ablation_metrics", "p4_ablation_metrics_sha256"),
        ("real_features", "real_features_sha256"),
        ("genimage_train_features", "genimage_train_features_sha256"),
        (
            "genimage_development_features",
            "genimage_development_features_sha256",
        ),
        (
            "dda_development_features",
            "dda_development_features_sha256",
        ),
        (
            "chameleon_development_features",
            "chameleon_development_features_sha256",
        ),
        ("conditional_token_code", "conditional_token_code_sha256"),
        ("multiphase_model_code", "multiphase_model_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen P5 parent changed: {path}")


def score(
    frame: pd.DataFrame,
    feature_names: list[str],
    projection: dict[str, object],
) -> pd.DataFrame:
    output = p3.apply_conditional_score(
        frame, feature_names, projection
    )
    return output.rename(columns={"S_condlocal": "S_P5"})


def evaluate_generators(
    frame: pd.DataFrame,
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"]["S_P5"].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake["S_P5"].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    values = list(by_generator.values())
    return by_generator, float(np.mean(values)), float(np.min(values))


def auc(frame: pd.DataFrame) -> float:
    return global_v2.auc(
        frame[frame["label"] == "real"]["S_P5"].to_numpy(),
        frame[frame["label"] == "fake"]["S_P5"].to_numpy(),
    )


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P5 protocol is not locked")
    verify_parents(protocol)
    parent = protocol["parent"]
    frames = {
        "real_only": pd.read_csv(Path(str(parent["real_features"]))),
        "genimage_train": pd.read_csv(
            Path(str(parent["genimage_train_features"]))
        ),
        "genimage_development": pd.read_csv(
            Path(str(parent["genimage_development_features"]))
        ),
        "dda_development": pd.read_csv(
            Path(str(parent["dda_development_features"]))
        ),
        "chameleon_development": pd.read_csv(
            Path(str(parent["chameleon_development_features"]))
        ),
    }
    feature_names = list(conditional_residual_feature_names())
    projection = p3.learn_projection(
        frames["real_only"],
        frames["genimage_train"],
        feature_names,
    )
    scored = {
        name: score(frame, feature_names, projection)
        for name, frame in frames.items()
        if name != "genimage_train"
    }

    calibration = scored["real_only"][
        scored["real_only"]["role"] == "threshold_calibration"
    ]
    threshold, source_thresholds = worst_source_quantile(
        {
            str(source): group["S_P5"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(
            np.mean(group["S_P5"].to_numpy() > threshold)
        )
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(
        np.mean(heldout["S_P5"].to_numpy() > threshold)
    )
    real_config = protocol["real_only_gate"]
    real_passed = (
        overall_fpr
        <= float(real_config["heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(real_config["heldout_each_source_fpr_at_most"])
    )
    gen_by, gen_macro, gen_minimum = evaluate_generators(
        scored["genimage_development"]
    )
    dda_by, dda_macro, dda_minimum = evaluate_generators(
        scored["dda_development"]
    )
    cham_auc = auc(scored["chameleon_development"])
    requirements = protocol["development_requirements"]
    development_gates = {
        "genimage_macro": gen_macro
        >= float(requirements["genimage_macro_auroc_at_least"]),
        "genimage_minimum": gen_minimum
        >= float(
            requirements[
                "genimage_minimum_generator_auroc_at_least"
            ]
        ),
        "chameleon_development": cham_auc
        >= float(
            requirements[
                "chameleon_development_auroc_at_least"
            ]
        ),
    }
    frozen_before_confirmation = (
        real_passed and all(development_gates.values())
    )
    if not frozen_before_confirmation:
        raise RuntimeError(
            "CISE-P5 development gate failed; confirmation is forbidden"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    projection_path = args.output / "projection.npz"
    np.savez_compressed(
        projection_path,
        feature_names=np.asarray(feature_names),
        center=projection["center"],
        scale=projection["scale"],
        weight=projection["weight"],
        score_center=np.asarray(projection["score_center"]),
        score_scale=np.asarray(projection["score_scale"]),
        source_shift=projection["source_shift"],
        consistency=projection["consistency"],
        minimum_effect=projection["minimum_effect"],
        fixed_threshold=np.asarray(threshold),
    )
    for name, frame in scored.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
    metrics = {
        "protocol_sha256": sha256(args.protocol),
        "projection_sha256": sha256(projection_path),
        "predictor_sha256": sha256(Path(str(parent["p4_predictor"]))),
        "frozen_before_confirmation": frozen_before_confirmation,
        "new_chameleon_images_read": 0,
        "selected_feature_count": len(projection["selected"]),
        "selected_features": projection["selected"],
        "real_gate": {
            "passed": real_passed,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "overall_fpr": overall_fpr,
            "fpr_by_source": fpr_by_source,
        },
        "development": {
            "genimage": {
                "by_generator_auroc": gen_by,
                "macro_auroc": gen_macro,
                "minimum_generator_auroc": gen_minimum,
            },
            "dda": {
                "by_generator_auroc": dda_by,
                "macro_auroc": dda_macro,
                "minimum_generator_auroc": dda_minimum,
            },
            "chameleon_auroc": cham_auc,
            "gates": development_gates,
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (args.output / "report.md").write_text(
        "\n".join(
            [
                "# Frozen CISE-P5",
                "",
                f"- Frozen before confirmation: "
                f"**{frozen_before_confirmation}**",
                f"- Selected features: {len(projection['selected'])}",
                f"- Real heldout FPR: {overall_fpr:.4f}",
                f"- GenImage Macro-AUROC: **{gen_macro:.4f}**",
                f"- GenImage minimum: **{gen_minimum:.4f}**",
                f"- DDA Macro-AUROC: **{dda_macro:.4f}**",
                f"- Old Chameleon AUROC: **{cham_auc:.4f}**",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"CISE-P5 frozen: GenImage={gen_macro:.4f}; "
        f"DDA={dda_macro:.4f}; Chameleon={cham_auc:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
