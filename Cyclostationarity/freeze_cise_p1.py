from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.pivot import worst_source_quantile


META_COLUMNS = {
    "path",
    "source",
    "role",
    "label",
    "generator",
    "content_id",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze CISE-P1 before selecting new Chameleon images."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p1_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p1")
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p0_protocol", "p0_protocol_sha256"),
        ("p0_metrics", "p0_metrics_sha256"),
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
        ("operator_code", "operator_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def robust_fit(
    values: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, floor)


def score(
    frame: pd.DataFrame,
    feature_names: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    weight: np.ndarray,
    cond_center: float,
    cond_scale: float,
    tail_center: float,
    tail_scale: float,
) -> pd.DataFrame:
    output = frame.copy()
    z = np.clip(
        (
            output[feature_names].to_numpy(np.float64)
            - center[None, :]
        )
        / scale[None, :],
        -8,
        8,
    )
    cond_raw = z @ weight
    tail_raw = -output[
        "spectrum_tail_minus_mid"
    ].to_numpy(np.float64)
    output["S_cond"] = (cond_raw - cond_center) / cond_scale
    output["S_tail"] = (tail_raw - tail_center) / tail_scale
    output["S_CISE"] = 0.5 * output["S_cond"] + 0.5 * output["S_tail"]
    return output


def evaluate_generator_macro(
    frame: pd.DataFrame,
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"]["S_CISE"].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake["S_CISE"].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    values = list(by_generator.values())
    return by_generator, float(np.mean(values)), float(np.min(values))


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P1 protocol is not locked")
    verify_parents(protocol)
    parent = protocol["parent"]
    real = pd.read_csv(Path(str(parent["real_features"])))
    gen_train = pd.read_csv(
        Path(str(parent["genimage_train_features"]))
    )
    gen_dev = pd.read_csv(
        Path(str(parent["genimage_development_features"]))
    )
    dda_dev = pd.read_csv(
        Path(str(parent["dda_development_features"]))
    )
    cham_dev = pd.read_csv(
        Path(str(parent["chameleon_development_features"]))
    )
    feature_names = [
        name for name in real.columns if name not in META_COLUMNS
    ]
    if len(feature_names) != 247:
        raise RuntimeError("P0 feature count changed")

    reference = real[real["role"] == "reference_fit"]
    center, scale = robust_fit(
        reference[feature_names].to_numpy(np.float64)
    )
    source_medians = np.stack(
        [
            np.median(group[feature_names].to_numpy(np.float64), axis=0)
            for _, group in reference.groupby("source")
        ]
    )
    source_shift = np.max(
        np.abs((source_medians - center[None, :]) / scale[None, :]),
        axis=0,
    )

    train_real = gen_train[gen_train["label"] == "real"]
    real_median = np.median(
        train_real[feature_names].to_numpy(np.float64), axis=0
    )
    effects = np.stack(
        [
            (
                np.median(
                    fake[feature_names].to_numpy(np.float64), axis=0
                )
                - real_median
            )
            / scale
            for _, fake in gen_train[
                gen_train["label"] == "fake"
            ].groupby("generator")
        ]
    )
    median_sign = np.sign(np.median(effects, axis=0))
    consistency = np.mean(
        np.sign(effects) == median_sign[None, :], axis=0
    )
    minimum_effect = np.min(np.abs(effects), axis=0)
    config = protocol["feature_projection"]
    conditional = np.asarray(
        [not name.startswith("spectrum_") for name in feature_names]
    )
    keep = (
        conditional
        & (source_shift <= 1.0)
        & (consistency == 1.0)
        & (minimum_effect >= 0.1)
        & (median_sign != 0)
    )
    weight = np.where(
        keep,
        median_sign * np.minimum(minimum_effect, 1.0),
        0.0,
    )
    weight /= np.sum(np.abs(weight))
    selected_names = [
        name
        for name, selected in zip(feature_names, keep, strict=True)
        if selected
    ]

    reference_z = np.clip(
        (
            reference[feature_names].to_numpy(np.float64)
            - center[None, :]
        )
        / scale[None, :],
        -8,
        8,
    )
    cond_raw = reference_z @ weight
    cond_center_array, cond_scale_array = robust_fit(cond_raw[:, None])
    cond_center = float(cond_center_array[0])
    cond_scale = float(cond_scale_array[0])
    tail_raw = -reference[
        "spectrum_tail_minus_mid"
    ].to_numpy(np.float64)
    tail_center_array, tail_scale_array = robust_fit(tail_raw[:, None])
    tail_center = float(tail_center_array[0])
    tail_scale = float(tail_scale_array[0])

    scored = {
        "real": score(
            real,
            feature_names,
            center,
            scale,
            weight,
            cond_center,
            cond_scale,
            tail_center,
            tail_scale,
        ),
        "genimage": score(
            gen_dev,
            feature_names,
            center,
            scale,
            weight,
            cond_center,
            cond_scale,
            tail_center,
            tail_scale,
        ),
        "dda": score(
            dda_dev,
            feature_names,
            center,
            scale,
            weight,
            cond_center,
            cond_scale,
            tail_center,
            tail_scale,
        ),
        "chameleon_development": score(
            cham_dev,
            feature_names,
            center,
            scale,
            weight,
            cond_center,
            cond_scale,
            tail_center,
            tail_scale,
        ),
    }

    calibration = scored["real"][
        scored["real"]["role"] == "threshold_calibration"
    ]
    threshold, source_thresholds = worst_source_quantile(
        {
            str(source): group["S_CISE"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real"][
        scored["real"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(
            np.mean(group["S_CISE"].to_numpy() > threshold)
        )
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(
        np.mean(heldout["S_CISE"].to_numpy() > threshold)
    )
    real_gate_config = protocol["real_only_gate"]
    real_gate_passed = (
        overall_fpr
        <= float(real_gate_config["heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(
            real_gate_config["heldout_each_source_fpr_at_most"]
        )
    )

    gen_by, gen_macro, gen_minimum = evaluate_generator_macro(
        scored["genimage"]
    )
    dda_by, dda_macro, dda_minimum = evaluate_generator_macro(
        scored["dda"]
    )
    cham = scored["chameleon_development"]
    cham_auc = global_v2.auc(
        cham[cham["label"] == "real"]["S_CISE"].to_numpy(),
        cham[cham["label"] == "fake"]["S_CISE"].to_numpy(),
    )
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
    frozen_before_new_chameleon = (
        real_gate_passed and all(development_gates.values())
    )
    if not frozen_before_new_chameleon:
        raise RuntimeError(
            "CISE-P1 development or real-only gate failed; "
            "new Chameleon selection is not authorized"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "model.npz"
    np.savez_compressed(
        model_path,
        feature_names=np.asarray(feature_names),
        center=center,
        scale=scale,
        weight=weight,
        selected_feature_names=np.asarray(selected_names),
        source_shift=source_shift,
        consistency=consistency,
        minimum_effect=minimum_effect,
        cond_center=np.asarray(cond_center),
        cond_scale=np.asarray(cond_scale),
        tail_center=np.asarray(tail_center),
        tail_scale=np.asarray(tail_scale),
        fusion_weights=np.asarray((0.5, 0.5)),
        fixed_threshold=np.asarray(threshold),
    )
    for name, frame in scored.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
    metrics = {
        "frozen_before_new_chameleon": frozen_before_new_chameleon,
        "new_chameleon_images_read": 0,
        "selected_conditional_feature_count": len(selected_names),
        "selected_conditional_features": selected_names,
        "real_gate": {
            "passed": real_gate_passed,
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
        "protocol_sha256": sha256(args.protocol),
        "model_sha256": sha256(model_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# Frozen CISE-P1",
        "",
        f"- Frozen before new Chameleon selection: "
        f"**{frozen_before_new_chameleon}**",
        f"- Selected conditional features: {len(selected_names)}",
        f"- Real-only heldout FPR: {overall_fpr:.3%}",
        f"- GenImage Macro-AUROC: **{gen_macro:.4f}**",
        f"- GenImage minimum generator AUROC: **{gen_minimum:.4f}**",
        f"- DDA development Macro-AUROC: **{dda_macro:.4f}**",
        f"- Chameleon development AUROC: **{cham_auc:.4f}**",
        "",
        "The feature rule, signs, weights, equal fusion, and threshold are "
        "now frozen. No new Chameleon image has been selected or scored.",
    ]
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P1 frozen: features={len(selected_names)}; "
        f"GenImage={gen_macro:.4f}; Chameleon-dev={cham_auc:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
