from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import run_dmfa0 as dmfa
import run_realonly_nyquist_surrogate as v1


SCORE = "S_surrogate_matched_filter"
FEATURES = v1.FEATURES


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent mismatch: {path}")


def z_features(frame: pd.DataFrame, projection: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(
        (frame[FEATURES].to_numpy(np.float64) - projection["center"][None, :])
        / projection["scale"][None, :],
        -8.0,
        8.0,
    )


def add_score(
    frame: pd.DataFrame,
    projection: dict[str, np.ndarray],
    weight: np.ndarray,
    score_center: float,
    score_scale: float,
) -> None:
    frame[SCORE] = (
        z_features(frame, projection) @ weight - score_center
    ) / score_scale


def main() -> None:
    protocol_path = Path("realonly_surrogate_matched_filter_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_surrogate_matched_filter")
    output.mkdir(parents=True, exist_ok=True)

    projection_file = np.load(
        Path(str(protocol["data"]["surrogate_projection"])), allow_pickle=False
    )
    projection = {name: projection_file[name] for name in projection_file.files}
    if projection["feature_names"].astype(str).tolist() != FEATURES:
        raise RuntimeError("Frozen projection feature order changed")
    selected = projection["selected"].astype(bool)
    if int(np.sum(selected)) < int(protocol["matched_filter"]["selected_at_least"]):
        raise RuntimeError("Too few cross-kernel-stable coordinates")

    real = pd.read_csv(Path(str(protocol["data"]["real_features"])))
    reference = real.loc[real["role"].eq("reference_fit")].copy()
    calibration = real.loc[real["role"].eq("threshold_calibration")].copy()
    heldout = real.loc[real["role"].eq("heldout_gate")].copy()
    reference_z = z_features(reference, projection)[:, selected]
    covariance = LedoitWolf(assume_centered=False).fit(reference_z)
    fit_effect = np.mean(projection["fit_effects"][:, selected], axis=0)
    selected_weight = covariance.precision_ @ fit_effect
    if float(np.dot(selected_weight, fit_effect)) <= 0:
        raise RuntimeError("Matched-filter orientation is not positive")
    selected_weight /= max(np.sum(np.abs(selected_weight)), 1e-12)
    weight = np.zeros(len(FEATURES), dtype=np.float64)
    weight[selected] = selected_weight

    raw_reference = z_features(reference, projection) @ weight
    score_center = float(np.median(raw_reference))
    score_scale = float(
        max(1.4826 * np.median(np.abs(raw_reference - score_center)), 1e-6)
    )
    for frame in (reference, calibration, heldout):
        add_score(frame, projection, weight, score_center, score_scale)

    validation_effect = projection["validation_effects"] @ weight / score_scale
    fit_projected_effect = projection["fit_effects"] @ weight / score_scale
    surrogate_gate_config = protocol["surrogate_gate"]
    surrogate_gate = bool(
        np.all(validation_effect > 0)
        and float(np.min(validation_effect))
        >= float(surrogate_gate_config["each_validation_group_effect_at_least"])
        and np.all(fit_projected_effect > 0)
    )

    threshold, source_thresholds = dmfa.source_worst_threshold(
        calibration, SCORE, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(heldout, SCORE, threshold)
    real_gate_config = protocol["real_only_gate"]
    real_gate = bool(
        fpr["overall"] <= float(real_gate_config["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(real_gate_config["heldout_each_source_fpr_at_most"])
    )
    audit = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_images_read_before_gate": 0,
        "selected_count": int(np.sum(selected)),
        "ledoit_wolf_shrinkage": float(covariance.shrinkage_),
        "effective_weight_l2": float(np.linalg.norm(selected_weight)),
        "surrogate_gate": {
            "passed": surrogate_gate,
            "fit_projected_effects": fit_projected_effect.tolist(),
            "validation_projected_effects": validation_effect.tolist(),
            "minimum_validation_effect": float(np.min(validation_effect)),
        },
        "real_score_gate": {
            "passed": real_gate,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
    }
    np.savez(
        output / "matched_filter.npz",
        feature_names=np.asarray(FEATURES),
        selected=selected.astype(np.int8),
        weight=weight,
        score_center=score_center,
        score_scale=score_scale,
        covariance=covariance.covariance_,
        precision=covariance.precision_,
        shrinkage=np.asarray(covariance.shrinkage_),
    )
    for name, frame in (
        ("reference", reference),
        ("calibration", calibration),
        ("heldout", heldout),
    ):
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    (output / "real_only_metrics.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)
    if not (surrogate_gate and real_gate):
        (output / "report.md").write_text(
            "# Real-only surrogate matched filter\n\n"
            "A frozen real-only gate failed; no fake feature file was read.\n",
            encoding="utf-8",
        )
        return

    verify_deferred(protocol)
    tests = {
        "genimage": pd.read_csv(protocol["data"]["genimage_features"]),
        "chameleon_a": pd.read_csv(protocol["data"]["chameleon_a_features"]),
        "chameleon_b": pd.read_csv(protocol["data"]["chameleon_b_features"]),
    }
    for name, frame in tests.items():
        if "generator" not in frame:
            frame["generator"] = np.where(
                frame["label"].astype(str).str.lower().eq("real"), "real", "fake"
            )
        add_score(frame, projection, weight, score_center, score_scale)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
    combined = pd.concat((tests["chameleon_a"], tests["chameleon_b"]), ignore_index=True)
    gen = v1.generator_metrics(tests["genimage"], SCORE)
    result = {
        "threshold": threshold,
        "heldout_fpr": fpr,
        "genimage": {
            **v1.metrics(tests["genimage"], SCORE, threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": v1.metrics(tests["chameleon_a"], SCORE, threshold),
        "chameleon_b": v1.metrics(tests["chameleon_b"], SCORE, threshold),
        "chameleon_combined": v1.metrics(combined, SCORE, threshold),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    report = (
        "# Real-only surrogate matched filter\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**, minimum "
        f"**{gen['minimum']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
