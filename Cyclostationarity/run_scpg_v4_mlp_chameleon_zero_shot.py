from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)

from cyclo_pilot.csd import sha256
from run_scpg_v4_deep_gmnq_pilot import (
    fit_logistic,
    gmnq_array,
    model_factory,
    predict_neural,
    select_around_1500,
    token_array,
)


TRAIN_FEATURES = Path("outputs/scpg_v4_1k_genimage/train_features.csv")
GENIMAGE_VALIDATION = Path(
    "outputs/scpg_v4_1k_genimage/validation_scores.csv"
)
CHAMELEON_SCORES = Path(
    "outputs/scpg_v4_chameleon_zero_shot/zero_shot_scores.csv"
)
DEEP_ROOT = Path("outputs/scpg_v4_deep_gmnq_pilot_1p5k")
OUTPUT = Path("outputs/scpg_v4_mlp_chameleon_zero_shot")
SEED = 2026073123


def target(frame: pd.DataFrame) -> np.ndarray:
    return (
        frame["label"]
        .astype(str)
        .str.casefold()
        .eq("fake")
        .astype(np.int64)
        .to_numpy()
    )


def select_genimage_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    # Youden's J is equivalent to maximum balanced accuracy.  This function is
    # called only with GenImage validation data, never Chameleon data.
    return float(thresholds[int(np.argmax(tpr - fpr))])


def metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    prediction = (scores >= threshold).astype(np.int64)
    real = labels == 0
    fake = labels == 1
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, prediction)
        ),
        "real_fpr": float(np.mean(prediction[real] == 1)),
        "fake_tpr": float(np.mean(prediction[fake] == 1)),
        "genimage_frozen_threshold": threshold,
    }


def bootstrap(
    labels: np.ndarray,
    score_columns: dict[str, np.ndarray],
    replicates: int = 1000,
) -> dict[str, object]:
    real = np.flatnonzero(labels == 0)
    fake = np.flatnonzero(labels == 1)
    rng = np.random.default_rng(SEED + 9000)
    draws = {
        name: np.empty(replicates, dtype=np.float64)
        for name in score_columns
    }
    delta = np.empty(replicates, dtype=np.float64)
    for row in range(replicates):
        index = np.concatenate(
            (
                rng.choice(real, size=len(real), replace=True),
                rng.choice(fake, size=len(fake), replace=True),
            )
        )
        selected_labels = labels[index]
        for name, values in score_columns.items():
            draws[name][row] = roc_auc_score(
                selected_labels, values[index]
            )
        delta[row] = draws["equal_deep_logistic"][row] - draws[
            "existing_scpg_global"
        ][row]
    return {
        "replicates": replicates,
        "auroc_ci95": {
            name: np.quantile(values, (0.025, 0.975)).tolist()
            for name, values in draws.items()
        },
        "equal_fusion_minus_existing": {
            "point": float(
                roc_auc_score(labels, score_columns["equal_deep_logistic"])
                - roc_auc_score(labels, score_columns["existing_scpg_global"])
            ),
            "ci95": np.quantile(delta, (0.025, 0.975)).tolist(),
        },
    }


def main() -> None:
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    source_train = pd.read_csv(TRAIN_FEATURES)
    selected = select_around_1500(source_train, 207, SEED)
    genimage = pd.read_csv(GENIMAGE_VALIDATION)
    chameleon = pd.read_csv(CHAMELEON_SCORES)
    if set(selected["path"].str.casefold()) & set(
        chameleon["path"].str.casefold()
    ):
        raise RuntimeError("GenImage training and Chameleon path overlap")
    if len(chameleon) != 1024 or target(chameleon).sum() != 512:
        raise RuntimeError("Unexpected frozen Chameleon cohort")

    checkpoint = torch.load(
        DEEP_ROOT / "deep_gmnq_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    network = model_factory(str(checkpoint["architecture"])).to(device)
    network.load_state_dict(checkpoint["model_state_dict"])
    network.eval()
    linear = fit_logistic(selected)
    calibration = json.loads(
        (DEEP_ROOT / "metrics.json").read_text(encoding="utf-8")
    )["score_calibration"]

    def score(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        deep = predict_neural(network, token_array(frame), device, 128)
        linear_score = linear.decision_function(gmnq_array(frame))
        fusion = 0.5 * (
            (deep - float(calibration["deep_real_center"]))
            / float(calibration["deep_real_scale"])
            + (linear_score - float(calibration["logistic_real_center"]))
            / float(calibration["logistic_real_scale"])
        )
        return {
            "deep_gmnq": deep.astype(np.float64),
            "linear_gmnq_1498": linear_score.astype(np.float64),
            "equal_deep_logistic": fusion.astype(np.float64),
            "existing_scpg_global": frame["SCPG_global"].to_numpy(
                np.float64
            ),
        }

    genimage_score = score(genimage)
    chameleon_score = score(chameleon)
    genimage_labels = target(genimage)
    chameleon_labels = target(chameleon)
    thresholds = {
        name: select_genimage_threshold(genimage_labels, values)
        for name, values in genimage_score.items()
    }
    genimage_metrics = {
        name: metrics(genimage_labels, values, thresholds[name])
        for name, values in genimage_score.items()
    }
    chameleon_metrics = {
        name: metrics(chameleon_labels, values, thresholds[name])
        for name, values in chameleon_score.items()
    }
    boot = bootstrap(chameleon_labels, chameleon_score)

    scored = chameleon[["path", "label", "generator"]].copy()
    for name, values in chameleon_score.items():
        scored[name] = values
        scored[f"{name}_prediction"] = (
            values >= thresholds[name]
        ).astype(np.int64)
    scores_path = OUTPUT / "zero_shot_scores.csv"
    scored.to_csv(scores_path, index=False)

    payload = {
        "status": "frozen_zero_target_calibration_evaluation",
        "model_refit_on_chameleon": False,
        "chameleon_real_used_for_calibration": False,
        "chameleon_labels_used_for_threshold_or_fusion": False,
        "direction_flip": False,
        "training_count": len(selected),
        "chameleon_real_count": int(np.sum(chameleon_labels == 0)),
        "chameleon_fake_count": int(np.sum(chameleon_labels == 1)),
        "threshold_source": "GenImage validation only",
        "genimage_validation": genimage_metrics,
        "chameleon_zero_shot": chameleon_metrics,
        "bootstrap": boot,
        "runtime_seconds": float(time.perf_counter() - started),
        "device": str(device),
        "inputs": {
            "train_features_sha256": sha256(TRAIN_FEATURES),
            "genimage_validation_sha256": sha256(GENIMAGE_VALIDATION),
            "chameleon_features_sha256": sha256(CHAMELEON_SCORES),
            "deep_checkpoint_sha256": sha256(
                DEEP_ROOT / "deep_gmnq_checkpoint.pt"
            ),
        },
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fusion = chameleon_metrics["equal_deep_logistic"]
    deep = chameleon_metrics["deep_gmnq"]
    linear_metric = chameleon_metrics["linear_gmnq_1498"]
    old = chameleon_metrics["existing_scpg_global"]
    fusion_ci = boot["auroc_ci95"]["equal_deep_logistic"]
    report = (
        "# SCPG-v4 + MLP Chameleon zero-target-calibration test\n\n"
        f"- Cohort: 512 real + 512 fake\n"
        f"- MLP AUROC / AP: {deep['auroc']:.4f} / {deep['average_precision']:.4f}\n"
        f"- 1.5K linear AUROC / AP: {linear_metric['auroc']:.4f} / {linear_metric['average_precision']:.4f}\n"
        f"- Equal fusion AUROC / AP: {fusion['auroc']:.4f} / {fusion['average_precision']:.4f}\n"
        f"- Equal fusion AUROC 95% CI: {fusion_ci[0]:.4f}-{fusion_ci[1]:.4f}\n"
        f"- Equal fusion ACC / FPR / TPR: {fusion['accuracy']:.4f} / {fusion['real_fpr']:.4f} / {fusion['fake_tpr']:.4f}\n"
        f"- Existing SCPG-global AUROC: {old['auroc']:.4f}\n"
        "- Chameleon calibration/refit/direction flip: none\n"
        "- Caveat: this is the previously frozen historical Chameleon cohort, not a newly sampled untouched block.\n"
    )
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
