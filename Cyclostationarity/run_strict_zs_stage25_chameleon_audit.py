from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cyclo_pilot.csd import sha256
from train_strict_zs_progressive import load_model, score_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory same-image Chameleon audit of the strict-ZS "
            "stage-25 visual branch, P3, and D2b."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/strict_zs_full_v1/stage_25.pt"),
    )
    parser.add_argument(
        "--training-metrics",
        type=Path,
        default=Path(
            "outputs/strict_zs_full_v1/training_metrics.json"
        ),
    )
    parser.add_argument(
        "--branch-scores",
        type=Path,
        default=Path("outputs/operator_bank_v1/chameleon_scores.csv"),
    )
    parser.add_argument(
        "--registered-real",
        type=Path,
        default=Path(
            "outputs/codec_robust_multisource/"
            "registered_real_scores.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/strict_zs_full_v1/chameleon_stage25_audit"
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261325)
    return parser.parse_args()


def bootstrap_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    real = scores[labels == 0]
    fake = scores[labels == 1]
    bootstrap_labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled = np.concatenate(
            (
                real[rng.integers(0, len(real), len(real))],
                fake[rng.integers(0, len(fake), len(fake))],
            )
        )
        values[index] = roc_auc_score(bootstrap_labels, sampled)
    return np.quantile(values, (0.025, 0.975)).tolist()


def branch_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    real = scores[labels == 0]
    fake = scores[labels == 1]
    fpr = float(np.mean(real > threshold))
    tpr = float(np.mean(fake > threshold))
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auroc_ci95": bootstrap_auc(
            labels, scores, replicates, seed
        ),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "fixed_threshold": threshold,
        "real_fpr": fpr,
        "fake_tpr": tpr,
        "balanced_accuracy": 0.5 * (1.0 - fpr + tpr),
    }


def source_only_thresholds(
    registered: pd.DataFrame,
    score_column: str,
) -> tuple[float, dict[str, float]]:
    calibration = registered[
        (registered["role"] == "threshold_calibration")
        & registered["source"].isin(("coco_train", "lsun"))
    ]
    thresholds = {
        str(source): float(
            np.quantile(
                group[score_column], 0.95, method="higher"
            )
        )
        for source, group in calibration.groupby("source")
    }
    if set(thresholds) != {"coco_train", "lsun"}:
        raise RuntimeError("Missing COCO/LSUN source calibration")
    return max(thresholds.values()), thresholds


def main() -> None:
    args = parse_args()
    training = json.loads(
        args.training_metrics.read_text(encoding="utf-8")
    )
    if training["completed_stages"] != ["25"]:
        raise RuntimeError("Expected exactly the completed stage-25 model")
    stage = training["stages"][0]
    if sha256(args.checkpoint) != stage["checkpoint_sha256"]:
        raise RuntimeError("Stage-25 checkpoint changed")
    if training["target_source_samples_read"] != 0:
        raise RuntimeError("Target source entered progressive training")

    frame = pd.read_csv(args.branch_scores)
    if len(frame) != 1024:
        raise RuntimeError(f"Expected 1024 Chameleon rows, got {len(frame)}")
    if set(frame["label"]) != {"real", "fake"}:
        raise RuntimeError("Unexpected Chameleon labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    frame["stage25_visual"] = score_paths(
        model,
        frame["path"].astype(str).tolist(),
        device,
        args.workers,
    )
    labels = (frame["label"] == "fake").to_numpy(np.int64)
    registered = pd.read_csv(args.registered_real)
    p3_threshold, p3_sources = source_only_thresholds(
        registered, "S_P3"
    )
    d2b_threshold, d2b_sources = source_only_thresholds(
        registered, "D2b_logit"
    )
    visual_threshold = float(
        stage["source_only_threshold"]["threshold"]
    )
    metrics = {
        "status": "EXPLORATORY_TARGET_AUDIT",
        "reason": (
            "Chameleon was read before the registered stage-100 final "
            "model; results are target-data zero-shot but not a pristine "
            "final confirmation."
        ),
        "same_images_for_all_branches": True,
        "real_count": int(np.sum(labels == 0)),
        "fake_count": int(np.sum(labels == 1)),
        "training_or_threshold_chameleon_images": 0,
        "calibration_sources": ["coco_train", "lsun"],
        "source_thresholds": {
            "stage25_visual": stage["source_only_threshold"][
                "source_thresholds"
            ],
            "P3": p3_sources,
            "D2b": d2b_sources,
        },
        "branches": {
            "stage25_visual": branch_metrics(
                labels,
                frame["stage25_visual"].to_numpy(np.float64),
                visual_threshold,
                args.bootstrap,
                args.seed,
            ),
            "P3": branch_metrics(
                labels,
                frame["S_P3"].to_numpy(np.float64),
                p3_threshold,
                args.bootstrap,
                args.seed + 1,
            ),
            "D2b": branch_metrics(
                labels,
                frame["D2b_logit"].to_numpy(np.float64),
                d2b_threshold,
                args.bootstrap,
                args.seed + 2,
            ),
        },
        "checkpoint_sha256": sha256(args.checkpoint),
        "input_branch_scores_sha256": sha256(args.branch_scores),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    scores_path = args.output / "scores.csv"
    frame[
        [
            "path",
            "label",
            "stage25_visual",
            "S_P3",
            "D2b_logit",
        ]
    ].to_csv(scores_path, index=False)
    metrics["scores_sha256"] = sha256(scores_path)
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
