from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cyclo_pilot.csd import protocol_from_json, sha256
from run_hybrid_r0d_confirmation import load_r0, score_r0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("r1_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/r1_confirmation/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/r1_confirmation"),
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("r1_protocol", "r1_protocol_sha256"),
        ("r1_checkpoint", "r1_checkpoint_sha256"),
        ("r1_training_metrics", "r1_training_metrics_sha256"),
        ("r1_development_metrics", "r1_development_metrics_sha256"),
        ("r1_train_manifest", "r1_train_manifest_sha256"),
        ("r1_registered_real_scores", "r1_registered_real_scores_sha256"),
        ("r1_old_chameleon_scores", "r1_old_chameleon_scores_sha256"),
        (
            "prior_exclusion_registry",
            "prior_exclusion_registry_sha256",
        ),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")


def bootstrap_auc(
    real: np.ndarray,
    fake: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    for index in range(replicates):
        sampled = np.concatenate(
            (
                real[rng.integers(0, len(real), len(real))],
                fake[rng.integers(0, len(fake), len(fake))],
            )
        )
        values[index] = roc_auc_score(labels, sampled)
    return np.quantile(values, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("R1 confirmation protocol is not locked")
    verify(protocol)
    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("R1 manifest/protocol mismatch")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("R1 manifest was not selected pre-score")
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("R1 selection read scores")
    rows = []
    for label, key in (
        ("real", "real_test"),
        ("fake", "fake_test"),
    ):
        for row in manifest[key]:
            path = Path(str(row["path"]))
            if sha256(path).lower() != str(row["sha256"]).lower():
                raise RuntimeError(f"R1 image changed: {path}")
            rows.append({"path": str(path), "label": label})
    scores = pd.DataFrame(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = protocol["parent"]
    model = load_r0(Path(str(parent["r1_checkpoint"])), device)
    scores["R1"] = score_r0(
        model, scores["path"].astype(str).tolist(), device
    )

    base = pd.read_csv(
        Path(str(parent["r1_registered_real_scores"]))
    )
    calibration_parts = [
        group.assign(calibration_source=str(source))
        for source, group in base[
            base["role"] == "threshold_calibration"
        ].groupby("source")
    ]
    train_manifest = json.loads(
        Path(str(parent["r1_train_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    web_train_paths = {
        str(row["path"]).lower()
        for row in train_manifest["rows"]
        if str(row["group"]) == "web_real"
    }
    old_web = pd.read_csv(
        Path(str(parent["r1_old_chameleon_scores"]))
    )
    web_calibration = old_web[
        (old_web["label"] == "real")
        & ~old_web["path"].astype(str).str.lower().isin(web_train_paths)
    ].copy()
    if len(web_calibration) != 128:
        raise RuntimeError(
            f"Expected 128 non-training Web real, "
            f"found {len(web_calibration)}"
        )
    web_calibration["calibration_source"] = "web_chameleon"
    calibration_parts.append(web_calibration)
    calibration = pd.concat(calibration_parts, ignore_index=True)
    source_thresholds = {
        str(source): float(
            np.quantile(group["R1"], 0.95, method="higher")
        )
        for source, group in calibration.groupby("calibration_source")
    }
    threshold = max(source_thresholds.values())
    real = scores[scores["label"] == "real"]["R1"].to_numpy()
    fake = scores[scores["label"] == "fake"]["R1"].to_numpy()
    labels = (scores["label"] == "fake").to_numpy(np.int64)
    auc = float(roc_auc_score(labels, scores["R1"]))
    ap = float(average_precision_score(labels, scores["R1"]))
    ci = bootstrap_auc(
        real,
        fake,
        int(protocol["confirmation"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 9000,
    )
    real_fpr = float(np.mean(real > threshold))
    fake_tpr = float(np.mean(fake > threshold))
    balanced_accuracy = 0.5 * (1.0 - real_fpr + fake_tpr)
    gate_config = protocol["confirmation"]["gates"]
    gates = {
        "auroc": auc > float(gate_config["auroc_above"]),
        "auroc_lower_ci": ci[0]
        > float(gate_config["auroc_lower_ci_above"]),
        "real_fpr": real_fpr
        < float(gate_config["real_fpr_below"]),
        "balanced_accuracy": balanced_accuracy
        > float(gate_config["balanced_accuracy_above"]),
    }
    passed = all(gates.values())
    scores.to_csv(args.output / "scores.csv", index=False)
    calibration.to_csv(
        args.output / "threshold_calibration.csv", index=False
    )
    metrics = {
        "verdict": "PASS" if passed else "FAIL",
        "all_gates_passed": passed,
        "real_count": len(real),
        "fake_count": len(fake),
        "auroc": auc,
        "auroc_ci95": ci,
        "average_precision": ap,
        "fixed_threshold": threshold,
        "source_thresholds": source_thresholds,
        "real_fpr": real_fpr,
        "fake_tpr": fake_tpr,
        "balanced_accuracy": balanced_accuracy,
        "gates": gates,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(args.output / "scores.csv"),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(
            [
                "# R1 independent-block confirmation",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                (
                    f"- AUROC: **{auc:.4f}** "
                    f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})"
                ),
                f"- Fixed-threshold real FPR: {real_fpr:.4f}",
                f"- Fixed-threshold fake TPR: {fake_tpr:.4f}",
                f"- Balanced accuracy: {balanced_accuracy:.4f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
