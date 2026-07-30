from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

import analyze_cise_p4_ablation as ablation
import run_cise_p3_dev as p3
import run_cise_p4_dev as p4
import run_scpg_v2_genimage as global_v2
from cyclo_pilot.conditional_spectral import (
    conditional_residual_feature_names,
    conditional_residual_features,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.heteroscedastic_spectral import (
    HeteroscedasticSpectralMLP,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confirm frozen CISE-P5 on fifth Chameleon holdout."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cise_p5_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/cise_p5/chameleon_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p5_confirmation"),
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p5_protocol", "p5_protocol_sha256"),
        ("p5_metrics", "p5_metrics_sha256"),
        ("p5_projection", "p5_projection_sha256"),
        (
            "p5_residual_calibrator",
            "p5_residual_calibrator_sha256",
        ),
        ("p5_predictor", "p5_predictor_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen P5 parent changed: {path}")


def bootstrap_auc(
    real: np.ndarray,
    fake: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled_real = real[
            rng.integers(0, len(real), size=len(real))
        ]
        sampled_fake = fake[
            rng.integers(0, len(fake), size=len(fake))
        ]
        output[index] = global_v2.auc(sampled_real, sampled_fake)
    return np.quantile(output, (0.025, 0.975)).tolist()


def image_features(
    images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    residual_center: np.ndarray,
    residual_scale: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    raw_images = ablation.predict_raw(
        images, model, transforms, device
    )
    rows = []
    for image in raw_images:
        phase_rows = []
        for mean_residual, _, grid in image:
            residual = (
                mean_residual - residual_center[None, :]
            ) / residual_scale[None, :]
            phase_rows.append(
                conditional_residual_features(residual, grid)
            )
        rows.append(np.mean(np.stack(phase_rows), axis=0))
    return np.stack(rows)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P5 confirmation protocol is not locked")
    verify_parents(protocol)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("P5 manifest and protocol differ")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("P5 manifest was not selected before scoring")
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("P5 selection was not score-blind")
    parent = protocol["parent"]
    frozen = json.loads(
        Path(str(parent["p5_metrics"])).read_text(encoding="utf-8")
    )
    if not frozen["frozen_before_confirmation"]:
        raise RuntimeError("P5 was not frozen before confirmation")

    rows = [
        {"path": str(row["path"]), "label": "real"}
        for row in manifest["real_test"]
    ]
    rows.extend(
        {"path": str(row["path"]), "label": "fake"}
        for row in manifest["fake_test"]
    )
    metadata = pd.DataFrame(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor_payload = torch.load(
        Path(str(parent["p5_predictor"])),
        map_location=device,
        weights_only=False,
    )
    model = HeteroscedasticSpectralMLP().to(device)
    model.load_state_dict(predictor_payload["state_dict"])
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in predictor_payload["transforms"].items()
    }
    with np.load(
        Path(str(parent["p5_residual_calibrator"]))
    ) as calibrator:
        residual_center = calibrator["residual_center"]
        residual_scale = calibrator["residual_scale"]
    feature_rows = []
    paths = metadata["path"].astype(str).tolist()
    for start in range(0, len(paths), 16):
        stop = min(start + 16, len(paths))
        images = p4.extract_multiphase(
            paths[start:stop],
            resolution=256,
            workers=args.workers,
            label=f"P5 confirmation {start}:{stop}",
        )
        feature_rows.append(
            image_features(
                images,
                model,
                transforms,
                residual_center,
                residual_scale,
                device,
            )
        )
        if stop % 128 == 0 or stop == len(paths):
            print(
                f"  P5 confirmation: {stop}/{len(paths)} images",
                flush=True,
            )
    features = np.concatenate(feature_rows)
    with np.load(Path(str(parent["p5_projection"]))) as projection:
        feature_names = [
            str(value) for value in projection["feature_names"].tolist()
        ]
        if tuple(feature_names) != (
            conditional_residual_feature_names()
        ):
            raise RuntimeError("P5 feature order changed")
        z = np.clip(
            (features - projection["center"][None, :])
            / projection["scale"][None, :],
            -8,
            8,
        )
        score = (
            z @ projection["weight"]
            - float(projection["score_center"])
        ) / float(projection["score_scale"])
        threshold = float(projection["fixed_threshold"])
    if not np.isclose(
        threshold,
        float(protocol["evaluation"]["fixed_threshold"]),
        atol=1e-12,
    ):
        raise RuntimeError("P5 fixed threshold changed")
    scores = pd.concat(
        [
            metadata,
            pd.DataFrame(features, columns=feature_names),
        ],
        axis=1,
    )
    scores.insert(2, "S_P5", score)
    real = scores[scores["label"] == "real"]["S_P5"].to_numpy()
    fake = scores[scores["label"] == "fake"]["S_P5"].to_numpy()
    auc = global_v2.auc(real, fake)
    ci = bootstrap_auc(
        real,
        fake,
        replicates=int(
            protocol["evaluation"]["bootstrap_replicates"]
        ),
        seed=int(protocol["seed"]) + 9000,
    )
    labels = np.concatenate(
        (np.zeros(len(real)), np.ones(len(fake)))
    )
    combined = np.concatenate((real, fake))
    average_precision = float(
        average_precision_score(labels, combined)
    )
    real_fpr = float(np.mean(real > threshold))
    fake_tpr = float(np.mean(fake > threshold))
    balanced_accuracy = 0.5 * (1.0 - real_fpr + fake_tpr)
    gate_config = protocol["evaluation"]["gates"]
    gates = {
        "auroc": auc > float(gate_config["auroc_above"]),
        "auroc_lower_ci": ci[0]
        > float(gate_config["auroc_lower_ci_above"]),
        "fixed_threshold_balanced_accuracy": balanced_accuracy
        > float(
            gate_config[
                "fixed_threshold_balanced_accuracy_above"
            ]
        ),
        "fixed_threshold_real_fpr": real_fpr
        < float(gate_config["fixed_threshold_real_fpr_below"]),
    }
    passed = all(gates.values())
    args.output.mkdir(parents=True, exist_ok=True)
    score_path = args.output / "scores.csv"
    scores.to_csv(score_path, index=False)
    metrics = {
        "verdict": "PASS" if passed else "FAIL",
        "all_gates_passed": passed,
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "real_count": len(real),
        "fake_count": len(fake),
        "auroc": auc,
        "auroc_ci95": ci,
        "average_precision": average_precision,
        "fixed_threshold": threshold,
        "real_fpr": real_fpr,
        "fake_tpr": fake_tpr,
        "balanced_accuracy": balanced_accuracy,
        "gates": gates,
        "mandatory_development_reports": frozen["development"],
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(score_path),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (args.output / "report.md").write_text(
        "\n".join(
            [
                "# CISE-P5 independent Chameleon confirmation",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                f"- AUROC: **{auc:.4f}** "
                f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
                f"- Average precision: {average_precision:.4f}",
                f"- Fixed-threshold real FPR: {real_fpr:.3%}",
                f"- Fixed-threshold fake TPR: {fake_tpr:.3%}",
                f"- Balanced accuracy: {balanced_accuracy:.4f}",
                "",
                f"- Mandatory GenImage Macro-AUROC: "
                f"{frozen['development']['genimage']['macro_auroc']:.4f}",
                f"- Mandatory DDA Macro-AUROC: "
                f"{frozen['development']['dda']['macro_auroc']:.4f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"CISE-P5 confirmation: {metrics['verdict']}; "
        f"AUC={auc:.4f} [{ci[0]:.4f},{ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
