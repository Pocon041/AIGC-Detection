from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.crw import (
    conformal_pvalue,
    load_full_predictor,
    reference_from_arrays,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen SCPG-v4 zero-shot on Chameleon."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_v4_chameleon_zero_shot_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "outputs/scpg_v4_chameleon_zero_shot/manifest.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_v4_chameleon_zero_shot"),
    )
    return parser.parse_args()


def verify_frozen_inputs(
    protocol: dict[str, object],
    protocol_path: Path,
    manifest: dict[str, object],
) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("references", "references_sha256"),
        ("frozen_model", "frozen_model_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    if manifest["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("Manifest/protocol hash mismatch")


def record_paths(rows: list[dict[str, object]]) -> list[Path]:
    output = []
    for row in rows:
        path = Path(str(row["path"]))
        if sha256(path) != str(row["sha256"]):
            raise RuntimeError(f"Selected image changed: {path}")
        output.append(path)
    return output


def binary_metrics(
    real: np.ndarray,
    fake: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    values = np.concatenate((real, fake))
    output = {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(
            average_precision_score(labels, values)
        ),
    }
    if threshold is not None:
        output.update(
            {
                "threshold": float(threshold),
                "real_fpr": float(np.mean(real >= threshold)),
                "fake_tpr": float(np.mean(fake >= threshold)),
                "balanced_accuracy": float(
                    0.5
                    * (
                        np.mean(real < threshold)
                        + np.mean(fake >= threshold)
                    )
                ),
            }
        )
    return output


def bootstrap(
    real_scores: dict[str, np.ndarray],
    fake_scores: dict[str, np.ndarray],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    names = list(real_scores)
    rng = np.random.default_rng(seed)
    aucs = {
        name: np.empty(replicates, dtype=np.float64)
        for name in names
    }
    delta = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_index = rng.integers(
            0, len(next(iter(real_scores.values()))),
            size=len(next(iter(real_scores.values()))),
        )
        fake_index = rng.integers(
            0, len(next(iter(fake_scores.values()))),
            size=len(next(iter(fake_scores.values()))),
        )
        for name in names:
            aucs[name][replicate] = global_v2.auc(
                real_scores[name][real_index],
                fake_scores[name][fake_index],
            )
        delta[replicate] = (
            aucs["SCPG_global"][replicate]
            - aucs["T_GM"][replicate]
        )
    return {
        "replicates": replicates,
        "auc_ci95": {
            name: np.quantile(values, (0.025, 0.975)).tolist()
            for name, values in aucs.items()
        },
        "SCPG_global_minus_T_GM": {
            "point": (
                global_v2.auc(
                    real_scores["SCPG_global"],
                    fake_scores["SCPG_global"],
                )
                - global_v2.auc(
                    real_scores["T_GM"], fake_scores["T_GM"]
                )
            ),
            "ci95": np.quantile(
                delta, (0.025, 0.975)
            ).tolist(),
        },
    }


def quantiles(values: np.ndarray) -> dict[str, float]:
    points = np.quantile(values, (0.05, 0.25, 0.5, 0.75, 0.95))
    return {
        name: float(value)
        for name, value in zip(
            ("q05", "q25", "q50", "q75", "q95"),
            points,
            strict=True,
        )
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Chameleon protocol is not locked")
    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )
    verify_frozen_inputs(protocol, args.protocol, manifest)
    calibration_paths = record_paths(manifest["real_calibration"])
    real_paths = record_paths(manifest["real_test"])
    fake_paths = record_paths(manifest["fake_test"])

    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(protocol["data"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    reference_file = np.load(Path(str(parent["references"])))
    reference_gm = reference_from_arrays(reference_file, "q75_GM")
    reference_gmn = reference_from_arrays(reference_file, "q75_GMN")
    frozen = json.loads(
        Path(str(parent["frozen_model"])).read_text(encoding="utf-8")
    )
    model_data = frozen["global"]["model"]
    detector = global_v2.LinearScore(
        family=str(model_data["family"]),
        coefficient=np.asarray(
            model_data["coefficient"], dtype=np.float64
        ),
        intercept=float(model_data["intercept"]),
    )
    frozen_threshold = float(frozen["global"]["threshold"])

    print("Extracting real-only external calibration scores...", flush=True)
    calibration = global_v2.extract_rows(
        calibration_paths,
        {},
        predictor,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    calibration["SCPG_global"] = detector.score(calibration)
    print("Extracting untouched Chameleon zero-shot test...", flush=True)
    test = global_v2.extract_rows(
        real_paths,
        {"chameleon": fake_paths},
        predictor,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    test["SCPG_global"] = detector.score(test)
    args.output.mkdir(parents=True, exist_ok=True)
    calibration_path = args.output / "real_calibration_scores.csv"
    scores_path = args.output / "zero_shot_scores.csv"
    calibration.to_csv(calibration_path, index=False)
    test.to_csv(scores_path, index=False)

    real = test[test["label"] == "real"].reset_index(drop=True)
    fake = test[test["label"] == "fake"].reset_index(drop=True)
    score_names = ("SCPG_global", "T_GM", "T_GMN")
    evaluation = {
        name: binary_metrics(
            real[name].to_numpy(),
            fake[name].to_numpy(),
            frozen_threshold if name == "SCPG_global" else None,
        )
        for name in score_names
    }
    boot = bootstrap(
        {
            name: real[name].to_numpy()
            for name in score_names
        },
        {
            name: fake[name].to_numpy()
            for name in score_names
        },
        int(protocol["primary_endpoint"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )

    sorted_calibration = np.sort(
        calibration["SCPG_global"].to_numpy()
    )
    real_p = np.asarray(
        [
            conformal_pvalue(value, sorted_calibration)
            for value in real["SCPG_global"].to_numpy()
        ]
    )
    fake_p = np.asarray(
        [
            conformal_pvalue(value, sorted_calibration)
            for value in fake["SCPG_global"].to_numpy()
        ]
    )
    alpha = float(
        protocol["external_recalibration_companion"]["alpha"]
    )
    recalibration = {
        "alpha": alpha,
        "calibration_real_count": len(calibration),
        "test_real_count": len(real),
        "test_fake_count": len(fake),
        "empirical_real_fpr": float(np.mean(real_p <= alpha)),
        "empirical_fake_tpr": float(np.mean(fake_p <= alpha)),
        "balanced_accuracy": float(
            0.5
            * (
                np.mean(real_p > alpha)
                + np.mean(fake_p <= alpha)
            )
        ),
        "coverage_claim_on_external_test": False,
    }
    auc_ci = boot["auc_ci95"]["SCPG_global"]
    delta_ci = boot["SCPG_global_minus_T_GM"]["ci95"]
    gates = {
        "external_signal": auc_ci[0] > 0.5,
        "useful_signal": auc_ci[0] > 0.65,
        "conditional_increment": delta_ci[0] > 0.0,
        "frozen_threshold_operational": (
            evaluation["SCPG_global"]["balanced_accuracy"] > 0.55
        ),
    }
    distributions = {
        "external_calibration_real": quantiles(
            calibration["SCPG_global"].to_numpy()
        ),
        "zero_shot_test_real": quantiles(
            real["SCPG_global"].to_numpy()
        ),
        "zero_shot_test_fake": quantiles(
            fake["SCPG_global"].to_numpy()
        ),
    }
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "model_refit": False,
        "direction_flip": False,
        "frozen_threshold_changed": False,
        "zero_shot": {
            "real_count": len(real),
            "fake_count": len(fake),
            "evaluation": evaluation,
            "bootstrap": boot,
            "gates": gates,
            "score_distributions": distributions,
        },
        "external_real_recalibration_companion": recalibration,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "calibration_scores_sha256": sha256(calibration_path),
        "zero_shot_scores_sha256": sha256(scores_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    primary = evaluation["SCPG_global"]
    report = [
        "# Frozen SCPG-v4 Chameleon zero-shot",
        "",
        f"- AUROC: **{primary['auroc']:.4f}** "
        f"(95% CI {auc_ci[0]:.4f}–{auc_ci[1]:.4f})",
        f"- Average precision: {primary['average_precision']:.4f}",
        (
            "- Frozen GenImage threshold balanced accuracy: "
            f"{primary['balanced_accuracy']:.4f}"
        ),
        (
            "- Frozen threshold real FPR / fake TPR: "
            f"{primary['real_fpr']:.4f} / "
            f"{primary['fake_tpr']:.4f}"
        ),
        (
            "- T_GM / T_GMN AUROC: "
            f"{evaluation['T_GM']['auroc']:.4f} / "
            f"{evaluation['T_GMN']['auroc']:.4f}"
        ),
        (
            "- SCPG minus T_GM paired delta: "
            f"{boot['SCPG_global_minus_T_GM']['point']:+.4f} "
            f"(95% CI {delta_ci[0]:+.4f}–{delta_ci[1]:+.4f})"
        ),
        (
            "- External real-only conformal FPR / fake TPR: "
            f"{recalibration['empirical_real_fpr']:.4f} / "
            f"{recalibration['empirical_fake_tpr']:.4f}"
        ),
        "",
        "The primary AUROC is zero-shot. The conformal companion uses "
        "external real calibration and carries no exchangeability guarantee "
        "for an unrelated future source.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
