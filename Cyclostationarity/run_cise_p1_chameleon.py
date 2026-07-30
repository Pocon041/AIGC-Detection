from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.innovation_spectrum import (
    extract_innovation_spectrum_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confirm frozen CISE-P1 on new Chameleon images."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p1_protocol.json")
    )
    parser.add_argument(
        "--frozen", type=Path, default=Path("outputs/cise_p1")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/cise_p1/chameleon_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p1_chameleon_confirmation"),
    )
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P1 protocol is not locked")
    frozen_metrics_path = args.frozen / "metrics.json"
    model_path = args.frozen / "model.npz"
    frozen = json.loads(
        frozen_metrics_path.read_text(encoding="utf-8")
    )
    if frozen["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Frozen CISE-P1 and protocol differ")
    if frozen["model_sha256"] != sha256(model_path):
        raise RuntimeError("Frozen CISE-P1 model changed")
    if not frozen["frozen_before_new_chameleon"]:
        raise RuntimeError("CISE-P1 was not frozen before test")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Manifest and CISE-P1 protocol differ")
    if manifest["frozen_metrics_sha256"] != sha256(
        frozen_metrics_path
    ):
        raise RuntimeError("Manifest predates a different frozen metric")
    if manifest["frozen_model_sha256"] != sha256(model_path):
        raise RuntimeError("Manifest predates a different frozen model")
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("Chameleon selection was not score-blind")

    p0_protocol = protocol_from_json(
        Path(str(protocol["parent"]["p0_protocol"]))
    )
    d1_protocol = protocol_from_json(
        Path(str(p0_protocol["parent"]["crpt_d1_protocol"]))
    )
    d0 = protocol_from_json(
        Path(str(d1_protocol["parent"]["d0_protocol"]))
    )
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(
            d1_protocol["preprocessing"]["input_resolution"]
        ),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(d1_protocol["parent"]["checkpoint"])), device
    )
    rows = [
        {"path": str(row["path"]), "label": "real"}
        for row in manifest["real_test"]
    ]
    rows.extend(
        {"path": str(row["path"]), "label": "fake"}
        for row in manifest["fake_test"]
    )
    metadata = pd.DataFrame(rows)

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    batch = extract_innovation_spectrum_features(
        paths=[Path(path) for path in metadata["path"]],
        model=predictor,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(
            d1_protocol["preprocessing"]["excluded_border_pixels"]
        ),
        residual_clip=float(p0_protocol["operator"]["residual_clip"]),
        patch_size=int(p0_protocol["operator"]["patch_size"]),
        epsilon=1e-8,
        luma_loader=q75_loader,
    )
    if batch.paths != metadata["path"].tolist():
        raise RuntimeError("CISE-P1 Chameleon extraction order changed")
    with np.load(model_path) as model:
        feature_names = [
            str(value) for value in model["feature_names"].tolist()
        ]
        if tuple(feature_names) != batch.feature_names:
            raise RuntimeError("CISE-P1 feature order changed")
        center = model["center"]
        scale = model["scale"]
        weight = model["weight"]
        cond_center = float(model["cond_center"])
        cond_scale = float(model["cond_scale"])
        tail_center = float(model["tail_center"])
        tail_scale = float(model["tail_scale"])
        fusion_weights = model["fusion_weights"]
        threshold = float(model["fixed_threshold"])
    values = batch.features
    z = np.clip(
        (values - center[None, :]) / scale[None, :], -8, 8
    )
    cond = (z @ weight - cond_center) / cond_scale
    tail_index = feature_names.index("spectrum_tail_minus_mid")
    tail = (
        -values[:, tail_index] - tail_center
    ) / tail_scale
    cise = fusion_weights[0] * cond + fusion_weights[1] * tail
    scores = pd.concat(
        [
            metadata,
            pd.DataFrame(values, columns=feature_names),
        ],
        axis=1,
    )
    scores.insert(2, "S_cond", cond)
    scores.insert(3, "S_tail", tail)
    scores.insert(4, "S_CISE", cise)
    real = scores[scores["label"] == "real"]["S_CISE"].to_numpy()
    fake = scores[scores["label"] == "fake"]["S_CISE"].to_numpy()
    auc = global_v2.auc(real, fake)
    ci = bootstrap_auc(
        real,
        fake,
        replicates=int(
            protocol["new_chameleon_confirmation"][
                "bootstrap_replicates"
            ]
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
    gate_config = protocol["new_chameleon_confirmation"]["gates"]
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
        "frozen_metrics_sha256": sha256(frozen_metrics_path),
        "model_sha256": sha256(model_path),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(score_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CISE-P1 new Chameleon confirmation",
        "",
        f"- Verdict: **{metrics['verdict']}**",
        f"- AUROC: **{auc:.4f}** "
        f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
        f"- Average precision: {average_precision:.4f}",
        f"- Fixed-threshold real FPR: {real_fpr:.3%}",
        f"- Fixed-threshold fake TPR: {fake_tpr:.3%}",
        f"- Fixed-threshold balanced accuracy: "
        f"{balanced_accuracy:.4f}",
        "",
        "## Mandatory development reports",
        "",
        f"- GenImage Macro-AUROC: "
        f"{frozen['development']['genimage']['macro_auroc']:.4f}",
        f"- GenImage minimum generator AUROC: "
        f"{frozen['development']['genimage']['minimum_generator_auroc']:.4f}",
        f"- DDA Macro-AUROC: "
        f"{frozen['development']['dda']['macro_auroc']:.4f}",
        "",
        "The new Chameleon paths were selected after the score, feature "
        "projection, fusion, threshold, and gates were frozen.",
    ]
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P1 Chameleon: {metrics['verdict']}; "
        f"AUC={auc:.4f} [{ci[0]:.4f},{ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
