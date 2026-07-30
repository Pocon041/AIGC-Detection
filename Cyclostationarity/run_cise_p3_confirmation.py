from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral import (
    ConditionalSpectralMLP,
    conditional_residual_feature_names,
    conditional_residual_features,
    conditional_spectral_tokens,
)
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.innovation_spectrum import (
    extract_innovation_spectrum_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confirm frozen CISE-P3 on untouched Chameleon."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cise_p3_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "outputs/cise_p3_confirmation/chameleon_manifest.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p3_confirmation"),
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p3_protocol", "p3_protocol_sha256"),
        (
            "p3_development_metrics",
            "p3_development_metrics_sha256",
        ),
        (
            "p3_conditional_predictor",
            "p3_conditional_predictor_sha256",
        ),
        ("p3_projection", "p3_projection_sha256"),
        ("p1_protocol", "p1_protocol_sha256"),
        ("p1_metrics", "p1_metrics_sha256"),
        ("p1_model", "p1_model_sha256"),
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


def _token_one(
    item: tuple[str, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return conditional_spectral_tokens(luma)


def predict(
    model: ConditionalSpectralMLP,
    context: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(context), 65536):
            values = torch.from_numpy(
                context[start : start + 65536].astype(np.float32)
            ).to(device)
            output.append(model(values).cpu().numpy().astype(np.float64))
    return np.concatenate(output)


def extract_conditional_features(
    paths: list[str],
    resolution: int,
    workers: int,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    rows = []
    chunk_size = 32
    for start in range(0, len(paths), chunk_size):
        stop = min(start + chunk_size, len(paths))
        items = [(path, resolution) for path in paths[start:stop]]
        with ThreadPoolExecutor(
            max_workers=max(1, workers)
        ) as executor:
            tokens = list(executor.map(_token_one, items))
        lengths = [len(item[0]) for item in tokens]
        context = np.concatenate([item[0] for item in tokens])
        target = np.concatenate([item[1] for item in tokens])
        context_z = np.clip(
            (
                context - transforms["context_center"][None, :]
            )
            / transforms["context_scale"][None, :],
            -8,
            8,
        )
        target_z = (
            target - transforms["target_center"][None, :]
        ) / transforms["target_scale"][None, :]
        raw_residual = target_z - predict(model, context_z, device)
        residual = (
            raw_residual - transforms["residual_center"][None, :]
        ) / transforms["residual_scale"][None, :]
        offset = 0
        for token, length in zip(tokens, lengths, strict=True):
            rows.append(
                conditional_residual_features(
                    residual[offset : offset + length], token[2]
                )
            )
            offset += length
        if stop % 128 == 0 or stop == len(paths):
            print(
                f"  conditional P3: {stop}/{len(paths)} images",
                flush=True,
            )
    return np.stack(rows)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P3 confirmation protocol is not locked")
    verify_parent(protocol)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Manifest and confirmation protocol differ")
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("Confirmation selection was not score-blind")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("Manifest was not selected before scoring")
    parent = protocol["parent"]
    development = json.loads(
        Path(str(parent["p3_development_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    if not development[
        "authorized_to_create_new_chameleon_confirmation"
    ]:
        raise RuntimeError("P3 development did not pass")

    rows = [
        {"path": str(row["path"]), "label": "real"}
        for row in manifest["real_test"]
    ]
    rows.extend(
        {"path": str(row["path"]), "label": "fake"}
        for row in manifest["fake_test"]
    )
    metadata = pd.DataFrame(rows)
    paths = metadata["path"].astype(str).tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor_payload = torch.load(
        Path(str(parent["p3_conditional_predictor"])),
        map_location=device,
        weights_only=False,
    )
    conditional_model = ConditionalSpectralMLP().to(device)
    conditional_model.load_state_dict(predictor_payload["state_dict"])
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in predictor_payload["transforms"].items()
    }
    conditional_features = extract_conditional_features(
        paths,
        resolution=256,
        workers=args.workers,
        model=conditional_model,
        transforms=transforms,
        device=device,
    )
    with np.load(Path(str(parent["p3_projection"]))) as projection:
        feature_names = [
            str(value) for value in projection["feature_names"].tolist()
        ]
        if tuple(feature_names) != (
            conditional_residual_feature_names()
        ):
            raise RuntimeError("P3 conditional feature order changed")
        z = np.clip(
            (
                conditional_features - projection["center"][None, :]
            )
            / projection["scale"][None, :],
            -8,
            8,
        )
        conditional_score = (
            z @ projection["weight"]
            - float(projection["score_center"])
        ) / float(projection["score_scale"])
        threshold = float(projection["fixed_threshold"])
    expected_threshold = float(
        protocol["evaluation"]["fixed_threshold"]
    )
    if not np.isclose(threshold, expected_threshold, atol=1e-12):
        raise RuntimeError("P3 confirmation threshold changed")

    p1_protocol = protocol_from_json(
        Path(str(parent["p1_protocol"]))
    )
    p0_protocol = protocol_from_json(
        Path(str(p1_protocol["parent"]["p0_protocol"]))
    )
    d1_protocol = protocol_from_json(
        Path(str(p0_protocol["parent"]["crpt_d1_protocol"]))
    )
    d0_protocol = protocol_from_json(
        Path(str(d1_protocol["parent"]["d0_protocol"]))
    )
    wavelet = d0_protocol["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(
            d1_protocol["preprocessing"]["input_resolution"]
        ),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    full_predictor, checkpoint = load_full_predictor(
        Path(str(d1_protocol["parent"]["checkpoint"])), device
    )

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    p1_batch = extract_innovation_spectrum_features(
        paths=[Path(path) for path in paths],
        model=full_predictor,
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
    if p1_batch.paths != paths:
        raise RuntimeError("P1 tail extraction order changed")
    with np.load(Path(str(parent["p1_model"]))) as p1_model:
        p1_feature_names = [
            str(value) for value in p1_model["feature_names"].tolist()
        ]
        if tuple(p1_feature_names) != p1_batch.feature_names:
            raise RuntimeError("P1 feature order changed")
        tail_index = p1_feature_names.index(
            "spectrum_tail_minus_mid"
        )
        tail_raw = -p1_batch.features[:, tail_index]
        tail_score = (
            tail_raw - float(p1_model["tail_center"])
        ) / float(p1_model["tail_scale"])
    score = (
        np.logaddexp(conditional_score, tail_score) - math.log(2.0)
    )
    scores = metadata.copy()
    scores["S_condlocal"] = conditional_score
    scores["S_tail"] = tail_score
    scores["S_P3"] = score
    scores["spectrum_tail_minus_mid"] = p1_batch.features[
        :, tail_index
    ]
    scores = pd.concat(
        [
            scores,
            pd.DataFrame(
                conditional_features, columns=feature_names
            ),
        ],
        axis=1,
    )

    real = scores[scores["label"] == "real"]["S_P3"].to_numpy()
    fake = scores[scores["label"] == "fake"]["S_P3"].to_numpy()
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

    def branch_auc(column: str) -> float:
        return global_v2.auc(
            scores[scores["label"] == "real"][column].to_numpy(),
            scores[scores["label"] == "fake"][column].to_numpy(),
        )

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
        "branch_auroc": {
            "S_condlocal": branch_auc("S_condlocal"),
            "S_tail": branch_auc("S_tail"),
            "S_P3": auc,
        },
        "gates": gates,
        "mandatory_development_reports": development["development"],
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(score_path),
        "p3_predictor_sha256": sha256(
            Path(str(parent["p3_conditional_predictor"]))
        ),
        "p3_projection_sha256": sha256(
            Path(str(parent["p3_projection"]))
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CISE-P3 independent Chameleon confirmation",
        "",
        f"- Verdict: **{metrics['verdict']}**",
        f"- AUROC: **{auc:.4f}** "
        f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
        f"- Conditional branch AUROC: "
        f"{metrics['branch_auroc']['S_condlocal']:.4f}",
        f"- Tail branch AUROC: "
        f"{metrics['branch_auroc']['S_tail']:.4f}",
        f"- Average precision: {average_precision:.4f}",
        f"- Fixed-threshold real FPR: {real_fpr:.3%}",
        f"- Fixed-threshold fake TPR: {fake_tpr:.3%}",
        f"- Fixed-threshold balanced accuracy: "
        f"{balanced_accuracy:.4f}",
        "",
        f"- Mandatory GenImage Macro-AUROC: "
        f"{development['development']['genimage']['macro_auroc']:.4f}",
        f"- Mandatory DDA Macro-AUROC: "
        f"{development['development']['dda']['macro_auroc']:.4f}",
        "",
        "All images were selected after the complete P3 predictor, "
        "projection, fusion, threshold, and gates were frozen.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P3 confirmation: {metrics['verdict']}; "
        f"AUC={auc:.4f} [{ci[0]:.4f},{ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
