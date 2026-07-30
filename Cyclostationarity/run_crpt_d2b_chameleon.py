from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.detailed_pivot import extract_detailed_pivot_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen D2b on new Chameleon holdout."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d2b_chameleon_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "outputs/crpt_d2b_chameleon/manifest.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2b_chameleon"),
    )
    return parser.parse_args()


def verify_inputs(
    protocol: dict[str, object],
    protocol_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("d2b_protocol", "d2b_protocol_sha256"),
        ("d2b_confirmation_metrics", "d2b_confirmation_metrics_sha256"),
        ("d2b_model", "d2b_model_sha256"),
        ("d2b_genimage_metrics", "d2b_genimage_metrics_sha256"),
        ("old_chameleon_manifest", "old_chameleon_manifest_sha256"),
        ("e0_chameleon_manifest", "e0_chameleon_manifest_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    confirmation = json.loads(
        Path(str(parent["d2b_confirmation_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    if not confirmation["confirmation"]["all_gates_passed"]:
        raise RuntimeError("D2b confirmation did not pass")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("Chameleon manifest and protocol differ")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("Chameleon manifest is not score-blind")
    return manifest


def record_paths(rows: list[dict[str, object]]) -> list[Path]:
    output: list[Path] = []
    for row in rows:
        path = Path(str(row["path"]))
        if sha256(path).lower() != str(row["sha256"]).lower():
            raise RuntimeError(f"Selected image changed: {path}")
        output.append(path)
    return output


def bootstrap_auc(
    real: np.ndarray,
    fake: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_index = rng.integers(0, len(real), size=len(real))
        fake_index = rng.integers(0, len(fake), size=len(fake))
        labels = np.concatenate(
            (
                np.zeros(len(real_index), dtype=np.int64),
                np.ones(len(fake_index), dtype=np.int64),
            )
        )
        output[replicate] = roc_auc_score(
            labels,
            np.concatenate((real[real_index], fake[fake_index])),
        )
    return np.quantile(output, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("D2b Chameleon protocol is not locked")
    manifest = verify_inputs(protocol, args.protocol, args.manifest)
    parent = protocol["parent"]
    d2b = protocol_from_json(Path(str(parent["d2b_protocol"])))
    d1 = protocol_from_json(Path(str(d2b["parent"]["d1_protocol"])))
    d0 = protocol_from_json(
        Path(str(d1["parent"]["d0_protocol"]))
    )
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(d1["preprocessing"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(d1["parent"]["checkpoint"])), device
    )
    with np.load(Path(str(parent["d2b_model"]))) as saved:
        feature_names = tuple(
            str(value) for value in saved["feature_names"].tolist()
        )
        scaler_mean = saved["scaler_mean"]
        scaler_scale = saved["scaler_scale"]
        coefficient = saved["coefficient"][0]
        intercept = float(saved["intercept"][0])

    pivot = d1["pivot"]

    def loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    frames: list[pd.DataFrame] = []
    for label, rows in (
        ("real", manifest["real_test"]),
        ("fake", manifest["fake_test"]),
    ):
        paths = record_paths(rows)
        print(
            f"Extracting frozen D2b Chameleon {label}: {len(paths)}",
            flush=True,
        )
        batch = extract_detailed_pivot_features(
            paths=paths,
            model=predictor,
            checkpoint=checkpoint,
            device=device,
            wavelet_config=wavelet_config,
            border=int(d1["preprocessing"]["excluded_border_pixels"]),
            residual_clip=float(pivot["residual_clip"]),
            spatial_stride=int(pivot["covariance_spatial_stride"]),
            lags=tuple(
                (int(lag[0]), int(lag[1]))
                for lag in pivot["spatial_lags"]
            ),
            epsilon=float(pivot["epsilon"]),
            luma_loader=loader,
        )
        if len(batch.paths) != len(paths):
            raise RuntimeError(
                f"Chameleon {label} accepted "
                f"{len(batch.paths)}/{len(paths)}"
            )
        if batch.feature_names != feature_names:
            raise RuntimeError("D2b feature order changed")
        standardized = (
            batch.features - scaler_mean[None, :]
        ) / scaler_scale[None, :]
        logit = standardized @ coefficient + intercept
        frame = pd.DataFrame(batch.features, columns=feature_names)
        frame.insert(0, "D2b_logit", logit)
        frame.insert(0, "label", label)
        frame.insert(0, "path", batch.paths)
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    real = scores[scores["label"] == "real"]["D2b_logit"].to_numpy()
    fake = scores[scores["label"] == "fake"]["D2b_logit"].to_numpy()
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    auc = float(
        roc_auc_score(labels, np.concatenate((real, fake)))
    )
    ap = float(
        average_precision_score(labels, np.concatenate((real, fake)))
    )
    ci = bootstrap_auc(
        real,
        fake,
        replicates=int(protocol["evaluation"]["bootstrap_replicates"]),
        seed=int(protocol["seed"]) + 9000,
    )
    gate_config = protocol["evaluation"]["gates"]
    gates = {
        "auroc": auc > float(gate_config["auroc_above"]),
        "auroc_ci": (
            ci[0] > float(gate_config["auroc_lower_ci_above"])
        ),
    }
    passed = all(gates.values())
    args.output.mkdir(parents=True, exist_ok=True)
    score_path = args.output / "scores.csv"
    scores.to_csv(score_path, index=False)
    metrics = {
        "model_refit": False,
        "feature_change": False,
        "threshold_reported": False,
        "real_count": len(real),
        "fake_count": len(fake),
        "auroc": auc,
        "auroc_ci95": ci,
        "average_precision": ap,
        "gates": gates,
        "all_gates_passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "model_sha256": sha256(Path(str(parent["d2b_model"]))),
        "scores_sha256": sha256(score_path),
        "claim_boundary": protocol["claim_boundary"],
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# Frozen CRPT D2b Chameleon transfer",
        "",
        f"- Verdict: **{metrics['verdict']}**",
        (
            f"- AUROC: **{auc:.4f}** "
            f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        f"- Average precision: {ap:.4f}",
        "- Model/feature change: no",
        "- Fixed threshold: not authorized",
    ]
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CRPT D2b Chameleon: {metrics['verdict']}; "
        f"AUC={auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
