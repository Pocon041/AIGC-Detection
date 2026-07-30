from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.detailed_pivot import (
    DetailedPivotBatch,
    extract_detailed_pivot_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Report the failed D2 detailed candidate on mandatory "
            "GenImage generators without changing its model."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "outputs/crpt_d2_detailed_dev/detailed_linear_model.npz"
        ),
    )
    parser.add_argument(
        "--development-metrics",
        type=Path,
        default=Path(
            "outputs/crpt_d2_detailed_dev/metrics.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2_detailed_genimage"),
    )
    return parser.parse_args()


def extract_group(
    name: str,
    paths: list[Path],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    protocol: dict[str, object],
) -> DetailedPivotBatch:
    pivot = protocol["pivot"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting detailed GenImage {name}: {len(paths)}", flush=True)
    batch = extract_detailed_pivot_features(
        paths=paths,
        model=model,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(protocol["preprocessing"]["excluded_border_pixels"]),
        residual_clip=float(pivot["residual_clip"]),
        spatial_stride=int(pivot["covariance_spatial_stride"]),
        lags=tuple(
            (int(lag[0]), int(lag[1]))
            for lag in pivot["spatial_lags"]
        ),
        epsilon=float(pivot["epsilon"]),
        luma_loader=q75_loader,
    )
    if len(batch.paths) != len(paths):
        raise RuntimeError(
            f"{name} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    development = json.loads(
        args.development_metrics.read_text(encoding="utf-8")
    )
    if development["model_sha256"] != sha256(args.model):
        raise RuntimeError("D2 model changed after development audit")
    if development["candidate_gate"]["passed"]:
        raise RuntimeError(
            "This diagnostic script is scoped to the failed D2 candidate"
        )
    parent = protocol["parent"]
    manifest = json.loads(
        Path(str(parent["genimage_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(protocol["preprocessing"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    with np.load(args.model) as saved:
        feature_names = tuple(
            str(value) for value in saved["feature_names"].tolist()
        )
        scaler_mean = saved["scaler_mean"]
        scaler_scale = saved["scaler_scale"]
        coefficient = saved["coefficient"][0]
        intercept = float(saved["intercept"][0])

    groups = {
        "real": [
            Path(str(path))
            for path in manifest["validation"]["real"]
        ]
    }
    groups.update(
        {
            generator: [
                Path(str(path))
                for path in manifest["validation"]["fake"][generator]
            ]
            for generator in protocol["genimage_mandatory_report"][
                "generators"
            ]
        }
    )
    frames: list[pd.DataFrame] = []
    for generator, paths in groups.items():
        batch = extract_group(
            generator,
            paths,
            predictor,
            checkpoint,
            device,
            wavelet_config,
            protocol,
        )
        if batch.feature_names != feature_names:
            raise RuntimeError("D2 detailed feature order changed")
        standardized = (
            batch.features - scaler_mean[None, :]
        ) / scaler_scale[None, :]
        logit = standardized @ coefficient + intercept
        frame = pd.DataFrame(
            {
                "path": batch.paths,
                "label": (
                    "real" if generator == "real" else "fake"
                ),
                "generator": generator,
                "D2_detailed_logit": logit,
            }
        )
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    real = scores[scores["label"] == "real"][
        "D2_detailed_logit"
    ].to_numpy()
    by_generator = {
        generator: global_v2.auc(
            real,
            frame["D2_detailed_logit"].to_numpy(),
        )
        for generator, frame in scores[
            scores["label"] == "fake"
        ].groupby("generator")
    }
    labels = (scores["label"] == "fake").to_numpy(dtype=np.int64)
    pooled = float(
        roc_auc_score(labels, scores["D2_detailed_logit"])
    )
    metrics = {
        "role": "mandatory GenImage diagnostic for failed D2 candidate",
        "candidate_gate_passed": False,
        "model_changed": False,
        "threshold_reported": False,
        "reason_no_threshold": (
            "The D2 candidate failed its development gate and has no "
            "authorized real-only fixed-threshold stage."
        ),
        "real_count": len(real),
        "fake_count_per_generator": {
            generator: len(frame)
            for generator, frame in scores[
                scores["label"] == "fake"
            ].groupby("generator")
        },
        "by_generator_auroc": by_generator,
        "macro_auroc": float(np.mean(list(by_generator.values()))),
        "minimum_generator_auroc": float(
            np.min(list(by_generator.values()))
        ),
        "pooled_auroc": pooled,
        "protocol_sha256": sha256(args.protocol),
        "development_metrics_sha256": sha256(
            args.development_metrics
        ),
        "model_sha256": sha256(args.model),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    score_path = args.output / "scores.csv"
    scores.to_csv(score_path, index=False)
    metrics["scores_sha256"] = sha256(score_path)
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# Failed D2 candidate: mandatory GenImage diagnostic",
        "",
        f"- Macro-AUROC: **{metrics['macro_auroc']:.4f}**",
        (
            "- Minimum generator AUROC: "
            f"{metrics['minimum_generator_auroc']:.4f}"
        ),
        "- Fixed threshold: not authorized",
        "",
    ]
    report.extend(
        f"- {generator}: {value:.4f}"
        for generator, value in by_generator.items()
    )
    report.extend(
        [
            "",
            (
                "The D2 candidate failed its DDA development gate. "
                "These GenImage values are diagnostic and do not "
                "rescue or authorize the candidate."
            ),
        ]
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        "Failed D2 candidate GenImage: "
        f"Macro-AUC={metrics['macro_auroc']:.4f}; "
        f"minimum={metrics['minimum_generator_auroc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
