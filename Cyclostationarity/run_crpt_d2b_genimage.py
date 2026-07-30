from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
        description="Run frozen D2b on mandatory GenImage validation."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d2b_protocol.json"),
    )
    parser.add_argument(
        "--confirmation",
        type=Path,
        default=Path("outputs/crpt_d2b"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2b_genimage"),
    )
    return parser.parse_args()


def extract_group(
    name: str,
    paths: list[Path],
    predictor: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    d1_protocol: dict[str, object],
) -> DetailedPivotBatch:
    pivot = d1_protocol["pivot"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting D2b GenImage {name}: {len(paths)}", flush=True)
    batch = extract_detailed_pivot_features(
        paths=paths,
        model=predictor,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(
            d1_protocol["preprocessing"]["excluded_border_pixels"]
        ),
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
    if not protocol.get("locked"):
        raise RuntimeError("CRPT D2b protocol is not locked")
    confirmation_metrics_path = args.confirmation / "metrics.json"
    model_path = args.confirmation / "d2b_model.npz"
    confirmation = json.loads(
        confirmation_metrics_path.read_text(encoding="utf-8")
    )
    if confirmation["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("D2b confirmation and protocol differ")
    if confirmation["model_sha256"] != sha256(model_path):
        raise RuntimeError("D2b model changed after confirmation")
    if not confirmation["confirmation"]["all_gates_passed"]:
        raise RuntimeError("D2b confirmation did not pass")

    d1_protocol = protocol_from_json(
        Path(str(protocol["parent"]["d1_protocol"]))
    )
    parent = d1_protocol["parent"]
    genimage_manifest = json.loads(
        Path(str(parent["genimage_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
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
        Path(str(parent["checkpoint"])), device
    )
    with np.load(model_path) as saved:
        feature_names = tuple(
            str(value) for value in saved["feature_names"].tolist()
        )
        scaler_mean = saved["scaler_mean"]
        scaler_scale = saved["scaler_scale"]
        coefficient = saved["coefficient"][0]
        intercept = float(saved["intercept"][0])

    generators = d1_protocol["genimage_mandatory_report"][
        "generators"
    ]
    groups = {
        "real": [
            Path(str(path))
            for path in genimage_manifest["validation"]["real"]
        ],
        **{
            generator: [
                Path(str(path))
                for path in genimage_manifest["validation"]["fake"][
                    generator
                ]
            ]
            for generator in generators
        },
    }
    frames: list[pd.DataFrame] = []
    for generator, paths in groups.items():
        batch = extract_group(
            str(generator),
            paths,
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
        )
        if batch.feature_names != feature_names:
            raise RuntimeError("D2b feature order changed")
        standardized = (
            batch.features - scaler_mean[None, :]
        ) / scaler_scale[None, :]
        logit = standardized @ coefficient + intercept
        frame = pd.DataFrame(batch.features, columns=feature_names)
        frame.insert(0, "D2b_logit", logit)
        frame.insert(0, "generator", generator)
        frame.insert(
            0,
            "label",
            "real" if generator == "real" else "fake",
        )
        frame.insert(0, "path", batch.paths)
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    real_scores = scores[scores["label"] == "real"][
        "D2b_logit"
    ].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real_scores, fake["D2b_logit"].to_numpy()
        )
        for generator, fake in scores[
            scores["label"] == "fake"
        ].groupby("generator")
    }
    macro = float(np.mean(list(by_generator.values())))
    minimum = float(np.min(list(by_generator.values())))
    old_d2 = json.loads(
        Path(
            str(protocol["parent"]["d2_genimage_metrics"])
        ).read_text(encoding="utf-8")
    )
    metrics = {
        "role": "mandatory GenImage development report",
        "independent_confirmation": False,
        "model_changed_after_DDA_confirmation": False,
        "fixed_threshold_authorized": False,
        "by_generator_auroc": by_generator,
        "macro_auroc": macro,
        "minimum_generator_auroc": minimum,
        "old_D2_macro_auroc": float(old_d2["macro_auroc"]),
        "old_D2_minimum_generator_auroc": float(
            old_d2["minimum_generator_auroc"]
        ),
        "D2b_minus_D2_macro": macro
        - float(old_d2["macro_auroc"]),
        "protocol_sha256": sha256(args.protocol),
        "confirmation_metrics_sha256": sha256(
            confirmation_metrics_path
        ),
        "model_sha256": sha256(model_path),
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
        "# CRPT D2b mandatory GenImage report",
        "",
        f"- Macro-AUROC: **{macro:.4f}**",
        f"- Minimum generator AUROC: **{minimum:.4f}**",
        (
            f"- D2b minus D2 Macro-AUROC: "
            f"{metrics['D2b_minus_D2_macro']:+.4f}"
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
                "GenImage is a required development diagnostic, not an "
                "independent confirmation."
            ),
        ]
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CRPT D2b GenImage: Macro-AUC={macro:.4f}; "
        f"minimum={minimum:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
