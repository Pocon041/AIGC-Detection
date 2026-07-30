from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    build_sample_batch,
    fit_unconditional,
    protocol_from_json,
    set_deterministic,
    sha256,
)
from cyclo_pilot.csd_mean_v2 import (
    MeanV2Config,
    SpatialMeanPredictor,
    fit_context_normalization,
    train_spatial_mean,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the real-only spatial conditional-mean V2 pilot."
    )
    parser.add_argument(
        "--d0-protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--v2-protocol",
        type=Path,
        default=Path("csd_mean_v2_protocol.json"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("outputs/csd_d0_real_gate/split_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_mean_v2_real"),
    )
    return parser.parse_args()


def write_report(metrics: dict[str, object], output: Path) -> None:
    gate = metrics["gate"]
    lines = [
        "# CSD spatial conditional-mean V2 real-only pilot",
        "",
        f"- Device: `{metrics['device']}`",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Best epoch: {metrics['best_epoch']}",
        "- Fake images read: **0**",
        "",
        "## Conditional-mean result",
        "",
        f"- Unconditional MSE: {metrics['unconditional_mse']:.8g}",
        f"- Conditional MSE: {metrics['conditional_mse']:.8g}",
        f"- Absolute MSE gain: {metrics['absolute_mse_gain']:.8g}",
        f"- Relative MSE gain / R²: {metrics['relative_mse_gain']:.4%}",
        (
            "- Paired image-bootstrap gain 95% CI: "
            f"[{metrics['mse_gain_ci95'][0]:.8g}, "
            f"{metrics['mse_gain_ci95'][1]:.8g}]"
        ),
        f"- Signed component correlation: {metrics['component_correlation']:.6g}",
        (
            "- Predicted/target conditional-component RMS: "
            f"{metrics['predicted_to_target_component_rms']:.4%}"
        ),
        "",
        "## Real-only gate",
        "",
        (
            "- Mean MSE gain > 0: "
            f"`{gate['mean_mse_gain_above_zero']}`"
        ),
        (
            "- MSE gain lower CI > 0: "
            f"`{gate['mse_gain_lower_ci_above_zero']}`"
        ),
        "",
        "## Interpretation",
        "",
    ]
    if gate["mse_gain_lower_ci_above_zero"]:
        lines.append(
            "The spatially aligned MSE predictor establishes a reproducible "
            "non-zero lowpass-to-signed-high-frequency conditional-mean "
            "component on held-out real images. Scale-head training is "
            "authorized as a separate second stage."
        )
    else:
        lines.append(
            "The spatially aligned MSE predictor did not establish a robust "
            "signed conditional-mean gain. Do not force a sharp mean image; "
            "the remaining dependence may be primarily conditional scale or "
            "may require additional phase-bearing context."
        )
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    d0 = protocol_from_json(args.d0_protocol)
    v2 = protocol_from_json(args.v2_protocol)
    if not v2.get("locked"):
        raise RuntimeError("V2 pilot protocol is not locked")
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    allowed = {"pred_train", "pred_validation"}
    used_keys = set(v2["data"]["manifest_keys"])
    if used_keys != allowed:
        raise RuntimeError("V2 real-only pilot may use only predictor splits")
    train_paths = [Path(path) for path in manifest["pred_train"]]
    validation_paths = [
        Path(path) for path in manifest["pred_validation"]
    ]
    args.output.mkdir(parents=True, exist_ok=True)

    seed = int(v2["seed"])
    set_deterministic(seed)
    d0_data = d0["data"]
    patch = d0["patch"]
    wavelet = d0["wavelet"]
    config = CSDPatchConfig(
        resolution=int(d0_data["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        border=int(wavelet["excluded_border_pixels"]),
        patch_size=int(patch["high_size"]),
        context_size=int(v2["patch"]["low_context_size"]),
        stride=int(patch["stride"]),
        max_positions=int(v2["patch"]["max_positions_per_image_subband"]),
        norm=bool(wavelet["normalization"]),
    )
    model_config = MeanV2Config(
        channels=int(v2["model"]["channels"]),
        residual_blocks=int(v2["model"]["residual_blocks"]),
        embedding_dimension=int(v2["model"]["embedding_dimension"]),
        batch_size=int(v2["training"]["batch_size"]),
        learning_rate=float(v2["training"]["learning_rate"]),
        weight_decay=float(v2["training"]["weight_decay"]),
        max_epochs=int(v2["training"]["max_epochs"]),
        patience=int(v2["training"]["early_stopping_patience"]),
    )

    print("Extracting real-only predictor training samples...")
    train = build_sample_batch(train_paths, config)
    print("Extracting real-only predictor validation samples...")
    validation = build_sample_batch(validation_paths, config)
    unconditional_mean, unconditional_scale = fit_unconditional(
        train,
        config.subband_count,
        config.dimension,
        float(d0["predictor"]["s_min"]),
    )
    context_mean, context_scale = fit_context_normalization(
        train, config.subband_count
    )
    model = SpatialMeanPredictor(
        context_mean=context_mean,
        context_scale=context_scale,
        target_mean=unconditional_mean,
        target_scale=unconditional_scale,
        context_size=config.context_size,
        patch_size=config.patch_size,
        channels=model_config.channels,
        residual_blocks=model_config.residual_blocks,
        embedding_dimension=model_config.embedding_dimension,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, history, metrics = train_spatial_mean(
        train=train,
        validation=validation,
        model=model,
        device=device,
        config=model_config,
        unconditional_mean=unconditional_mean,
        unconditional_scale=unconditional_scale,
        bootstrap_replicates=int(v2["evaluation"]["bootstrap_replicates"]),
        seed=seed,
    )
    best_epoch = int(
        min(history, key=lambda row: row["validation_normalized_mse"])[
            "epoch"
        ]
    )
    metrics.update(
        {
            "device": str(device),
            "runtime_seconds": time.perf_counter() - started,
            "best_epoch": best_epoch,
            "train_image_count": len(train.image_paths),
            "validation_image_count": len(validation.image_paths),
            "train_sample_count": len(train.targets),
            "validation_sample_count": len(validation.targets),
            "subband_names": list(train.subband_names),
            "history": history,
            "d0_protocol_sha256": sha256(args.d0_protocol),
            "v2_protocol_sha256": sha256(args.v2_protocol),
            "split_manifest_sha256": sha256(args.split_manifest),
            "fake_images_read": 0,
        }
    )
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "model_config": {
            "context_size": config.context_size,
            "patch_size": config.patch_size,
            "channels": model_config.channels,
            "residual_blocks": model_config.residual_blocks,
            "embedding_dimension": model_config.embedding_dimension,
        },
        "context_mean": torch.from_numpy(context_mean),
        "context_scale": torch.from_numpy(context_scale),
        "unconditional_mean": torch.from_numpy(unconditional_mean),
        "unconditional_scale": torch.from_numpy(unconditional_scale),
        "patch_config": config.__dict__,
        "subband_names": train.subband_names,
        "v2_protocol_sha256": metrics["v2_protocol_sha256"],
    }
    torch.save(checkpoint, args.output / "spatial_mean_checkpoint.pt")
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    print(json.dumps(metrics["gate"], ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
