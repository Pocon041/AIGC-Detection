from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, set_deterministic, sha256
from cyclo_pilot.csd_full_v3 import (
    FullSpatialPredictor,
    build_full_map_store,
    fit_scalar_statistics,
    train_full_mean,
    train_full_scale,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the real-only, artifact-controlled CSD V3 pilot."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("csd_full_v3_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("outputs/csd_d0_real_gate/split_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_full_v3_real"),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use 8/4 images and one epoch for implementation validation.",
    )
    return parser.parse_args()


def write_report(metrics: dict[str, object], output: Path) -> None:
    mean = metrics["mean_stage"]
    scale = metrics["scale_stage"]
    lines = [
        "# CSD full-map V3 real-only report",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{metrics['device']}`",
        f"- Train/validation images: {metrics['train_image_count']}/{metrics['validation_image_count']}",
        "- Fake images read: **0**",
        "",
        "## Conditional mean",
        "",
        f"- Relative MSE gain: {mean['relative_mse_gain']:.4%}",
        f"- Component correlation: {mean['component_correlation']:.6g}",
        (
            "- Predicted/target component RMS: "
            f"{mean['predicted_to_target_component_rms']:.4%}"
        ),
        (
            "- MSE gain 95% CI: "
            f"[{mean['mse_gain_ci95'][0]:.8g}, "
            f"{mean['mse_gain_ci95'][1]:.8g}]"
        ),
        "",
        "## Frozen-mean conditional scale",
        "",
        f"- NLL delta: {scale['nll_delta']:.6g}",
        (
            "- NLL delta 95% CI: "
            f"[{scale['nll_delta_ci95'][0]:.6g}, "
            f"{scale['nll_delta_ci95'][1]:.6g}]"
        ),
        f"- E[r]: {scale['residual']['mean']:.6g}",
        f"- E[r²]: {scale['residual']['mean_squared']:.6g}",
        "",
        "## Patch-phase artifact audit",
        "",
        (
            "- Predicted-scale modulo-4 relative range: "
            f"{scale['phase_audit']['scale_phase_relative_range']:.4%}"
        ),
        (
            "- Relative-MSE-gain phase range: "
            f"{scale['phase_audit']['relative_mse_gain_phase_range']:.4%}"
        ),
        (
            "- Artifact gate (<2%): "
            f"`{scale['gate']['scale_phase_relative_range_below_2pct']}`"
        ),
    ]
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked") and not args.smoke:
        raise RuntimeError("V3 protocol is not locked")
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    train_count = (
        8 if args.smoke else int(protocol["data"]["pred_train_prefix_count"])
    )
    validation_count = (
        4 if args.smoke else int(protocol["data"]["pred_validation_count"])
    )
    train_paths = [
        Path(path) for path in manifest["pred_train"][:train_count]
    ]
    validation_paths = [
        Path(path)
        for path in manifest["pred_validation"][:validation_count]
    ]
    seed = int(protocol["seed"])
    set_deterministic(seed)
    representation = protocol["representation"]
    model_config = protocol["model"]
    mean_config = protocol["mean_training"]
    scale_config = protocol["scale_training"]
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(representation["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        border=int(representation["evaluation_border"]),
        norm=bool(wavelet["normalization"]),
    )
    source_start = int(representation["stored_source_border"])
    loss_margin = int(mean_config["loss_margin"])
    if source_start + loss_margin != int(
        representation["evaluation_border"]
    ):
        raise RuntimeError("Stored source border and loss margin misalign")

    print("Building compact real-only full-map train store...", flush=True)
    train = build_full_map_store(
        train_paths, wavelet_config, source_start
    )
    print("Building compact real-only full-map validation store...", flush=True)
    validation = build_full_map_store(
        validation_paths, wavelet_config, source_start
    )
    quick_validation = validation.prefix(
        validation.image_count if args.smoke else 8
    )
    (
        context_mean,
        context_scale,
        target_mean,
        target_scale,
    ) = fit_scalar_statistics(
        train,
        loss_margin,
        float(model_config["s_min"]),
    )
    model = FullSpatialPredictor(
        context_mean=context_mean,
        context_scale=context_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        channels=int(model_config["channels"]),
        residual_blocks=int(model_config["residual_blocks"]),
        embedding_dimension=int(model_config["embedding_dimension"]),
        s_min=float(model_config["s_min"]),
    )
    if model.receptive_radius != loss_margin:
        raise RuntimeError(
            f"Receptive radius {model.receptive_radius} != margin {loss_margin}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean_epochs = 1 if args.smoke else int(mean_config["max_epochs"])
    mean_history, mean_metrics = train_full_mean(
        model=model,
        train=train,
        validation=validation,
        quick_validation=quick_validation,
        device=device,
        crop_size=int(mean_config["train_crop_size"]),
        crops_per_map=int(
            mean_config["crops_per_image_subband_epoch"]
        ),
        loss_margin=loss_margin,
        batch_size=int(mean_config["batch_size"]),
        learning_rate=float(mean_config["learning_rate"]),
        weight_decay=float(mean_config["weight_decay"]),
        max_epochs=mean_epochs,
        patience=int(mean_config["early_stopping_patience"]),
        bootstrap_replicates=(
            100 if args.smoke else int(protocol["evaluation"]["bootstrap_replicates"])
        ),
        seed=seed,
    )
    if not args.smoke and not mean_metrics["gate"][
        "mean_gain_lower_ci_above_zero"
    ]:
        raise RuntimeError(
            "V3 real-only mean gate failed; scale stage is not authorized"
        )
    scale_epochs = 1 if args.smoke else int(scale_config["max_epochs"])
    scale_history, scale_metrics = train_full_scale(
        model=model,
        train=train,
        validation=validation,
        quick_validation=quick_validation,
        device=device,
        crop_size=int(mean_config["train_crop_size"]),
        crops_per_map=int(
            mean_config["crops_per_image_subband_epoch"]
        ),
        loss_margin=loss_margin,
        batch_size=int(scale_config["batch_size"]),
        learning_rate=float(scale_config["learning_rate"]),
        weight_decay=float(scale_config["weight_decay"]),
        max_epochs=scale_epochs,
        patience=int(scale_config["early_stopping_patience"]),
        bootstrap_replicates=(
            100 if args.smoke else int(protocol["evaluation"]["bootstrap_replicates"])
        ),
        seed=seed + 1,
    )
    metrics = {
        "device": str(device),
        "runtime_seconds": time.perf_counter() - started,
        "train_image_count": train.image_count,
        "validation_image_count": validation.image_count,
        "fake_images_read": 0,
        "receptive_radius": model.receptive_radius,
        "mean_history": mean_history,
        "scale_history": scale_history,
        "mean_stage": mean_metrics,
        "scale_stage": scale_metrics,
        "protocol_sha256": sha256(args.protocol),
        "split_manifest_sha256": sha256(args.split_manifest),
        "smoke": args.smoke,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_config": {
                "channels": int(model_config["channels"]),
                "residual_blocks": int(model_config["residual_blocks"]),
                "embedding_dimension": int(
                    model_config["embedding_dimension"]
                ),
                "s_min": float(model_config["s_min"]),
            },
            "statistics": {
                "context_mean": torch.from_numpy(context_mean),
                "context_scale": torch.from_numpy(context_scale),
                "target_mean": torch.from_numpy(target_mean),
                "target_scale": torch.from_numpy(target_scale),
            },
            "subband_names": train.subband_names,
            "source_start": source_start,
            "evaluation_border": int(
                representation["evaluation_border"]
            ),
            "protocol_sha256": metrics["protocol_sha256"],
        },
        args.output / "full_map_predictor_checkpoint.pt",
    )
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    print(
        json.dumps(
            {
                "mean_gate": mean_metrics["gate"],
                "scale_gate": scale_metrics["gate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
