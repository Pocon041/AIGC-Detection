from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    protocol_from_json,
    set_deterministic,
    sha256,
)
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.vi_residual import (
    VariationalResidualModel,
    build_residual_map_store,
    train_variational_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and audit the frozen real-only VI-0 operator."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("vi0_protocol.json")
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/vi0_real_gate")
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def within(value: float, interval: list[float]) -> bool:
    return float(interval[0]) <= value <= float(interval[1])


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("VI-0 protocol is not locked")
    seed = int(protocol["seed"])
    set_deterministic(seed)
    parent = protocol["parent_predictor"]
    checkpoint_path = Path(str(parent["checkpoint"]))
    if sha256(checkpoint_path).lower() != str(
        parent["checkpoint_sha256"]
    ).lower():
        raise RuntimeError("V3 predictor checkpoint hash mismatch")
    split_path = Path(str(protocol["data"]["split_manifest"]))
    split_manifest = json.loads(
        split_path.read_text(encoding="utf-8")
    )
    data = protocol["data"]
    train_start = int(data["train_start"])
    train_count = 8 if args.smoke else int(data["train_count"])
    val_start = int(data["validation_start"])
    val_count = 8 if args.smoke else int(data["validation_count"])
    train_paths = [
        Path(path)
        for path in split_manifest[str(data["train_split"])][
            train_start:train_start + train_count
        ]
    ]
    validation_paths = [
        Path(path)
        for path in split_manifest[str(data["validation_split"])][
            val_start:val_start + val_count
        ]
    ]
    if set(train_paths) & set(validation_paths):
        raise RuntimeError("VI train and validation real paths overlap")
    wavelet = d0["wavelet"]
    representation = protocol["representation"]
    wavelet_config = CSDPatchConfig(
        resolution=int(representation["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, predictor_checkpoint = load_full_predictor(
        checkpoint_path, device
    )
    source_start = int(representation["stored_source_border"])
    prediction_margin = int(representation["v3_prediction_margin"])
    print("Building VI train residual maps from frozen V3...", flush=True)
    train = build_residual_map_store(
        train_paths,
        predictor,
        device,
        wavelet_config,
        source_start,
        prediction_margin,
        prediction_batch_size=8,
    )
    print(
        "Building VI validation residual maps from frozen V3...", flush=True
    )
    validation = build_residual_map_store(
        validation_paths,
        predictor,
        device,
        wavelet_config,
        source_start,
        prediction_margin,
        prediction_batch_size=8,
    )
    del predictor
    if train.subband_names != validation.subband_names:
        raise RuntimeError("VI train/validation subband order mismatch")
    expected_size = int(representation["resulting_map_size"])
    if train.contexts.shape[-2:] != (expected_size, expected_size):
        raise RuntimeError("Unexpected VI residual-map size")
    statistics = predictor_checkpoint["statistics"]
    model_config = protocol["model"]
    model = VariationalResidualModel(
        context_mean=statistics["context_mean"].numpy(),
        context_scale=statistics["context_scale"].numpy(),
        latent_channels=int(model_config["latent_channels"]),
        channels=int(model_config["channels"]),
        residual_blocks=int(model_config["residual_blocks_per_network"]),
        embedding_dimension=int(model_config["embedding_dimension"]),
        residual_clip=float(
            representation["posterior_residual_input_clip"]
        ),
        decoder_s_min=float(model_config["decoder_s_min"]),
    )
    loss_margin = int(model_config["loss_margin"])
    if model.posterior_reconstruction_radius != loss_margin:
        raise RuntimeError("Frozen VI loss margin is not receptive-field safe")
    training = protocol["training"]
    epochs = 2 if args.smoke else int(training["max_epochs"])
    history, validation_metrics = train_variational_model(
        model=model,
        train=train,
        validation=validation,
        quick_validation=validation.prefix(
            int(data["quick_validation_count"])
        ),
        device=device,
        crop_size=int(training["crop_size"]),
        crops_per_map=int(
            training["crops_per_image_subband_epoch"]
        ),
        loss_margin=loss_margin,
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        max_epochs=epochs,
        patience=int(training["early_stopping_patience"]),
        beta_max=float(training["beta_max"]),
        beta_warmup_epochs=int(training["beta_warmup_epochs"]),
        free_bits=float(
            training["free_bits_nats_per_latent_channel"]
        ),
        bootstrap_replicates=(
            200 if args.smoke else 5000
        ),
        seed=seed,
    )
    gate_config = protocol["real_only_gate"]
    residual_metrics = validation_metrics[
        "posterior_standardized_residual"
    ]
    phase = validation_metrics["phase_audit"]
    active_threshold = float(
        gate_config["active_latent_threshold_nats"]
    )
    active_channels = sum(
        float(value) > active_threshold
        for value in validation_metrics[
            "mean_kl_nats_by_latent_channel"
        ]
    )
    finite_values = [
        validation_metrics["prior_mean_reconstruction_nll"],
        validation_metrics["posterior_mean_reconstruction_nll"],
        validation_metrics["posterior_nll_improvement"],
        *validation_metrics["posterior_nll_improvement_ci95"],
        *validation_metrics["mean_kl_nats_by_latent_channel"],
        residual_metrics["mean"],
        residual_metrics["mean_squared"],
        residual_metrics["coverage_abs_le_1"],
        residual_metrics["coverage_abs_le_2"],
        phase["decoder_scale_modulo4_relative_range"],
        phase["decoder_mean_energy_modulo4_relative_range"],
    ]
    gate = {
        "posterior_nll_improvement_lower_ci_above_zero": (
            validation_metrics["posterior_nll_improvement_ci95"][0]
            > 0.0
        ),
        "minimum_active_latent_channels": (
            active_channels
            >= int(gate_config["minimum_active_latent_channels"])
        ),
        "posterior_residual_mean_squared_in_range": within(
            residual_metrics["mean_squared"],
            gate_config[
                "posterior_standardized_residual_mean_squared_range"
            ],
        ),
        "posterior_coverage_abs_le_1_in_range": within(
            residual_metrics["coverage_abs_le_1"],
            gate_config["posterior_coverage_abs_le_1_range"],
        ),
        "posterior_coverage_abs_le_2_in_range": within(
            residual_metrics["coverage_abs_le_2"],
            gate_config["posterior_coverage_abs_le_2_range"],
        ),
        "decoder_scale_phase_range_below_2pct": (
            phase["decoder_scale_modulo4_relative_range"]
            < float(
                gate_config[
                    "decoder_scale_modulo4_relative_range_below"
                ]
            )
        ),
        "decoder_mean_energy_phase_range_below_2pct": (
            phase["decoder_mean_energy_modulo4_relative_range"]
            < float(
                gate_config[
                    "decoder_mean_energy_modulo4_relative_range_below"
                ]
            )
        ),
        "all_values_finite": bool(np.all(np.isfinite(finite_values))),
    }
    gate["typicality_fit_authorized"] = all(gate.values())
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_output = args.output / "vi0_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_config": {
                "latent_channels": int(model_config["latent_channels"]),
                "channels": int(model_config["channels"]),
                "residual_blocks": int(
                    model_config["residual_blocks_per_network"]
                ),
                "embedding_dimension": int(
                    model_config["embedding_dimension"]
                ),
                "residual_clip": float(
                    representation["posterior_residual_input_clip"]
                ),
                "decoder_s_min": float(model_config["decoder_s_min"]),
                "loss_margin": loss_margin,
            },
            "context_statistics": {
                "context_mean": statistics["context_mean"],
                "context_scale": statistics["context_scale"],
            },
            "subband_names": train.subband_names,
            "protocol_sha256": sha256(args.protocol),
            "parent_predictor_sha256": sha256(checkpoint_path),
        },
        checkpoint_output,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "train_image_count": train.image_count,
        "validation_image_count": validation.image_count,
        "fake_images_read": 0,
        "train_path_start_index": train_start,
        "posterior_reconstruction_radius": (
            model.posterior_reconstruction_radius
        ),
        "history": history,
        "validation": validation_metrics,
        "active_latent_channels": active_channels,
        "gate": gate,
        "protocol_sha256": sha256(args.protocol),
        "split_manifest_sha256": sha256(split_path),
        "checkpoint_sha256": sha256(checkpoint_output),
        "smoke": args.smoke,
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# VI-0 real-only gate",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        f"- Train/validation real images: {train.image_count}/{validation.image_count}",
        "- Fake images read: **0**",
        (
            "- Typicality fit authorized: "
            f"**{'YES' if gate['typicality_fit_authorized'] else 'NO'}**"
        ),
        "",
        "## Posterior-use audit",
        "",
        (
            "- Prior/posterior-mean reconstruction NLL: "
            f"{validation_metrics['prior_mean_reconstruction_nll']:.6f} / "
            f"{validation_metrics['posterior_mean_reconstruction_nll']:.6f}"
        ),
        (
            "- Posterior improvement: "
            f"{validation_metrics['posterior_nll_improvement']:.6f}"
        ),
        (
            "- Improvement 95% CI: "
            f"[{validation_metrics['posterior_nll_improvement_ci95'][0]:.6f}, "
            f"{validation_metrics['posterior_nll_improvement_ci95'][1]:.6f}]"
        ),
        (
            "- Mean KL by latent channel: "
            + ", ".join(
                f"{value:.6f}"
                for value in validation_metrics[
                    "mean_kl_nats_by_latent_channel"
                ]
            )
        ),
        f"- Active latent channels: {active_channels}/{model.latent_channels}",
        "",
        "## Calibration and phase audit",
        "",
        f"- E[r^2]: {residual_metrics['mean_squared']:.6f}",
        (
            "- Coverage |r|<=1 / |r|<=2: "
            f"{residual_metrics['coverage_abs_le_1']:.4%} / "
            f"{residual_metrics['coverage_abs_le_2']:.4%}"
        ),
        (
            "- Decoder scale modulo-4 range: "
            f"{phase['decoder_scale_modulo4_relative_range']:.4%}"
        ),
        (
            "- Decoder mean-energy modulo-4 range: "
            f"{phase['decoder_mean_energy_modulo4_relative_range']:.4%}"
        ),
        "",
        "## Gate",
        "",
    ]
    report.extend(
        f"- {name}: `{value}`" for name, value in gate.items()
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
