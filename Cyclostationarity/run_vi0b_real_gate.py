from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cyclo_pilot.csd import (
    CSDPatchConfig,
    protocol_from_json,
    set_deterministic,
    sha256,
)
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.data import image_files
from cyclo_pilot.vi_residual import (
    VariationalResidualModel,
    build_residual_map_store,
    evaluate_predictive_distributions,
    train_variational_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and audit the corrected VI-0b real-only operator."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("vi0b_protocol.json")
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/vi0b_real_gate")
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def select_final_gate_paths(
    protocol: dict[str, object],
    split_manifest: dict[str, list[str]],
) -> list[str]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    source = root / str(data["final_gate_source"])
    resolution = int(protocol["representation"]["input_resolution"])
    excluded = {
        str(Path(path).resolve()).lower()
        for rows in split_manifest.values()
        for path in rows
    }
    candidates: list[Path] = []
    for path in image_files(source):
        if str(path.resolve()).lower() in excluded:
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                candidates.append(path)
        except OSError:
            continue
    random.Random(int(protocol["seed"]) + 70000).shuffle(candidates)
    count = int(data["final_gate_count"])
    if len(candidates) < count:
        raise ValueError(
            f"Need {count} untouched final-gate reals, found "
            f"{len(candidates)}"
        )
    selected = [str(path) for path in candidates[:count]]
    if {
        str(Path(path).resolve()).lower() for path in selected
    } & excluded:
        raise RuntimeError("VI-0b final gate overlaps frozen splits")
    return selected


def within(value: float, interval: list[float]) -> bool:
    return float(interval[0]) <= value <= float(interval[1])


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("VI-0b protocol is not locked")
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
    development_count = (
        8 if args.smoke else int(data["development_count"])
    )
    train_paths = [
        Path(path)
        for path in split_manifest[str(data["train_split"])][
            train_start:train_start + train_count
        ]
    ]
    development_paths = [
        Path(path)
        for path in split_manifest[str(data["development_split"])][
            :development_count
        ]
    ]
    final_paths = select_final_gate_paths(protocol, split_manifest)
    if args.smoke:
        final_paths = final_paths[:8]
    if (
        set(train_paths) & set(development_paths)
        or set(train_paths) & {Path(path) for path in final_paths}
        or set(development_paths) & {Path(path) for path in final_paths}
    ):
        raise RuntimeError("VI-0b train/development/final paths overlap")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "real_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "train": [str(path) for path in train_paths],
                "development": [
                    str(path) for path in development_paths
                ],
                "final_gate": final_paths,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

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
    print("Building VI-0b train residual maps...", flush=True)
    train = build_residual_map_store(
        train_paths,
        predictor,
        device,
        wavelet_config,
        source_start,
        prediction_margin,
        prediction_batch_size=8,
    )
    print("Building VI-0b development residual maps...", flush=True)
    development = build_residual_map_store(
        development_paths,
        predictor,
        device,
        wavelet_config,
        source_start,
        prediction_margin,
        prediction_batch_size=8,
    )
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
    training = protocol["training"]
    history, development_metrics = train_variational_model(
        model=model,
        train=train,
        validation=development,
        quick_validation=development.prefix(
            int(data["quick_development_count"])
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
        max_epochs=(
            2 if args.smoke else int(training["max_epochs"])
        ),
        patience=int(training["early_stopping_patience"]),
        beta_max=float(training["beta_max"]),
        beta_warmup_epochs=int(training["beta_warmup_epochs"]),
        free_bits=float(
            training["free_bits_nats_per_latent_channel"]
        ),
        bootstrap_replicates=200 if args.smoke else 1000,
        seed=seed,
    )
    del train, development
    print(
        "Training is frozen; now reading the untouched final-gate reals...",
        flush=True,
    )
    final_store = build_residual_map_store(
        [Path(path) for path in final_paths],
        predictor,
        device,
        wavelet_config,
        source_start,
        prediction_margin,
        prediction_batch_size=8,
    )
    del predictor
    predictive_samples = int(
        protocol["predictive_audit"]["prior_samples"]
    )
    final_metrics = evaluate_predictive_distributions(
        model,
        final_store,
        device,
        batch_size=4,
        loss_margin=loss_margin,
        predictive_samples=predictive_samples,
        bootstrap_replicates=200 if args.smoke else 5000,
        seed=seed + 80000,
    )
    gate_config = protocol["real_only_gate"]
    residual = final_metrics[
        "posterior_predictive_standardized_residual"
    ]
    phase = final_metrics["phase_audit"]
    active_threshold = float(
        gate_config["active_latent_threshold_nats"]
    )
    active_channels = sum(
        float(value) > active_threshold
        for value in final_metrics[
            "mean_kl_nats_by_latent_channel"
        ]
    )
    finite_values = [
        final_metrics["standard_normal_nll"],
        final_metrics["prior_predictive_nll"],
        final_metrics["posterior_predictive_nll"],
        final_metrics["prior_gain_over_standard_normal"],
        *final_metrics["prior_gain_over_standard_normal_ci95"],
        final_metrics["posterior_gain_over_prior"],
        *final_metrics["posterior_gain_over_prior_ci95"],
        *final_metrics["mean_kl_nats_by_latent_channel"],
        residual["mean"],
        residual["mean_squared"],
        residual["coverage_abs_le_1"],
        residual["coverage_abs_le_2"],
        phase["predictive_scale_modulo4_relative_range"],
        phase["predictive_mean_energy_modulo4_relative_range"],
    ]
    gate = {
        "prior_gain_over_standard_normal_lower_ci_above_zero": (
            final_metrics["prior_gain_over_standard_normal_ci95"][0]
            > 0.0
        ),
        "posterior_gain_over_prior_lower_ci_above_zero": (
            final_metrics["posterior_gain_over_prior_ci95"][0] > 0.0
        ),
        "minimum_active_latent_channels": (
            active_channels
            >= int(gate_config["minimum_active_latent_channels"])
        ),
        "posterior_predictive_residual_mean_squared_in_range": within(
            residual["mean_squared"],
            gate_config[
                "posterior_predictive_residual_mean_squared_range"
            ],
        ),
        "posterior_predictive_coverage_abs_le_1_in_range": within(
            residual["coverage_abs_le_1"],
            gate_config[
                "posterior_predictive_coverage_abs_le_1_range"
            ],
        ),
        "posterior_predictive_coverage_abs_le_2_in_range": within(
            residual["coverage_abs_le_2"],
            gate_config[
                "posterior_predictive_coverage_abs_le_2_range"
            ],
        ),
        "predictive_scale_phase_range_below_2pct": (
            phase["predictive_scale_modulo4_relative_range"]
            < float(
                gate_config[
                    "predictive_scale_modulo4_relative_range_below"
                ]
            )
        ),
        "predictive_mean_energy_phase_range_below_2pct": (
            phase[
                "predictive_mean_energy_modulo4_relative_range"
            ]
            < float(
                gate_config[
                    "predictive_mean_energy_modulo4_relative_range_below"
                ]
            )
        ),
        "all_values_finite": bool(np.all(np.isfinite(finite_values))),
    }
    gate["typicality_fit_authorized"] = all(gate.values())
    checkpoint_output = args.output / "vi0b_checkpoint.pt"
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
            "subband_names": final_store.subband_names,
            "protocol_sha256": sha256(args.protocol),
            "parent_predictor_sha256": sha256(checkpoint_path),
        },
        checkpoint_output,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "fake_images_read": 0,
        "train_image_count": train_count,
        "development_image_count": development_count,
        "final_gate_image_count": final_store.image_count,
        "history": history,
        "development": development_metrics,
        "final_gate": final_metrics,
        "active_latent_channels": active_channels,
        "gate": gate,
        "protocol_sha256": sha256(args.protocol),
        "real_manifest_sha256": sha256(manifest_path),
        "checkpoint_sha256": sha256(checkpoint_output),
        "smoke": args.smoke,
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# VI-0b principled-ELBO real-only gate",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        (
            "- Train/development/final real images: "
            f"{train_count}/{development_count}/{final_store.image_count}"
        ),
        "- Fake images read: **0**",
        (
            "- Typicality fit authorized: "
            f"**{'YES' if gate['typicality_fit_authorized'] else 'NO'}**"
        ),
        "",
        "## Predictive likelihood",
        "",
        (
            "- Standard / prior / posterior predictive NLL: "
            f"{final_metrics['standard_normal_nll']:.6f} / "
            f"{final_metrics['prior_predictive_nll']:.6f} / "
            f"{final_metrics['posterior_predictive_nll']:.6f}"
        ),
        (
            "- Prior gain over standard 95% CI: "
            f"[{final_metrics['prior_gain_over_standard_normal_ci95'][0]:.6f}, "
            f"{final_metrics['prior_gain_over_standard_normal_ci95'][1]:.6f}]"
        ),
        (
            "- Posterior gain over prior 95% CI: "
            f"[{final_metrics['posterior_gain_over_prior_ci95'][0]:.6f}, "
            f"{final_metrics['posterior_gain_over_prior_ci95'][1]:.6f}]"
        ),
        (
            "- KL by latent channel: "
            + ", ".join(
                f"{value:.6f}"
                for value in final_metrics[
                    "mean_kl_nats_by_latent_channel"
                ]
            )
        ),
        "",
        "## Predictive calibration and phase",
        "",
        f"- E[r^2]: {residual['mean_squared']:.6f}",
        (
            "- Coverage |r|<=1 / |r|<=2: "
            f"{residual['coverage_abs_le_1']:.4%} / "
            f"{residual['coverage_abs_le_2']:.4%}"
        ),
        (
            "- Predictive scale modulo-4 range: "
            f"{phase['predictive_scale_modulo4_relative_range']:.4%}"
        ),
        (
            "- Predictive mean-energy modulo-4 range: "
            f"{phase['predictive_mean_energy_modulo4_relative_range']:.4%}"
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
