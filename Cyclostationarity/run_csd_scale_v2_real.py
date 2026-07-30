from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    build_sample_batch,
    protocol_from_json,
    set_deterministic,
    sha256,
)
from cyclo_pilot.csd_mean_v2 import (
    FrozenMeanScalePredictor,
    SpatialMeanPredictor,
    train_frozen_mean_scale,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a decoupled V2 scale head on real images only."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("csd_scale_v2_protocol.json"),
    )
    parser.add_argument(
        "--mean-output",
        type=Path,
        default=Path("outputs/csd_mean_v2_real"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("outputs/csd_d0_real_gate/split_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_scale_v2_real"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Scale pilot protocol is not locked")
    mean_metrics = json.loads(
        args.mean_output.joinpath("metrics.json").read_text(encoding="utf-8")
    )
    if not mean_metrics["gate"]["mse_gain_lower_ci_above_zero"]:
        raise RuntimeError("Mean gate did not authorize scale-head training")
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    train_paths = [Path(path) for path in manifest["pred_train"]]
    validation_paths = [
        Path(path) for path in manifest["pred_validation"]
    ]
    checkpoint = torch.load(
        args.mean_output / "spatial_mean_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    patch_values = checkpoint["patch_config"]
    patch = CSDPatchConfig(**patch_values)
    model_values = checkpoint["model_config"]
    mean_model = SpatialMeanPredictor(
        context_mean=checkpoint["context_mean"].numpy(),
        context_scale=checkpoint["context_scale"].numpy(),
        target_mean=checkpoint["unconditional_mean"].numpy(),
        target_scale=checkpoint["unconditional_scale"].numpy(),
        context_size=int(model_values["context_size"]),
        patch_size=int(model_values["patch_size"]),
        channels=int(model_values["channels"]),
        residual_blocks=int(model_values["residual_blocks"]),
        embedding_dimension=int(model_values["embedding_dimension"]),
    )
    mean_model.load_state_dict(checkpoint["model_state_dict"])

    print("Extracting scale-stage real training samples...", flush=True)
    train = build_sample_batch(train_paths, patch)
    print("Extracting scale-stage real validation samples...", flush=True)
    validation = build_sample_batch(validation_paths, patch)
    seed = int(protocol["seed"])
    set_deterministic(seed)
    scale_model = FrozenMeanScalePredictor(
        mean_model, s_min=float(protocol["model"]["s_min"])
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training = protocol["training"]
    scale_model, history, metrics = train_frozen_mean_scale(
        train=train,
        validation=validation,
        model=scale_model,
        device=device,
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        max_epochs=int(training["max_epochs"]),
        patience=int(training["early_stopping_patience"]),
        unconditional_mean=checkpoint["unconditional_mean"].numpy(),
        unconditional_scale=checkpoint["unconditional_scale"].numpy(),
        bootstrap_replicates=int(
            protocol["evaluation"]["bootstrap_replicates"]
        ),
        seed=seed,
    )
    best_epoch = int(
        min(history, key=lambda row: row["validation_nll"])["epoch"]
    )
    metrics.update(
        {
            "device": str(device),
            "runtime_seconds": time.perf_counter() - started,
            "best_epoch": best_epoch,
            "history": history,
            "fake_images_read": 0,
            "protocol_sha256": sha256(args.protocol),
            "mean_checkpoint_sha256": sha256(
                args.mean_output / "spatial_mean_checkpoint.pt"
            ),
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": scale_model.cpu().state_dict(),
            "mean_checkpoint": checkpoint,
            "protocol_sha256": metrics["protocol_sha256"],
        },
        args.output / "spatial_mean_scale_checkpoint.pt",
    )
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    residual = metrics["residual"]
    report = [
        "# CSD V2 frozen-mean scale real-only pilot",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Best epoch: {best_epoch}",
        "- Fake images read: **0**",
        (
            "- NLL delta (conditional − unconditional): "
            f"{metrics['mean_nll_delta_conditional_minus_unconditional']:.6g}"
        ),
        (
            "- NLL delta 95% CI: "
            f"[{metrics['mean_nll_delta_ci95'][0]:.6g}, "
            f"{metrics['mean_nll_delta_ci95'][1]:.6g}]"
        ),
        (
            "- Mean MSE gain: "
            f"{metrics['mean_mse_gain_unconditional_minus_conditional']:.6g}"
        ),
        f"- E[r]: {residual['mean']:.6g}",
        f"- E[r²]: {residual['mean_squared']:.6g}",
        f"- P(|r|≤1): {residual['coverage_abs_le_1']:.6g}",
        f"- P(|r|≤2): {residual['coverage_abs_le_2']:.6g}",
    ]
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics["gate"], ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
