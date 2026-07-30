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
    ConditionalPredictor,
    build_sample_batch,
    fit_unconditional,
    protocol_from_json,
    set_deterministic,
    sha256,
    train_predictor,
)
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen CSD D0 v1 real-only predictor gate."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_d0_real_gate"),
    )
    return parser.parse_args()


def eligible(paths: list[Path], resolution: int) -> list[Path]:
    output: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def frozen_splits(
    root: Path,
    source: str,
    seed: int,
    resolution: int,
    counts: dict[str, int],
) -> dict[str, list[Path]]:
    dataset = root / source
    train = eligible(image_files(dataset / "train" / "nature"), resolution)
    validation = eligible(image_files(dataset / "val" / "nature"), resolution)
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(validation)
    train_required = sum(
        counts[name]
        for name in ("pred_train", "pred_validation", "white", "calibration")
    )
    if len(train) < train_required:
        raise ValueError(
            f"Need {train_required} eligible train real images, found {len(train)}"
        )
    if len(validation) < counts["test_real"]:
        raise ValueError(
            f"Need {counts['test_real']} eligible validation real images, "
            f"found {len(validation)}"
        )
    output: dict[str, list[Path]] = {}
    cursor = 0
    for name in ("pred_train", "pred_validation", "white", "calibration"):
        count = counts[name]
        output[name] = train[cursor:cursor + count]
        cursor += count
    output["test_real"] = validation[:counts["test_real"]]
    flattened = [str(path) for paths in output.values() for path in paths]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("Frozen split construction produced overlapping paths")
    return output


def write_report(metrics: dict[str, object], output: Path) -> None:
    gate = metrics["gate"]
    residual = metrics["residual"]
    lines = [
        "# CSD D0 v1 real-only predictor gate",
        "",
        f"- Protocol SHA256: `{metrics['protocol_sha256']}`",
        f"- Device: `{metrics['device']}`",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Best epoch: {metrics['best_epoch']}",
        f"- Predictor gate: **{'PASS' if gate['passed'] else 'FAIL'}**",
        "",
        "## Primary gate",
        "",
        (
            "- Mean NLL delta (conditional − unconditional): "
            f"{metrics['mean_nll_delta_conditional_minus_unconditional']:.6g}"
        ),
        (
            "- Paired image-bootstrap 95% CI: "
            f"[{metrics['mean_nll_delta_ci95'][0]:.6g}, "
            f"{metrics['mean_nll_delta_ci95'][1]:.6g}]"
        ),
        (
            "- Mean MSE gain (unconditional − conditional): "
            f"{metrics['mean_mse_gain_unconditional_minus_conditional']:.6g}"
        ),
        (
            "- NLL upper CI < 0: "
            f"`{gate['nll_upper_ci_below_zero']}`"
        ),
        (
            "- Mean MSE gain > 0: "
            f"`{gate['mean_mse_gain_above_zero']}`"
        ),
        "",
        "## Standardized residual audit",
        "",
        f"- E[r]: {residual['mean']:.6g}",
        f"- E[r²]: {residual['mean_squared']:.6g}",
        f"- P(|r|≤1): {residual['coverage_abs_le_1']:.6g}",
        f"- P(|r|≤2): {residual['coverage_abs_le_2']:.6g}",
        "",
        "## Interpretation",
        "",
    ]
    if gate["passed"]:
        lines.extend(
            [
                "The real-only conditional operator is established under the "
                "frozen predictor gate. The white/calibration geometry stage is "
                "now authorized; this result alone does not validate CSD as a "
                "fake-image detector.",
            ]
        )
    else:
        lines.extend(
            [
                "**Conditional operator not established.** Under the frozen "
                "protocol, the CSD detection hypothesis is not evaluated and "
                "fake-test AUROC must not be read.",
            ]
        )
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("D0 protocol is not locked")
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    set_deterministic(seed)
    data = protocol["data"]
    patch = protocol["patch"]
    wavelet = protocol["wavelet"]
    predictor = protocol["predictor"]
    gate_config = protocol["predictor_gate"]
    config = CSDPatchConfig(
        resolution=int(data["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        border=int(wavelet["excluded_border_pixels"]),
        patch_size=int(patch["high_size"]),
        context_size=int(patch["low_context_size"]),
        stride=int(patch["stride"]),
        max_positions=int(patch["max_positions_per_image_subband"]),
        norm=bool(wavelet["normalization"]),
    )
    counts = {
        "pred_train": int(data["pred_train_count"]),
        "pred_validation": int(data["pred_validation_count"]),
        "white": int(data["white_count"]),
        "calibration": int(data["calibration_count"]),
        "test_real": int(data["test_real_count"]),
    }
    splits = frozen_splits(
        Path(data["root"]),
        str(data["canonical_real_source"]),
        seed,
        config.resolution,
        counts,
    )
    manifest = {
        name: [str(path) for path in paths]
        for name, paths in splits.items()
    }
    args.output.joinpath("split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Extracting pred_train real-only SWT samples...")
    train = build_sample_batch(splits["pred_train"], config)
    print("Extracting pred_validation real-only SWT samples...")
    validation = build_sample_batch(splits["pred_validation"], config)
    if len(train.image_paths) != counts["pred_train"]:
        raise RuntimeError("Unexpected eligible pred_train count after extraction")
    if len(validation.image_paths) != counts["pred_validation"]:
        raise RuntimeError(
            "Unexpected eligible pred_validation count after extraction"
        )
    unconditional_mean, unconditional_scale = fit_unconditional(
        train,
        config.subband_count,
        config.dimension,
        float(predictor["s_min"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalPredictor(
        subbands=config.subband_count,
        dimension=config.dimension,
        embedding_dimension=int(predictor["embedding_dimension"]),
        scale_bias=float(predictor["scale_head_bias_init"]),
        s_min=float(predictor["s_min"]),
    )
    model, history, metrics = train_predictor(
        train=train,
        validation=validation,
        model=model,
        device=device,
        batch_size=int(predictor["batch_size"]),
        learning_rate=float(predictor["learning_rate"]),
        weight_decay=float(predictor["weight_decay"]),
        max_epochs=int(predictor["max_epochs"]),
        patience=int(predictor["early_stopping_patience"]),
        unconditional_mean=unconditional_mean,
        unconditional_scale=unconditional_scale,
        bootstrap_replicates=int(gate_config["bootstrap_replicates"]),
        seed=seed,
    )
    best_epoch = int(
        min(history, key=lambda row: row["validation_image_mean_nll"])[
            "epoch"
        ]
    )
    metrics.update(
        {
            "protocol_sha256": sha256(args.protocol),
            "device": str(device),
            "runtime_seconds": time.perf_counter() - started,
            "best_epoch": best_epoch,
            "train_image_count": len(train.image_paths),
            "train_sample_count": len(train.targets),
            "validation_sample_count": len(validation.targets),
            "subband_names": list(train.subband_names),
            "history": history,
        }
    )
    checkpoint = {
        "protocol_sha256": metrics["protocol_sha256"],
        "model_state_dict": model.cpu().state_dict(),
        "unconditional_mean": torch.from_numpy(unconditional_mean),
        "unconditional_scale": torch.from_numpy(unconditional_scale),
        "subband_names": train.subband_names,
        "patch_config": config.__dict__,
    }
    torch.save(checkpoint, args.output / "predictor_gate_checkpoint.pt")
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    print(json.dumps(metrics["gate"], ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()

