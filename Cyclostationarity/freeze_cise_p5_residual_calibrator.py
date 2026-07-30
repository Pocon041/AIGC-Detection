from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import analyze_cise_p4_ablation as ablation
import run_cise_p3_dev as p3
import run_cise_p4_dev as p4
from cyclo_pilot.conditional_spectral import (
    conditional_residual_feature_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.heteroscedastic_spectral import (
    HeteroscedasticSpectralMLP,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze and verify the P5 mean-residual calibrator."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p5_protocol.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p5/residual_calibrator.npz"),
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P5 protocol is not locked")
    parent = protocol["parent"]
    metrics_path = Path("outputs/cise_p5/metrics.json")
    metrics = __import__("json").loads(
        metrics_path.read_text(encoding="utf-8")
    )
    if metrics["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Frozen P5 and protocol differ")
    predictor_path = Path(str(parent["p4_predictor"]))
    if metrics["predictor_sha256"] != sha256(predictor_path):
        raise RuntimeError("Frozen P5 predictor changed")

    p4_protocol = protocol_from_json(Path(str(parent["p4_protocol"])))
    metadata = p3.load_metadata(p4_protocol)["real_only"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(
        predictor_path, map_location=device, weights_only=False
    )
    model = HeteroscedasticSpectralMLP().to(device)
    model.load_state_dict(payload["state_dict"])
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in payload["transforms"].items()
    }
    images = p4.extract_multiphase(
        metadata["path"].astype(str).tolist(),
        resolution=256,
        workers=args.workers,
        label="P5 residual calibrator",
    )
    raw = ablation.predict_raw(images, model, transforms, device)
    reference_raw = [
        image
        for image, role in zip(
            raw, metadata["role"].to_numpy(), strict=True
        )
        if role == "reference_fit"
    ]
    calibrators = ablation.fit_residual_calibrators(reference_raw)
    center, scale = calibrators["multiphase_mean"]

    verification = ablation.raw_to_features(
        raw[:16],
        {"multiphase_mean": (center, scale)}
        | {
            name: calibrators[name]
            for name in (
                "single_mean",
                "single_scale",
                "multiphase_scale",
            )
        },
    )["multiphase_mean"]
    cached = pd.read_csv(
        Path(str(parent["real_features"])),
        nrows=16,
        usecols=list(conditional_residual_feature_names()),
    ).to_numpy(np.float64)
    maximum_error = float(np.max(np.abs(verification - cached)))
    if not np.allclose(verification, cached, atol=1e-10, rtol=1e-10):
        raise RuntimeError(
            f"P5 residual calibrator mismatch: {maximum_error}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        residual_center=center,
        residual_scale=scale,
        predictor_sha256=np.asarray(sha256(predictor_path)),
        protocol_sha256=np.asarray(sha256(args.protocol)),
        verification_maximum_absolute_error=np.asarray(maximum_error),
    )
    print(
        f"P5 residual calibrator frozen: {sha256(args.output)}; "
        f"verification max error={maximum_error:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
