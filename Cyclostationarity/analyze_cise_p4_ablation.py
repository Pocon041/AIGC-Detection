from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_cise_p3_dev as p3
import run_cise_p4_dev as p4
from cyclo_pilot.conditional_spectral import (
    conditional_residual_feature_names,
    conditional_residual_features,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.heteroscedastic_spectral import (
    HeteroscedasticSpectralMLP,
)


VARIANTS = (
    "single_mean",
    "multiphase_mean",
    "single_scale",
    "multiphase_scale",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-No-Go 2x2 P4 phase/scale attribution."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p4_protocol.json")
    )
    parser.add_argument(
        "--frozen", type=Path, default=Path("outputs/cise_p4_dev")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p4_ablation"),
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def predict_raw(
    images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> list[list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]]:
    phases = [phase for image in images for phase in image]
    lengths = [len(phase[0]) for phase in phases]
    context = np.concatenate([phase[0] for phase in phases])
    target = np.concatenate([phase[1] for phase in phases])
    context_z = np.clip(
        (
            context - transforms["context_center"][None, :]
        )
        / transforms["context_scale"][None, :],
        -8,
        8,
    )
    target_z = (
        target - transforms["target_center"][None, :]
    ) / transforms["target_scale"][None, :]
    mean, scale = p4.predict_array(model, context_z, device)
    mean_residual = target_z - mean
    scale_residual = mean_residual / scale
    flat = []
    offset = 0
    for phase, length in zip(phases, lengths, strict=True):
        flat.append(
            (
                mean_residual[offset : offset + length],
                scale_residual[offset : offset + length],
                phase[2],
            )
        )
        offset += length
    return [
        flat[start : start + 4] for start in range(0, len(flat), 4)
    ]


def fit_residual_calibrators(
    reference_raw: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    single_mean = np.concatenate([image[0][0] for image in reference_raw])
    multiphase_mean = np.concatenate(
        [phase[0] for image in reference_raw for phase in image]
    )
    single_scale = np.concatenate(
        [image[0][1] for image in reference_raw]
    )
    multiphase_scale = np.concatenate(
        [phase[1] for image in reference_raw for phase in image]
    )
    return {
        "single_mean": p3.robust_fit(single_mean),
        "multiphase_mean": p3.robust_fit(multiphase_mean),
        "single_scale": p3.robust_fit(single_scale),
        "multiphase_scale": p3.robust_fit(multiphase_scale),
    }


def raw_to_features(
    raw_images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    calibrators: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    output = {variant: [] for variant in VARIANTS}
    for image in raw_images:
        for variant, residual_index, phase_indices in (
            ("single_mean", 0, (0,)),
            ("multiphase_mean", 0, (0, 1, 2, 3)),
            ("single_scale", 1, (0,)),
            ("multiphase_scale", 1, (0, 1, 2, 3)),
        ):
            center, scale = calibrators[variant]
            phase_features = []
            for phase_index in phase_indices:
                phase = image[phase_index]
                residual = (
                    phase[residual_index] - center[None, :]
                ) / scale[None, :]
                phase_features.append(
                    conditional_residual_features(
                        residual, phase[2]
                    )
                )
            output[variant].append(
                np.mean(np.stack(phase_features), axis=0)
            )
    return {
        variant: np.stack(rows) for variant, rows in output.items()
    }


def extract_group(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    resolution: int,
    workers: int,
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    calibrators: dict[str, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    preloaded_images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ]
    | None = None,
    preloaded_raw: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ]
    | None = None,
) -> dict[str, pd.DataFrame]:
    paths = metadata["path"].astype(str).tolist()
    accumulated = {variant: [] for variant in VARIANTS}
    chunk_size = 16
    for start in range(0, len(metadata), chunk_size):
        stop = min(start + chunk_size, len(metadata))
        images = (
            preloaded_images[start:stop]
            if preloaded_images is not None
            else p4.extract_multiphase(
                paths[start:stop],
                resolution,
                workers,
                f"ablation {name} {start}:{stop}",
            )
        )
        raw = (
            preloaded_raw[start:stop]
            if preloaded_raw is not None
            else predict_raw(images, model, transforms, device)
        )
        features = raw_to_features(raw, calibrators)
        for variant in VARIANTS:
            accumulated[variant].append(features[variant])
        if stop % 128 == 0 or stop == len(metadata):
            print(
                f"  ablation {name}: {stop}/{len(metadata)} images",
                flush=True,
            )

    frames = {}
    names = conditional_residual_feature_names()
    for variant in VARIANTS:
        frame = metadata.reset_index(drop=True).copy()
        frame = pd.concat(
            [
                frame,
                pd.DataFrame(
                    np.concatenate(accumulated[variant]),
                    columns=names,
                ),
            ],
            axis=1,
        )
        frame.to_csv(output / f"{name}_{variant}_features.csv", index=False)
        frames[variant] = frame
    return frames


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    p4.verify_parents(protocol)
    metrics = json.loads(
        (args.frozen / "metrics.json").read_text(encoding="utf-8")
    )
    if metrics["authorized_to_create_new_chameleon_confirmation"]:
        raise RuntimeError("P4 was not a No-Go; this audit is inappropriate")
    if metrics["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Frozen P4 and protocol differ")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = p3.load_metadata(protocol)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(
        args.frozen / "heteroscedastic_predictor.pt",
        map_location=device,
        weights_only=False,
    )
    model = HeteroscedasticSpectralMLP().to(device)
    model.load_state_dict(payload["state_dict"])
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in payload["transforms"].items()
    }
    resolution = int(protocol["preprocessing"]["resolution"])

    real_images = p4.extract_multiphase(
        metadata["real_only"]["path"].astype(str).tolist(),
        resolution,
        args.workers,
        "ablation real-only",
    )
    real_raw = predict_raw(real_images, model, transforms, device)
    reference_raw = [
        image
        for image, role in zip(
            real_raw,
            metadata["real_only"]["role"].to_numpy(),
            strict=True,
        )
        if role == "reference_fit"
    ]
    calibrators = fit_residual_calibrators(reference_raw)
    groups = {
        "real_only": extract_group(
            "real_only",
            metadata["real_only"],
            args.output,
            resolution,
            args.workers,
            model,
            transforms,
            calibrators,
            device,
            preloaded_images=real_images,
            preloaded_raw=real_raw,
        )
    }
    for name in (
        "genimage_train",
        "genimage_development",
        "dda_development",
        "chameleon_development",
    ):
        groups[name] = extract_group(
            name,
            metadata[name],
            args.output,
            resolution,
            args.workers,
            model,
            transforms,
            calibrators,
            device,
        )

    feature_names = list(conditional_residual_feature_names())
    parent = protocol["parent"]
    tail_paths = {
        "real_only": Path(str(parent["p1_real_scores"])),
        "genimage_development": Path(
            str(parent["p1_genimage_scores"])
        ),
        "dda_development": Path(str(parent["p1_dda_scores"])),
        "chameleon_development": Path(
            str(parent["p1_chameleon_development_scores"])
        ),
    }
    results = {}
    for variant in VARIANTS:
        projection = p3.learn_projection(
            groups["real_only"][variant],
            groups["genimage_train"][variant],
            feature_names,
        )
        scored = {}
        for name in (
            "real_only",
            "genimage_development",
            "dda_development",
            "chameleon_development",
        ):
            frame = p3.apply_conditional_score(
                groups[name][variant], feature_names, projection
            ).rename(columns={"S_condlocal": "S_condscale"})
            scored[name] = p4.add_tail_and_fuse(frame, tail_paths[name])
        _, gen_branch_macro, gen_branch_min = p4.evaluate_generators(
            scored["genimage_development"], "S_condscale"
        )
        _, gen_fused_macro, gen_fused_min = p4.evaluate_generators(
            scored["genimage_development"], "S_P4"
        )
        results[variant] = {
            "selected_feature_count": len(projection["selected"]),
            "selected_features": projection["selected"],
            "conditional_branch": {
                "genimage_macro": gen_branch_macro,
                "genimage_minimum": gen_branch_min,
                "dda": p4.auc_column(
                    scored["dda_development"], "S_condscale"
                ),
                "chameleon": p4.auc_column(
                    scored["chameleon_development"], "S_condscale"
                ),
            },
            "tail_fusion": {
                "genimage_macro": gen_fused_macro,
                "genimage_minimum": gen_fused_min,
                "dda": p4.auc_column(
                    scored["dda_development"], "S_P4"
                ),
                "chameleon": p4.auc_column(
                    scored["chameleon_development"], "S_P4"
                ),
            },
        }
    payload_out = {
        "role": "post-No-Go attribution only; no confirmation authorization",
        "p4_metrics_sha256": sha256(args.frozen / "metrics.json"),
        "results": results,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(payload_out, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
