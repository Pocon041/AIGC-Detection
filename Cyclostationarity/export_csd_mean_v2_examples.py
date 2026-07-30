from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cyclo_pilot.csd import (
    CSDPatchConfig,
    build_sample_batch,
    load_luma_center_crop,
    standardized_residuals,
    swt_subbands,
)
from cyclo_pilot.csd_mean_v2 import (
    FrozenMeanScalePredictor,
    SpatialMeanPredictor,
    predict_mean_scale,
)
from export_csd_d0_examples import (
    finite_percentile,
    load_rgb_center_crop,
    reconstruct_patch_map,
    render_colormap,
    render_gray,
)


DISPLAY_SUBBANDS = ("j2_H", "j2_V")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export text-free CSD V2 conditional-mean examples."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/csd_scale_v2_real/spatial_mean_scale_checkpoint.pt"
        ),
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=Path("outputs/csd_d0_examples/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_mean_v2_examples"),
    )
    return parser.parse_args()


def load_model(
    checkpoint_path: Path,
) -> tuple[FrozenMeanScalePredictor, CSDPatchConfig]:
    saved = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    mean_checkpoint = saved["mean_checkpoint"]
    model_config = mean_checkpoint["model_config"]
    mean_model = SpatialMeanPredictor(
        context_mean=mean_checkpoint["context_mean"].numpy(),
        context_scale=mean_checkpoint["context_scale"].numpy(),
        target_mean=mean_checkpoint["unconditional_mean"].numpy(),
        target_scale=mean_checkpoint["unconditional_scale"].numpy(),
        context_size=int(model_config["context_size"]),
        patch_size=int(model_config["patch_size"]),
        channels=int(model_config["channels"]),
        residual_blocks=int(model_config["residual_blocks"]),
        embedding_dimension=int(model_config["embedding_dimension"]),
    )
    scale_model = FrozenMeanScalePredictor(mean_model)
    scale_model.load_state_dict(saved["model_state_dict"])
    return scale_model, CSDPatchConfig(**mean_checkpoint["patch_config"])


def main() -> None:
    args = parse_args()
    model, sparse_config = load_model(args.checkpoint)
    offset = (
        sparse_config.context_size - sparse_config.patch_size
    ) // 2
    axis_positions = list(
        range(
            sparse_config.border + offset,
            sparse_config.resolution
            - sparse_config.border
            - sparse_config.context_size
            + offset
            + 1,
            sparse_config.stride,
        )
    )
    dense_config = CSDPatchConfig(
        **{
            **sparse_config.__dict__,
            "max_positions": len(axis_positions) ** 2,
        }
    )
    crop_start = min(axis_positions)
    crop_stop = max(axis_positions) + dense_config.patch_size
    crop = np.s_[crop_start:crop_stop, crop_start:crop_stop]
    frozen_examples = json.loads(
        args.examples.read_text(encoding="utf-8")
    )["examples"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    collected: dict[str, dict[str, object]] = {}
    for group, values in frozen_examples.items():
        path = Path(values["source_path"])
        rgb = load_rgb_center_crop(path, dense_config.resolution)
        luma = load_luma_center_crop(path, dense_config.resolution)
        samples = build_sample_batch([path], dense_config)
        mean, scale = predict_mean_scale(
            model, samples, device, batch_size=1024
        )
        residual = standardized_residuals(samples, mean, scale)
        wavelets = {
            name: (approximation, detail)
            for name, approximation, detail in swt_subbands(
                luma, dense_config
            )
        }
        subbands: dict[str, dict[str, np.ndarray]] = {}
        for name in DISPLAY_SUBBANDS:
            index = samples.subband_names.index(name)
            mask = samples.subbands == index
            positions = samples.positions[mask]
            mean_map = reconstruct_patch_map(
                mean[mask],
                positions,
                dense_config.resolution,
                dense_config.patch_size,
            )
            scale_map = reconstruct_patch_map(
                scale[mask],
                positions,
                dense_config.resolution,
                dense_config.patch_size,
            )
            residual_map = reconstruct_patch_map(
                residual[mask],
                positions,
                dense_config.resolution,
                dense_config.patch_size,
            )
            low, high = wavelets[name]
            subbands[name] = {
                "low": low,
                "high": high,
                "mean": mean_map,
                "scale": scale_map,
                "rms": np.sqrt(mean_map**2 + scale_map**2),
                "residual": residual_map,
            }
        collected[group] = {
            "path": str(path),
            "rgb": rgb,
            "luma": luma,
            "subbands": subbands,
        }

    ranges: dict[str, dict[str, list[float]]] = {}
    for name in DISPLAY_SUBBANDS:
        rows = [
            values["subbands"][name] for values in collected.values()
        ]
        low_min = finite_percentile([row["low"][crop] for row in rows], 1)
        low_max = finite_percentile([row["low"][crop] for row in rows], 99)
        high_limit = max(
            finite_percentile(
                [
                    array
                    for row in rows
                    for array in (row["high"][crop], row["mean"][crop])
                ],
                99,
                absolute=True,
            ),
            1e-8,
        )
        scale_min = finite_percentile(
            [row["scale"][crop] for row in rows], 1
        )
        scale_max = finite_percentile(
            [row["scale"][crop] for row in rows], 99
        )
        rms_min = finite_percentile(
            [row["rms"][crop] for row in rows], 1
        )
        rms_max = finite_percentile(
            [row["rms"][crop] for row in rows], 99
        )
        residual_limit = max(
            finite_percentile(
                [row["residual"][crop] for row in rows],
                99,
                absolute=True,
            ),
            1e-8,
        )
        ranges[name] = {
            "low": [low_min, low_max],
            "observed_and_mean": [-high_limit, high_limit],
            "scale": [scale_min, scale_max],
            "conditional_rms": [rms_min, rms_max],
            "standardized_residual": [
                -residual_limit,
                residual_limit,
            ],
        }

    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "images_contain_text": False,
        "display_subbands": list(DISPLAY_SUBBANDS),
        "ranges": ranges,
        "examples": {},
    }
    for group, values in collected.items():
        directory = args.output / group
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(values["rgb"], "RGB").save(
            directory / "01_rgb.png"
        )
        render_gray(values["luma"], 0.0, 1.0).save(
            directory / "02_luma.png"
        )
        for name in DISPLAY_SUBBANDS:
            row = values["subbands"][name]
            limits = ranges[name]
            prefix = name.lower()
            render_gray(
                row["low"][crop], *limits["low"]
            ).save(directory / f"{prefix}_03_low_frequency.png")
            render_colormap(
                row["high"][crop],
                "PuOr_r",
                *limits["observed_and_mean"],
                nan_value=0.0,
            ).save(directory / f"{prefix}_04_observed_high_frequency.png")
            render_colormap(
                row["mean"][crop],
                "PuOr_r",
                *limits["observed_and_mean"],
                nan_value=0.0,
            ).save(
                directory
                / f"{prefix}_05_predicted_high_frequency_mean.png"
            )
            render_colormap(
                row["scale"][crop],
                "viridis",
                *limits["scale"],
                nan_value=limits["scale"][0],
            ).save(
                directory
                / f"{prefix}_06_predicted_high_frequency_scale.png"
            )
            render_colormap(
                row["rms"][crop],
                "viridis",
                *limits["conditional_rms"],
                nan_value=limits["conditional_rms"][0],
            ).save(directory / f"{prefix}_07_conditional_rms.png")
            render_colormap(
                row["residual"][crop],
                "PuOr_r",
                *limits["standardized_residual"],
                nan_value=0.0,
            ).save(directory / f"{prefix}_08_standardized_residual.png")
        manifest["examples"][group] = {
            "source_path": values["path"],
            "output_directory": str(directory),
        }
    args.output.joinpath("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest["examples"], ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
