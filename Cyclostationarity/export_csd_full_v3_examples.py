from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cyclo_pilot.csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    swt_subbands,
)
from cyclo_pilot.csd_full_v3 import FullSpatialPredictor
from export_csd_d0_examples import (
    finite_percentile,
    load_rgb_center_crop,
    render_colormap,
    render_gray,
)


DISPLAY_SUBBANDS = ("j2_H", "j2_V")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export text-free, full-map CSD V3 examples."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/csd_full_v3_real/full_map_predictor_checkpoint.pt"
        ),
    )
    parser.add_argument(
        "--d0-protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=Path("outputs/csd_d0_examples/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_full_v3_examples"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    statistics = saved["statistics"]
    model_config = saved["model_config"]
    model = FullSpatialPredictor(
        context_mean=statistics["context_mean"].numpy(),
        context_scale=statistics["context_scale"].numpy(),
        target_mean=statistics["target_mean"].numpy(),
        target_scale=statistics["target_scale"].numpy(),
        channels=int(model_config["channels"]),
        residual_blocks=int(model_config["residual_blocks"]),
        embedding_dimension=int(model_config["embedding_dimension"]),
        s_min=float(model_config["s_min"]),
    )
    model.load_state_dict(saved["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    border = int(saved["evaluation_border"])
    crop = np.s_[border:-border, border:-border]
    wavelet_config = CSDPatchConfig()
    frozen_examples = json.loads(
        args.examples.read_text(encoding="utf-8")
    )["examples"]
    subband_names = tuple(saved["subband_names"])

    collected: dict[str, dict[str, object]] = {}
    for group, values in frozen_examples.items():
        path = Path(values["source_path"])
        rgb = load_rgb_center_crop(path, wavelet_config.resolution)
        luma = load_luma_center_crop(path, wavelet_config.resolution)
        bands = swt_subbands(luma, wavelet_config)
        current_names = tuple(row[0] for row in bands)
        if current_names != subband_names:
            raise RuntimeError("Checkpoint and SWT subband order differ")
        context = torch.from_numpy(
            np.stack([row[1] for row in bands])[:, None]
        ).to(device)
        subband = torch.arange(len(bands), device=device)
        with torch.inference_mode():
            mean, scale = model(context, subband)
        mean_np = mean.float().cpu().numpy()
        scale_np = scale.float().cpu().numpy()
        details = np.stack([row[2] for row in bands])
        residual = (details - mean_np) / scale_np
        rows: dict[str, dict[str, np.ndarray]] = {}
        for name in DISPLAY_SUBBANDS:
            index = subband_names.index(name)
            rows[name] = {
                "low": bands[index][1],
                "high": details[index],
                "mean": mean_np[index],
                "scale": scale_np[index],
                "rms": np.sqrt(mean_np[index] ** 2 + scale_np[index] ** 2),
                "residual": residual[index],
            }
        collected[group] = {
            "path": str(path),
            "rgb": rgb,
            "luma": luma,
            "subbands": rows,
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
            "residual": [-residual_limit, residual_limit],
        }

    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "images_contain_text": False,
        "full_map_inference": True,
        "patch_tiling": False,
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
            render_gray(row["low"][crop], *limits["low"]).save(
                directory / f"{prefix}_03_low_frequency.png"
            )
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
                *limits["residual"],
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
