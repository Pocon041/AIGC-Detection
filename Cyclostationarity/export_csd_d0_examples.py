from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from cyclo_pilot.csd import (
    CSDPatchConfig,
    ConditionalPredictor,
    apply_whitening,
    build_sample_batch,
    image_geometry_rows,
    load_luma_center_crop,
    predict_samples,
    protocol_from_json,
    score_geometry_rows,
    standardized_residuals,
    swt_subbands,
    trace_preserving_geometry,
)


GROUPS = ("real", "sdv5", "wukong", "adm")
MEDIAN_DISTANCE_RANK = {
    "real": 1,
    "sdv5": 0,
    "wukong": 0,
    "adm": 0,
}
DISPLAY_SUBBAND = "j2_H"
SUBBAND_LAYOUT = (
    ("j1_H", "j1_V", "j1_D"),
    ("j2_H", "j2_V", "j2_D"),
    ("j3_H", "j3_V", "j3_D"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export text-free single-image CSD D0 flow examples."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--gate-output",
        type=Path,
        default=Path("outputs/csd_d0_real_gate"),
    )
    parser.add_argument(
        "--geometry-output",
        type=Path,
        default=Path("outputs/csd_d0_geometry"),
    )
    parser.add_argument(
        "--fake-output",
        type=Path,
        default=Path("outputs/csd_d0_fake_test"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_d0_examples"),
    )
    return parser.parse_args()


def load_rgb_center_crop(path: Path, resolution: int) -> np.ndarray:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if width < resolution or height < resolution:
            raise ValueError(f"{path} is smaller than {resolution}")
        left = (width - resolution) // 2
        top = (height - resolution) // 2
        image = image.crop((left, top, left + resolution, top + resolution))
        return np.asarray(image, dtype=np.uint8)


def select_median_examples(scores: pd.DataFrame) -> dict[str, pd.Series]:
    selected: dict[str, pd.Series] = {}
    for group in GROUPS:
        rows = scores[scores["generator"] == group].copy()
        if rows.empty:
            raise ValueError(f"No frozen test rows for {group}")
        median = float(rows["conditional_T_BEQ"].median())
        rows["median_distance"] = (
            rows["conditional_T_BEQ"] - median
        ).abs()
        rows = rows.sort_values(
            ["median_distance", "path"], kind="stable"
        )
        selected[group] = rows.iloc[MEDIAN_DISTANCE_RANK[group]]
    return selected


def reconstruct_patch_map(
    vectors: np.ndarray,
    positions: np.ndarray,
    resolution: int,
    patch_size: int,
) -> np.ndarray:
    total = np.zeros((resolution, resolution), dtype=np.float64)
    count = np.zeros((resolution, resolution), dtype=np.float64)
    for vector, (y, x) in zip(vectors, positions):
        patch = vector.reshape(patch_size, patch_size)
        total[y:y + patch_size, x:x + patch_size] += patch
        count[y:y + patch_size, x:x + patch_size] += 1.0
    output = np.full((resolution, resolution), np.nan, dtype=np.float64)
    valid = count > 0
    output[valid] = total[valid] / count[valid]
    return output


def finite_percentile(
    arrays: list[np.ndarray],
    percentile: float,
    absolute: bool = False,
) -> float:
    values = np.concatenate(
        [
            (
                np.abs(array[np.isfinite(array)])
                if absolute
                else array[np.isfinite(array)]
            )
            for array in arrays
        ]
    )
    return float(np.percentile(values, percentile))


def render_gray(array: np.ndarray, low: float, high: float) -> Image.Image:
    normalized = np.clip((array - low) / max(high - low, 1e-12), 0.0, 1.0)
    return Image.fromarray(np.round(normalized * 255).astype(np.uint8), "L")


def render_colormap(
    array: np.ndarray,
    cmap: str,
    low: float,
    high: float,
    nan_value: float | None = None,
) -> Image.Image:
    values = np.asarray(array, dtype=np.float64).copy()
    if nan_value is None:
        nan_value = 0.5 * (low + high)
    values[~np.isfinite(values)] = nan_value
    normalized = mpl.colors.Normalize(vmin=low, vmax=high, clip=True)(values)
    rgba = mpl.colormaps[cmap](normalized)
    rgb = np.round(rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def upscale_nearest(array: np.ndarray, size: int = 256) -> np.ndarray:
    image = Image.fromarray(array.astype(np.float32), mode="F")
    resized = image.resize((size, size), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.float32)


def subband_map(
    detail_rows: list[dict[str, object]],
    field: str,
) -> np.ndarray:
    lookup = {
        str(row["subband"]): float(row[field]) ** 2
        for row in detail_rows
    }
    return np.asarray(
        [[lookup[name] for name in row] for row in SUBBAND_LAYOUT],
        dtype=np.float64,
    )


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    data = protocol["data"]
    patch = protocol["patch"]
    wavelet = protocol["wavelet"]
    predictor_config = protocol["predictor"]
    covariance_config = protocol["covariance"]
    scoring_config = CSDPatchConfig(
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
    offset = (
        scoring_config.context_size - scoring_config.patch_size
    ) // 2
    axis_positions = list(
        range(
            scoring_config.border + offset,
            scoring_config.resolution
            - scoring_config.border
            - scoring_config.context_size
            + offset
            + 1,
            scoring_config.stride,
        )
    )
    dense_positions = len(axis_positions) ** 2
    dense_config = CSDPatchConfig(
        **{
            **scoring_config.__dict__,
            "max_positions": dense_positions,
        }
    )
    checkpoint = torch.load(
        args.gate_output / "predictor_gate_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    references = json.loads(
        args.geometry_output.joinpath("geometry_reference.json").read_text(
            encoding="utf-8"
        )
    )
    whitening_file = np.load(
        args.geometry_output / "whitening_matrices.npz"
    )
    whitening = whitening_file["conditional"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalPredictor(
        subbands=scoring_config.subband_count,
        dimension=scoring_config.dimension,
        embedding_dimension=int(predictor_config["embedding_dimension"]),
        scale_bias=float(predictor_config["scale_head_bias_init"]),
        s_min=float(predictor_config["s_min"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    scores = pd.read_csv(args.fake_output / "scores.csv")
    examples = select_median_examples(scores)
    collected: dict[str, dict[str, object]] = {}
    for group, selected in examples.items():
        path = Path(str(selected["path"]))
        rgb = load_rgb_center_crop(path, scoring_config.resolution)
        luma = load_luma_center_crop(path, scoring_config.resolution)
        dense = build_sample_batch([path], dense_config)
        dense_mean, dense_scale = predict_samples(
            model,
            dense,
            device,
            int(predictor_config["batch_size"]),
        )
        dense_residual = standardized_residuals(
            dense, dense_mean, dense_scale
        )
        dense_z = apply_whitening(
            dense_residual, dense.subbands, whitening
        )
        subband_index = dense.subband_names.index(DISPLAY_SUBBAND)
        dense_mask = dense.subbands == subband_index
        positions = dense.positions[dense_mask]
        mean_map = reconstruct_patch_map(
            dense_mean[dense_mask],
            positions,
            dense_config.resolution,
            dense_config.patch_size,
        )
        scale_map = reconstruct_patch_map(
            dense_scale[dense_mask],
            positions,
            dense_config.resolution,
            dense_config.patch_size,
        )
        residual_map = reconstruct_patch_map(
            dense_residual[dense_mask],
            positions,
            dense_config.resolution,
            dense_config.patch_size,
        )
        whitened_map = reconstruct_patch_map(
            dense_z[dense_mask],
            positions,
            dense_config.resolution,
            dense_config.patch_size,
        )
        wavelet_lookup = {
            name: (approximation, detail)
            for name, approximation, detail in swt_subbands(
                luma, dense_config
            )
        }
        low_frequency, high_frequency = wavelet_lookup[DISPLAY_SUBBAND]
        scoring = build_sample_batch([path], scoring_config)
        scoring_mean, scoring_scale = predict_samples(
            model,
            scoring,
            device,
            int(predictor_config["batch_size"]),
        )
        scoring_residual = standardized_residuals(
            scoring, scoring_mean, scoring_scale
        )
        scoring_z = apply_whitening(
            scoring_residual, scoring.subbands, whitening
        )
        geometry_rows = image_geometry_rows(
            scoring_z,
            scoring,
            float(covariance_config["rho"]),
            float(covariance_config["m_floor"]),
        )
        detail_rows, _ = score_geometry_rows(
            geometry_rows,
            scoring.image_paths,
            scoring.subband_names,
            references["conditional"]["subbands"],
        )
        scoring_mask = scoring.subbands == subband_index
        values = scoring_z[scoring_mask]
        centered = values - np.mean(values, axis=0)
        covariance = centered.T @ centered / (len(values) - 1)
        m, _, shrunk = trace_preserving_geometry(
            covariance,
            rho=float(covariance_config["rho"]),
            m_floor=float(covariance_config["m_floor"]),
        )
        shape_covariance = shrunk / m
        collected[group] = {
            "path": str(path),
            "score": float(selected["conditional_T_BEQ"]),
            "rgb": rgb,
            "luma": luma,
            "low": low_frequency,
            "high": high_frequency,
            "mean": mean_map,
            "scale": scale_map,
            "residual": residual_map,
            "whitened": whitened_map,
            "covariance": shape_covariance,
            "bias_map": subband_map(detail_rows, "u_bias"),
            "scale_score_map": subband_map(detail_rows, "u_scale"),
            "shape_score_map": subband_map(detail_rows, "u_shape"),
        }
    crop_start = min(axis_positions)
    crop_stop = max(axis_positions) + dense_config.patch_size
    crop = np.s_[crop_start:crop_stop, crop_start:crop_stop]
    low_arrays = [item["low"][crop] for item in collected.values()]
    low_min = finite_percentile(low_arrays, 1.0)
    low_max = finite_percentile(low_arrays, 99.0)
    high_arrays = [
        item["high"][crop] for item in collected.values()
    ] + [item["mean"][crop] for item in collected.values()]
    high_limit = max(finite_percentile(high_arrays, 99.0, True), 1e-8)
    scale_arrays = [item["scale"][crop] for item in collected.values()]
    scale_min = finite_percentile(scale_arrays, 1.0)
    scale_max = finite_percentile(scale_arrays, 99.0)
    residual_limit = max(
        finite_percentile(
            [item["residual"][crop] for item in collected.values()],
            99.0,
            True,
        ),
        1e-8,
    )
    whitened_limit = max(
        finite_percentile(
            [item["whitened"][crop] for item in collected.values()],
            99.0,
            True,
        ),
        1e-8,
    )
    covariance_limit = max(
        finite_percentile(
            [item["covariance"] for item in collected.values()],
            99.0,
            True,
        ),
        1e-8,
    )
    contribution_limits = {
        key: max(
            finite_percentile(
                [item[key] for item in collected.values()], 95.0
            ),
            1e-8,
        )
        for key in ("bias_map", "scale_score_map", "shape_score_map")
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "selection": {
            "default": "nearest frozen conditional T_BEQ group median",
            "real": "second-nearest frozen group median; nearest source contained dominant printed typography",
        },
        "display_subband": DISPLAY_SUBBAND,
        "images_contain_text": False,
        "shared_display_ranges": {
            "low": [low_min, low_max],
            "high_and_mean": [-high_limit, high_limit],
            "scale": [scale_min, scale_max],
            "residual": [-residual_limit, residual_limit],
            "whitened": [-whitened_limit, whitened_limit],
            "covariance": [-covariance_limit, covariance_limit],
            "bias_contribution": [0.0, contribution_limits["bias_map"]],
            "scale_contribution": [
                0.0,
                contribution_limits["scale_score_map"],
            ],
            "shape_contribution": [
                0.0,
                contribution_limits["shape_score_map"],
            ],
        },
        "examples": {},
    }
    for group, item in collected.items():
        directory = args.output / group
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(item["rgb"], "RGB").save(directory / "01_rgb.png")
        render_gray(item["luma"], 0.0, 1.0).save(
            directory / "02_luma.png"
        )
        render_gray(item["low"][crop], low_min, low_max).save(
            directory / "03_low_frequency.png"
        )
        render_colormap(
            item["high"][crop],
            "PuOr_r",
            -high_limit,
            high_limit,
            0.0,
        ).save(directory / "04_observed_high_frequency.png")
        render_colormap(
            item["mean"][crop],
            "PuOr_r",
            -high_limit,
            high_limit,
            0.0,
        ).save(directory / "05_predicted_high_frequency_mean.png")
        render_colormap(
            item["scale"][crop],
            "viridis",
            scale_min,
            scale_max,
            scale_min,
        ).save(directory / "06_predicted_high_frequency_scale.png")
        render_colormap(
            item["residual"][crop],
            "PuOr_r",
            -residual_limit,
            residual_limit,
            0.0,
        ).save(directory / "07_standardized_residual.png")
        render_colormap(
            item["whitened"][crop],
            "PuOr_r",
            -whitened_limit,
            whitened_limit,
            0.0,
        ).save(directory / "08_whitened_residual.png")
        render_colormap(
            item["covariance"],
            "RdBu_r",
            -covariance_limit,
            covariance_limit,
            0.0,
        ).resize(
            (256, 256), resample=Image.Resampling.NEAREST
        ).save(directory / "09_shape_covariance.png")
        for filename, key in (
            ("10_bias_subbands.png", "bias_map"),
            ("11_scale_subbands.png", "scale_score_map"),
            ("12_shape_subbands.png", "shape_score_map"),
        ):
            array = upscale_nearest(item[key])
            render_colormap(
                array,
                "viridis",
                0.0,
                contribution_limits[key],
                0.0,
            ).save(directory / filename)
        manifest["examples"][group] = {
            "source_path": item["path"],
            "conditional_T_BEQ": item["score"],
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
