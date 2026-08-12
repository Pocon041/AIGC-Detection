from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pywt
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cyclo_pilot.codec_match import center_crop_rgb, rgb_to_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, swt_subbands
from spectral_helpers import jpeg_roundtrip


def save_gray(path: Path, values: np.ndarray) -> None:
    array = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    Image.fromarray(np.round(array * 255).astype(np.uint8), mode="L").save(path)


def save_signed(path: Path, values: np.ndarray, limit: float) -> None:
    scaled = np.clip(0.5 + np.asarray(values) / (2.0 * max(limit, 1e-8)), 0, 1)
    save_gray(path, scaled)


def save_map(path: Path, values: np.ndarray, cmap: str = "magma",
             low: float | None = None, high: float | None = None) -> None:
    array = np.asarray(values, dtype=np.float64)
    low = float(np.percentile(array, 1)) if low is None else low
    high = float(np.percentile(array, 99)) if high is None else high
    normalized = np.clip((array - low) / max(high - low, 1e-8), 0, 1)
    rgb = matplotlib.colormaps[cmap](normalized)[..., :3]
    Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB").save(path)


def resize_map(values: np.ndarray, size: int = 256,
               resample=Image.Resampling.BICUBIC) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    lo, hi = float(array.min()), float(array.max())
    normalized = (array - lo) / max(hi - lo, 1e-8)
    image = Image.fromarray(np.round(normalized * 65535).astype(np.uint16), mode="I;16")
    resized = np.asarray(image.resize((size, size), resample), dtype=np.float64) / 65535.0
    return resized * (hi - lo) + lo


def patch_energy(values: np.ndarray, patch: int = 16) -> np.ndarray:
    energy = np.mean(values ** 2, axis=0)
    height = energy.shape[0] // patch * patch
    width = energy.shape[1] // patch * patch
    energy = energy[:height, :width]
    return energy.reshape(height // patch, patch, width // patch, patch).mean((1, 3))


def maps_for_luma(luma, model, checkpoint, config, device, border=32):
    bands = swt_subbands(luma, config)
    contexts = np.stack([row[1] for row in bands])
    targets = np.stack([row[2] for row in bands])
    with torch.inference_mode():
        mean, scale = model(
            torch.from_numpy(contexts[:, None]).to(device),
            torch.arange(len(bands), device=device),
        )
    mean = mean.float().cpu().numpy()
    scale = scale.float().cpu().numpy()
    residual = (targets - mean) / scale
    crop = np.s_[:, border:-border, border:-border]
    names = [row[0] for row in bands]
    mean_by_name = {name: mean[index] for index, name in enumerate(names)}
    coefficients = pywt.swt2(luma, config.wavelet, level=config.levels,
                              trim_approx=False, norm=config.norm)
    zero_coefficients, predicted_coefficients = [], []
    for index, (approximation, _) in enumerate(coefficients):
        level = config.levels - index
        zeros = tuple(np.zeros_like(approximation) for _ in range(3))
        predicted = tuple(mean_by_name[f"j{level}_{orientation}"]
                          for orientation in ("H", "V", "D"))
        zero_coefficients.append((approximation, zeros))
        predicted_coefficients.append((approximation, predicted))
    low = pywt.iswt2(zero_coefficients, config.wavelet, norm=config.norm)
    predicted_reconstruction = pywt.iswt2(
        predicted_coefficients, config.wavelet, norm=config.norm)
    return {
        "low": low,
        "observed_high": luma - low,
        "predicted_high": predicted_reconstruction - low,
        "predicted_reconstruction": predicted_reconstruction,
        "scale_rms": np.sqrt(np.mean(scale[crop] ** 2, axis=0)),
        "residual_rms": np.sqrt(np.mean(residual[crop] ** 2, axis=0)),
        "patch_energy": patch_energy(residual[crop]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path,
        default=Path(r"D:\Genimage-Tiny\imagenet_glide\train\ai\GLIDE_1000_200_09_998_glide_00115.png"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "visualization_example_glide")
    args = parser.parse_args()
    sample = args.input
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    d0 = json.loads((ROOT / "config" / "d0_protocol_v1.json").read_text())
    config = CSDPatchConfig(
        resolution=256, wavelet=d0["wavelet"]["family"],
        levels=d0["wavelet"]["levels"], norm=d0["wavelet"]["normalization"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        ROOT / "checkpoints" / "full_map_predictor_checkpoint.pt", device)

    crop, _, _ = center_crop_rgb(sample, 256)
    crop.save(output / "00_input_rgb.png")
    views, processed_rgb = {}, {}
    for factor in (1, 2, 3, 4):
        view = crop
        if factor > 1:
            view = crop.resize((256 // factor, 256 // factor), Image.Resampling.LANCZOS)
            view = view.resize((256, 256), Image.Resampling.LANCZOS)
        processed_rgb[factor] = jpeg_roundtrip(view)
        views[factor] = rgb_to_luma(processed_rgb[factor])
    save_gray(output / "01_luma_q75.png", views[1])
    for factor in (2, 3, 4):
        processed_rgb[factor].save(output / f"0{factor}_nyquist_factor{factor}.png")

    maps = {factor: maps_for_luma(views[factor], model, checkpoint,
                                  config, device) for factor in (1, 2, 3, 4)}
    valid = np.s_[32:-32, 32:-32]
    low_valid = resize_map(maps[1]["low"][valid])
    observed_high_valid = resize_map(maps[1]["observed_high"][valid])
    predicted_high_valid = resize_map(maps[1]["predicted_high"][valid])
    predicted_reconstruction_valid = resize_map(
        maps[1]["predicted_reconstruction"][valid])
    save_gray(output / "05_low_frequency.png", low_valid)
    shared_limit = float(np.percentile(np.abs(np.concatenate([
        maps[1]["observed_high"][valid].ravel(),
        maps[1]["predicted_high"][valid].ravel()])), 99))
    save_signed(output / "06_observed_high_frequency.png",
                observed_high_valid, shared_limit)
    save_signed(output / "07_predicted_high_frequency.png",
                predicted_high_valid, shared_limit)
    save_gray(output / "08_predicted_reconstruction.png",
              predicted_reconstruction_valid)
    save_map(output / "09_predicted_scale.png",
             resize_map(maps[1]["scale_rms"]), "viridis")
    save_map(output / "10_standardized_innovation.png",
             resize_map(maps[1]["residual_rms"]), "magma", 0.0,
             float(np.percentile(maps[1]["residual_rms"], 99)))
    energy_high = max(float(np.percentile(maps[f]["patch_energy"], 99))
                      for f in (1, 2, 3, 4))
    for index, factor in enumerate((1, 2, 3, 4), start=11):
        save_map(output / f"{index:02d}_innovation_energy_factor{factor}.png",
                 resize_map(maps[factor]["patch_energy"], resample=Image.Resampling.NEAREST),
                 "magma", 0.0, energy_high)
    response = maps[4]["patch_energy"] - maps[1]["patch_energy"]
    response_limit = float(np.percentile(np.abs(response), 99))
    normalized = resize_map(response)
    rgb = matplotlib.colormaps["PuOr"](
        np.clip(0.5 + normalized / (2 * max(response_limit, 1e-8)), 0, 1))[..., :3]
    Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB").save(
        output / "15_nyquist_response.png")
    (output / "manifest.json").write_text(json.dumps({
        "sample": str(sample), "factor_views": [1, 2, 3, 4],
        "checkpoint": "full_map_predictor_checkpoint.pt",
        "images_contain_text": False,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
