from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.signal import resample_poly
from tqdm import trange

from cyclo_pilot.features import FeatureConfig, extract_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Level-1 analytic multirate sanity check."
    )
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--low-size", type=int, default=64)
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/multirate_sanity"),
    )
    return parser.parse_args()


def stationary_texture(
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    channels = []
    frequency = np.fft.fftfreq(size)
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    radius = np.sqrt(fx**2 + fy**2)
    spectral_envelope = 1.0 / np.sqrt(1.0 + (radius / 0.12) ** 2)
    for _ in range(3):
        noise = rng.normal(size=(size, size))
        spectrum = np.fft.fft2(noise) * spectral_envelope
        texture = np.fft.ifft2(spectrum).real
        texture = (texture - texture.mean()) / (texture.std() + 1e-8)
        channels.append(texture)
    image = np.stack(channels, axis=-1)
    return np.clip(0.5 + 0.15 * image, 0.0, 1.0).astype(np.float32)


def upsample_methods(
    image: np.ndarray,
    factor: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    nearest = np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)
    bilinear = zoom(
        image,
        zoom=(factor, factor, 1),
        order=1,
        mode="reflect",
        prefilter=False,
    )
    kaiser = resample_poly(
        image,
        up=factor,
        down=1,
        axis=0,
        window=("kaiser", 12.0),
        padtype="line",
    )
    kaiser = resample_poly(
        kaiser,
        up=factor,
        down=1,
        axis=1,
        window=("kaiser", 12.0),
        padtype="line",
    )
    nearest_scrambled = np.empty_like(nearest, dtype=np.float32)
    for channel in range(3):
        spectrum = np.fft.fft2(nearest[:, :, channel])
        random_spectrum = np.fft.fft2(rng.normal(size=nearest.shape[:2]))
        phase_unit = random_spectrum / np.maximum(
            np.abs(random_spectrum),
            1e-12,
        )
        phase_unit[0, 0] = spectrum[0, 0] / max(
            abs(spectrum[0, 0]),
            1e-12,
        )
        nearest_scrambled[:, :, channel] = np.fft.ifft2(
            np.abs(spectrum) * phase_unit
        ).real
    return {
        "nearest": np.clip(nearest, 0.0, 1.0).astype(np.float32),
        "nearest_phase_scrambled": nearest_scrambled,
        "bilinear": np.clip(bilinear, 0.0, 1.0).astype(np.float32),
        "kaiser_bandlimited": np.clip(kaiser, 0.0, 1.0).astype(np.float32),
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    config = FeatureConfig()
    rows: list[dict[str, float | int | str]] = []
    target_period = args.factor
    target_names = [
        f"cyc_arch_p{target_period}_{orientation}_rgb_q90mean"
        for orientation in ("x", "y", "diag", "anti")
    ]
    for sample in trange(args.samples, desc="multirate sanity"):
        low = stationary_texture(args.low_size, rng)
        for method, image in upsample_methods(low, args.factor, rng).items():
            features = extract_features(image, config)
            target_score = max(features[name] for name in target_names)
            rows.append(
                {
                    "sample": sample,
                    "method": method,
                    "target_period": target_period,
                    "target_cycle_q90": target_score,
                    "psd_high": features["psd_0.4_0.5"],
                    "residual_abs_mean": features["residual_abs_mean"],
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "multirate_features.csv", index=False)
    summary = {
        method: {
            column: {
                "median": float(subset[column].median()),
                "q25": float(subset[column].quantile(0.25)),
                "q75": float(subset[column].quantile(0.75)),
            }
            for column in (
                "target_cycle_q90",
                "psd_high",
                "residual_abs_mean",
            )
        }
        for method, subset in frame.groupby("method")
    }
    (args.output / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    methods = [
        "nearest",
        "nearest_phase_scrambled",
        "bilinear",
        "kaiser_bandlimited",
    ]
    for axis, column, title in (
        (axes[0], "target_cycle_q90", f"period-{target_period} coherence"),
        (axes[1], "psd_high", "high-band PSD ratio"),
    ):
        axis.boxplot(
            [
                frame.loc[frame["method"] == method, column]
                for method in methods
            ],
            tick_labels=methods,
            showfliers=False,
        )
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output / "multirate_comparison.png", dpi=180)
    plt.close(figure)

    lines = [
        "# Analytic multirate sanity check",
        "",
        "同一批平稳随机纹理经过三种四倍上采样，随后使用与主 pilot "
        "相同的循环相干性估计器。",
        "",
        "| Method | Period-4 coherence median | High-band PSD median |",
        "|---|---:|---:|",
    ]
    for method in methods:
        lines.append(
            f"| {method} | "
            f"{summary[method]['target_cycle_q90']['median']:.4f} | "
            f"{summary[method]['psd_high']['median']:.4f} |"
        )
    lines.extend(
        [
            "",
            "该实验只验证多速率机制可以改变循环统计，不证明真实生成图中的"
            "信号来自 decoder。",
            "",
        ]
    )
    (args.output / "report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
