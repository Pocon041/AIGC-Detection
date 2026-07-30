from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

from cyclo_pilot.data import image_files
from cyclo_pilot.features import FeatureConfig, extract_cycle_and_psd
from cyclo_pilot.phase_c import (
    depthwise_binomial,
    holm_adjust,
    median_bootstrap_interval,
    paired_median_difference_interval,
    psnr,
    robust_reference,
    sign_flip_pvalue,
    z_features,
)


PRIMARY = {
    "up1": {
        "up_block": 1,
        "target": ("cycle_sep16_anti", "cycle_sep16_y"),
        "control": (
            "cycle_sep14_anti",
            "cycle_sep18_anti",
            "cycle_sep14_y",
            "cycle_sep18_y",
        ),
    },
    "up2": {
        "up_block": 2,
        "target": ("cycle_sep16_y",),
        "control": ("cycle_sep14_y", "cycle_sep18_y"),
    },
}
SEPARATIONS = (8, 14, 16, 18, 32)
PSD_FEATURES = (
    "psd_0.0_0.1",
    "psd_0.1_0.2",
    "psd_0.2_0.3",
    "psd_0.3_0.4",
    "psd_0.4_0.5",
    "psd_axial_nyquist",
)
BLEND_CANDIDATES = (0.25, 0.5, 0.75, 1.0)
OUTPUT_BLEND_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute frozen Phase C acute anti-imaging pilot."
    )
    parser.add_argument("--model", type=Path, default=Path("models/sd-vae-ft-mse"))
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\Genimage-Tiny"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase_c"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260728)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_images(
    data_root: Path,
    excluded: set[str],
    seed: int,
) -> tuple[list[Path], list[Path]]:
    source = data_root / "imagenet_ai_0419_biggan" / "train" / "nature"
    paths = [path for path in image_files(source) if str(path) not in excluded]
    random.Random(seed + 303).shuffle(paths)
    if len(paths) < 72:
        raise ValueError(f"Need 72 eligible images, found {len(paths)}")
    return paths[:24], paths[24:72]


def load_batch(
    paths: list[Path],
    device: torch.device,
) -> torch.Tensor:
    arrays = []
    for path in paths:
        with Image.open(path) as source:
            image = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"),
                (256, 256),
                method=Image.Resampling.LANCZOS,
            )
        arrays.append(np.asarray(image, dtype=np.float32) / 127.5 - 1.0)
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device)


def encode_paths(vae, paths: list[Path], batch_size: int) -> torch.Tensor:
    device = next(vae.parameters()).device
    output = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = load_batch(paths[start:start + batch_size], device)
            output.append(
                vae.encode(images, return_dict=True).latent_dist.mode().cpu()
            )
    return torch.cat(output)


def decode_condition(
    vae,
    latents: torch.Tensor,
    batch_size: int,
    strength: float = 0.0,
    up_blocks: tuple[int, ...] = (),
    up3_block_output: bool = False,
) -> torch.Tensor:
    device = next(vae.parameters()).device
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(latents), batch_size):
            handles = []
            for index in up_blocks:
                upsampler = vae.decoder.up_blocks[index].upsamplers[0]

                def pre_hook(_module, inputs, value=strength):
                    return (depthwise_binomial(inputs[0], value),)

                handles.append(upsampler.conv.register_forward_pre_hook(pre_hook))
            if up3_block_output:
                block = vae.decoder.up_blocks[3]

                def output_hook(_module, _inputs, output, value=strength):
                    return depthwise_binomial(output, value)

                handles.append(block.register_forward_hook(output_hook))
            try:
                latent = latents[start:start + batch_size].to(device)
                outputs.append(
                    vae.decode(latent, return_dict=True).sample.float().cpu()
                )
            finally:
                for handle in handles:
                    handle.remove()
    return torch.cat(outputs)


def lpips_values(metric, baseline: torch.Tensor, intervention: torch.Tensor, batch_size: int) -> np.ndarray:
    device = next(metric.parameters()).device
    values = []
    with torch.inference_mode():
        for start in range(0, len(baseline), batch_size):
            values.append(
                metric(
                    baseline[start:start + batch_size].to(device),
                    intervention[start:start + batch_size].to(device),
                )
                .flatten()
                .cpu()
                .numpy()
            )
    return np.concatenate(values)


def tensor_features(tensor: torch.Tensor, desc: str) -> list[dict[str, float]]:
    config = FeatureConfig()
    rows = []
    for image in tqdm(tensor, desc=desc, leave=False):
        array = (
            image[:, 16:-16, 16:-16]
            .permute(1, 2, 0)
            .numpy()
            .astype(np.float32)
        )
        array = np.clip((array + 1.0) / 2.0, 0.0, 1.0)
        rows.append(extract_cycle_and_psd(array, config, SEPARATIONS))
    return rows


def fit_output_match(
    baseline: torch.Tensor,
    intervention_features: list[dict[str, float]],
    baseline_features: list[dict[str, float]],
    psd_reference: dict[str, dict[str, float]],
) -> tuple[float, list[dict[str, object]]]:
    baseline_z = [z_features(row, psd_reference) for row in baseline_features]
    intervention_z = [
        z_features(row, psd_reference) for row in intervention_features
    ]
    target_delta = np.asarray(
        [
            np.median(
                [
                    base[feature] - treated[feature]
                    for base, treated in zip(baseline_z, intervention_z)
                ]
            )
            for feature in PSD_FEATURES
        ]
    )
    audit = []
    for strength in OUTPUT_BLEND_GRID:
        filtered = depthwise_binomial(baseline, strength)
        candidate_features = tensor_features(
            filtered,
            f"PSD output λ={strength:g}",
        )
        candidate_z = [
            z_features(row, psd_reference) for row in candidate_features
        ]
        candidate_delta = np.asarray(
            [
                np.median(
                    [
                        base[feature] - treated[feature]
                        for base, treated in zip(baseline_z, candidate_z)
                    ]
                )
                for feature in PSD_FEATURES
            ]
        )
        mse = float(np.mean((candidate_delta - target_delta) ** 2))
        audit.append(
            {
                "strength": strength,
                "mse": mse,
                "target_psd_delta": target_delta.tolist(),
                "candidate_psd_delta": candidate_delta.tolist(),
            }
        )
    selected = min(audit, key=lambda row: row["mse"])
    return float(selected["strength"]), audit


def aggregate_scores(
    features: list[dict[str, float]],
    reference: dict[str, dict[str, float]],
    specification: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    z_rows = [z_features(row, reference) for row in features]
    target = np.asarray(
        [
            np.mean([row[name] for name in specification["target"]])
            for row in z_rows
        ]
    )
    control = np.asarray(
        [
            np.mean([row[name] for name in specification["control"]])
            for row in z_rows
        ]
    )
    return target, control


def primary_statistics(
    baseline_features,
    intervention_features,
    output_control_features,
    reference,
    specification,
    quality_psnr,
    quality_lpips,
    seed,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    base_target, base_control = aggregate_scores(
        baseline_features, reference, specification
    )
    aa_target, aa_control = aggregate_scores(
        intervention_features, reference, specification
    )
    out_target, out_control = aggregate_scores(
        output_control_features, reference, specification
    )
    selectivity = (base_target - aa_target) - (base_control - aa_control)
    target_drop = base_target - aa_target
    control_drop = base_control - aa_control
    output_target_drop = base_target - out_target
    output_control_drop = base_control - out_control
    output_selectivity = (
        output_target_drop - output_control_drop
    )
    difference = selectivity - output_selectivity
    return (
        {
            "median_delta_selectivity": float(np.median(selectivity)),
            "median_target_drop": float(np.median(target_drop)),
            "median_control_drop": float(np.median(control_drop)),
            "bootstrap_ci95": median_bootstrap_interval(
                selectivity, 5000, seed
            ),
            "one_sided_sign_flip_p": sign_flip_pvalue(
                selectivity, 10000, seed + 1
            ),
            "positive_fraction": float(np.mean(selectivity > 0)),
            "median_psnr_db": float(np.median(quality_psnr)),
            "median_lpips": float(np.median(quality_lpips)),
            "output_control_median_delta_selectivity": float(
                np.median(output_selectivity)
            ),
            "output_control_median_target_drop": float(
                np.median(output_target_drop)
            ),
            "output_control_median_control_drop": float(
                np.median(output_control_drop)
            ),
            "stage_minus_output_control_median": float(
                np.median(difference)
            ),
            "stage_minus_output_control_ci95": (
                paired_median_difference_interval(
                    selectivity,
                    output_selectivity,
                    5000,
                    seed + 2,
                )
            ),
        },
        {
            "selectivity": selectivity,
            "target_drop": target_drop,
            "control_drop": control_drop,
            "output_selectivity": output_selectivity,
        },
    )


def write_report(metrics: dict[str, object], output: Path) -> None:
    lines = [
        "# Frozen Phase C acute anti-imaging results",
        "",
        f"Protocol SHA-256: `{metrics['protocol_sha256']}`",
        f"Selected common blend strength: `{metrics['selected_strength']}`",
        "",
        "| Hypothesis | Target drop | Control drop | Median Δsel | 95% CI | Holm p | Positive | PSNR | LPIPS | PSD-control CI | Go |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in metrics["primary"].items():
        ci = result["bootstrap_ci95"]
        psd_ci = result["stage_minus_output_control_ci95"]
        lines.append(
            f"| {name} | {result['median_target_drop']:+.3f} | "
            f"{result['median_control_drop']:+.3f} | "
            f"{result['median_delta_selectivity']:+.3f} | "
            f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{result['holm_adjusted_p']:.4g} | "
            f"{100 * result['positive_fraction']:.1f}% | "
            f"{result['median_psnr_db']:.2f} | "
            f"{result['median_lpips']:.4f} | "
            f"[{psd_ci[0]:+.3f}, {psd_ci[1]:+.3f}] | "
            f"{'yes' if result['go'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Target drop、control drop 与 Δsel 均分别取配对样本中位数；"
            "一般情况下 median(a−b) 不等于 median(a)−median(b)。",
            "",
            "## Decision",
            "",
            (
                "**GO:** at least one preregistered upsampler passed every "
                "frozen causal-screening condition."
                if metrics["matched_decoder_training_authorized"]
                else
                "**NO-GO:** neither preregistered upsampler passed every "
                "frozen condition. Matched decoder training and Polyphase "
                "MAE remain unauthorized."
            ),
            "",
            "This intervention concerns one representative VAE and does not "
            "establish cross-decoder or dataset-level generality.",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = Path(__file__).with_name("phase_c_protocol_v1.json")
    weight_path = args.model / "diffusion_pytorch_model.safetensors"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if sha256(weight_path) != protocol["model"]["weight_sha256"]:
        raise RuntimeError("VAE weight hash does not match frozen protocol")

    phase_b = json.loads(
        Path("outputs/stage_mapping/metrics.json").read_text(encoding="utf-8")
    )
    excluded = set(phase_b["selected_images"])
    discovery_paths, test_paths = split_images(
        args.data_root, excluded, args.seed
    )
    manifest = pd.DataFrame(
        [
            *({"path": str(path), "split": "baseline_discovery"} for path in discovery_paths),
            *({"path": str(path), "split": "intervention_test"} for path in test_paths),
        ]
    )
    manifest.to_csv(args.output / "manifest.csv", index=False)

    from diffusers import AutoencoderKL
    import lpips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKL.from_pretrained(
        args.model, local_files_only=True
    ).to(device=device, dtype=torch.float32)
    vae.eval().requires_grad_(False)
    lpips_metric = lpips.LPIPS(net="alex").to(device).eval()
    lpips_metric.requires_grad_(False)

    started = time.perf_counter()
    discovery_latents = encode_paths(vae, discovery_paths, args.batch_size)
    baseline_discovery = decode_condition(
        vae, discovery_latents, args.batch_size
    )
    strength_audit = []
    selected_strength = None
    for strength in BLEND_CANDIDATES:
        row = {"strength": strength, "stages": {}}
        passes = True
        for name, specification in PRIMARY.items():
            treated = decode_condition(
                vae,
                discovery_latents,
                args.batch_size,
                strength,
                (specification["up_block"],),
            )
            stage_psnr = psnr(baseline_discovery, treated)
            stage_lpips = lpips_values(
                lpips_metric, baseline_discovery, treated, args.batch_size
            )
            summary = {
                "median_psnr_db": float(np.median(stage_psnr)),
                "median_lpips": float(np.median(stage_lpips)),
            }
            summary["passes"] = (
                summary["median_psnr_db"] >= 30.0
                and summary["median_lpips"] <= 0.05
            )
            passes &= summary["passes"]
            row["stages"][name] = summary
        row["common_pass"] = bool(passes)
        strength_audit.append(row)
        if passes:
            selected_strength = strength
    if selected_strength is None:
        raise RuntimeError(
            "No non-zero frozen filter strength passes discovery quality"
        )

    discovery_outputs = {"baseline": baseline_discovery}
    for name, specification in PRIMARY.items():
        discovery_outputs[name] = decode_condition(
            vae,
            discovery_latents,
            args.batch_size,
            selected_strength,
            (specification["up_block"],),
        )
    discovery_features = {
        name: tensor_features(tensor, f"discovery {name}")
        for name, tensor in discovery_outputs.items()
    }
    cycle_names = sorted(
        {
            feature
            for specification in PRIMARY.values()
            for field in ("target", "control")
            for feature in specification[field]
        }
    )
    cycle_reference = robust_reference(
        discovery_features["baseline"], cycle_names
    )
    psd_reference = robust_reference(
        discovery_features["baseline"], PSD_FEATURES
    )
    output_strengths = {}
    output_match_audit = {}
    for name in PRIMARY:
        selected, audit = fit_output_match(
            baseline_discovery,
            discovery_features[name],
            discovery_features["baseline"],
            psd_reference,
        )
        output_strengths[name] = selected
        output_match_audit[name] = audit

    test_latents = encode_paths(vae, test_paths, args.batch_size)
    baseline_test = decode_condition(vae, test_latents, args.batch_size)
    test_outputs = {"baseline": baseline_test}
    for name, specification in PRIMARY.items():
        test_outputs[name] = decode_condition(
            vae,
            test_latents,
            args.batch_size,
            selected_strength,
            (specification["up_block"],),
        )
        test_outputs[f"output_control_{name}"] = depthwise_binomial(
            baseline_test, output_strengths[name]
        )
    test_outputs["all_upsamplers"] = decode_condition(
        vae,
        test_latents,
        args.batch_size,
        selected_strength,
        (0, 1, 2),
    )
    test_outputs["up3_block"] = decode_condition(
        vae,
        test_latents,
        args.batch_size,
        selected_strength,
        (),
        up3_block_output=True,
    )
    test_features = {
        name: tensor_features(tensor, f"test {name}")
        for name, tensor in test_outputs.items()
    }
    pd.DataFrame(
        [
            {"path": str(path), "condition": condition, **features}
            for condition, rows in discovery_features.items()
            for path, features in zip(discovery_paths, rows)
        ]
    ).to_csv(args.output / "discovery_features.csv", index=False)
    pd.DataFrame(
        [
            {"path": str(path), "condition": condition, **features}
            for condition, rows in test_features.items()
            for path, features in zip(test_paths, rows)
        ]
    ).to_csv(args.output / "test_features.csv", index=False)

    primary_results = {}
    selectivity_arrays = {}
    raw_pvalues = {}
    for index, (name, specification) in enumerate(PRIMARY.items()):
        quality_psnr = psnr(baseline_test, test_outputs[name])
        quality_lpips = lpips_values(
            lpips_metric,
            baseline_test,
            test_outputs[name],
            args.batch_size,
        )
        result, component_arrays = primary_statistics(
            test_features["baseline"],
            test_features[name],
            test_features[f"output_control_{name}"],
            cycle_reference,
            specification,
            quality_psnr,
            quality_lpips,
            args.seed + 1000 * (index + 1),
        )
        primary_results[name] = result
        selectivity_arrays[name] = component_arrays
        raw_pvalues[name] = result["one_sided_sign_flip_p"]
    adjusted = holm_adjust(raw_pvalues)
    for name, result in primary_results.items():
        result["holm_adjusted_p"] = adjusted[name]
        result["go_components"] = {
            "holm_p": adjusted[name] < 0.05,
            "bootstrap": result["bootstrap_ci95"][0] > 0,
            "positive_fraction": result["positive_fraction"] >= 0.6,
            "quality_psnr": result["median_psnr_db"] >= 30.0,
            "quality_lpips": result["median_lpips"] <= 0.05,
            "psd_control": (
                result["stage_minus_output_control_ci95"][0] > 0
            ),
        }
        result["go"] = all(result["go_components"].values())

    metrics = {
        "protocol_sha256": sha256(protocol_path),
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "discovery_count": len(discovery_paths),
        "test_count": len(test_paths),
        "selected_strength": selected_strength,
        "strength_audit": strength_audit,
        "cycle_reference": cycle_reference,
        "psd_reference": psd_reference,
        "output_control_strengths": output_strengths,
        "output_match_audit": output_match_audit,
        "primary": primary_results,
        "matched_decoder_training_authorized": any(
            result["go"] for result in primary_results.values()
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    score_frame = pd.DataFrame(
        {
            "path": [str(path) for path in test_paths],
            **{
                f"{component}_{name}": values[component]
                for name, values in selectivity_arrays.items()
                for component in values
            },
        }
    )
    score_frame.to_csv(args.output / "paired_scores.csv", index=False)

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.boxplot(
        [selectivity_arrays[name]["selectivity"] for name in PRIMARY],
        tick_labels=list(PRIMARY),
        showfliers=False,
    )
    rng = np.random.default_rng(args.seed)
    for index, name in enumerate(PRIMARY, start=1):
        values = selectivity_arrays[name]["selectivity"]
        axis.scatter(
            index + rng.uniform(-0.08, 0.08, len(values)),
            values,
            s=13,
            alpha=0.55,
        )
    axis.axhline(0, color="black", linestyle="--", linewidth=1)
    axis.set_ylabel("paired Δ selectivity")
    axis.set_title("Frozen Phase C primary endpoints")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output / "primary_selectivity.png", dpi=180)
    plt.close(figure)
    write_report(metrics, args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
