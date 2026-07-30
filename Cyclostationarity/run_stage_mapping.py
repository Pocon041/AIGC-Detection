from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

from cyclo_pilot.data import image_files
from cyclo_pilot.stage_mapping import (
    candidate_readout,
    family_jaccards,
    frozen_probe_specs,
    localized_probe,
    map_correlations,
    response_power,
    stable_frequency_family,
    stage_module,
)


STAGES = (
    "mid_block",
    "up_blocks.0",
    "up_blocks.1",
    "up_blocks.2",
    "up_blocks.3",
)
EPSILONS = (1e-3, 3e-3, 1e-2)
SEPARATIONS = tuple(range(2, 33, 2))
ARCHITECTURE_SEPARATIONS = {4, 8, 16, 32}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen Phase B decoder Stage-frequency mapping."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/sd-vae-ft-mse"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\Genimage-Tiny"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/stage_mapping"),
    )
    parser.add_argument("--latents", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--dtype",
        choices=("float16", "float32"),
        default="float16",
    )
    parser.add_argument("--seed", type=int, default=20260728)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_images(
    root: Path,
    count: int,
    seed: int,
) -> list[Path]:
    source = root / "imagenet_ai_0419_biggan" / "train" / "nature"
    paths = image_files(source)
    if len(paths) < count:
        raise ValueError(f"Only {len(paths)} images found in {source}")
    random.Random(seed).shuffle(paths)
    return paths[:count]


def image_tensor(
    path: Path,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.fit(
            ImageOps.exif_transpose(source).convert("RGB"),
            (resolution, resolution),
            method=Image.Resampling.LANCZOS,
        )
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1)[None].to(
        device=device,
        dtype=dtype,
    )


def capture_activations(
    vae,
    latent: torch.Tensor,
) -> dict[str, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}
    handles = []
    for name in STAGES:
        module = stage_module(vae.decoder, name)

        def hook(_module, _inputs, output, stage_name=name):
            captured[stage_name] = output.detach()

        handles.append(module.register_forward_hook(hook))
    try:
        vae.decode(latent, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    missing = set(STAGES) - set(captured)
    if missing:
        raise RuntimeError(f"Failed to capture stages: {sorted(missing)}")
    return captured


def decode_with_additions(
    vae,
    latent: torch.Tensor,
    stage_name: str,
    additions: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    module = stage_module(vae.decoder, stage_name)
    outputs: list[torch.Tensor] = []
    for start in range(0, len(additions), batch_size):
        chunk = additions[start: start + batch_size]

        def hook(_module, _inputs, output):
            if output.shape != chunk.shape:
                raise RuntimeError(
                    f"Hook shape {tuple(output.shape)} != "
                    f"addition shape {tuple(chunk.shape)}"
                )
            return output + chunk

        handle = module.register_forward_hook(hook)
        try:
            repeated = latent.repeat(len(chunk), 1, 1, 1)
            decoded = vae.decode(repeated, return_dict=True).sample
            outputs.append(decoded.detach().float().cpu())
        finally:
            handle.remove()
    return torch.cat(outputs)


def response_rows_for_stage(
    vae,
    latent: torch.Tensor,
    activation: torch.Tensor,
    stage_name: str,
    latent_index: int,
    batch_size: int,
) -> tuple[list[dict[str, object]], dict[float, list[np.ndarray]]]:
    if activation.shape[0] != 1:
        raise ValueError("This pilot processes one latent at a time")
    rms = float(torch.sqrt(torch.mean(activation.float() ** 2)).item())
    probes = [
        torch.from_numpy(
            localized_probe(
                tuple(activation.shape[1:]),
                spec,
            )
        ).to(device=activation.device, dtype=activation.dtype)
        for spec in frozen_probe_specs()
    ]
    additions: list[torch.Tensor] = []
    labels: list[tuple[int, float, int, float]] = []
    for probe_index, probe in enumerate(probes):
        for epsilon in EPSILONS:
            absolute_epsilon = epsilon * rms
            for sign in (1, -1):
                additions.append(sign * absolute_epsilon * probe)
                labels.append(
                    (probe_index, epsilon, sign, absolute_epsilon)
                )
    stacked = torch.stack(additions)
    decoded = decode_with_additions(
        vae,
        latent,
        stage_name,
        stacked,
        batch_size,
    )
    paired: dict[tuple[int, float], dict[int, tuple[torch.Tensor, float]]] = (
        defaultdict(dict)
    )
    for output, label in zip(decoded, labels):
        probe_index, epsilon, sign, absolute_epsilon = label
        paired[(probe_index, epsilon)][sign] = (
            output,
            absolute_epsilon,
        )

    rows: list[dict[str, object]] = []
    maps: dict[float, list[np.ndarray]] = defaultdict(list)
    specs = frozen_probe_specs()
    for (probe_index, epsilon), signs in paired.items():
        plus, absolute_epsilon = signs[1]
        minus, _ = signs[-1]
        response = ((plus - minus) / (2.0 * absolute_epsilon)).numpy()
        power = response_power(response)
        maps[epsilon].append(power)
        values = candidate_readout(power, SEPARATIONS, radius=1)
        spec = specs[probe_index]
        rows.append(
            {
                "stage": stage_name,
                "latent": latent_index,
                "probe": probe_index,
                "probe_channel_fraction": spec.channel_fraction,
                "probe_center_y": spec.center_y,
                "probe_center_x": spec.center_x,
                "probe_orientation": spec.orientation,
                "probe_phase": spec.phase,
                "epsilon": epsilon,
                "activation_rms": rms,
                "response_rms": float(np.sqrt(np.mean(response**2))),
                **{f"value_{key}": value for key, value in values.items()},
            }
        )
    return rows, maps


def architecture_intersection(family: list[str]) -> list[str]:
    return [
        key for key in family
        if int(key.split("_", 1)[0].removeprefix("sep"))
        in ARCHITECTURE_SEPARATIONS
    ]


def analyze_stage(
    stage_rows: list[dict[str, object]],
    maps_by_epsilon: dict[float, list[np.ndarray]],
) -> tuple[dict[str, object], dict[float, np.ndarray]]:
    averaged_maps = {
        epsilon: np.mean(maps, axis=0)
        for epsilon, maps in maps_by_epsilon.items()
    }
    families, stable = stable_frequency_family(
        stage_rows,
        EPSILONS,
        top_fraction=0.25,
        probability_threshold=0.6,
    )
    correlations = map_correlations(averaged_maps)
    minimum_correlation = min(correlations.values())
    intersection = architecture_intersection(stable)
    value_keys = sorted(
        key for key in stage_rows[0] if key.startswith("value_")
    )
    mean_values = {
        key.removeprefix("value_"): float(
            np.mean([float(row[key]) for row in stage_rows])
        )
        for key in value_keys
    }
    top_candidates = sorted(
        mean_values,
        key=mean_values.get,
        reverse=True,
    )[:10]
    supported = bool(intersection) and minimum_correlation >= 0.9
    return (
        {
            "response_count": len(stage_rows),
            "epsilon_map_correlations": correlations,
            "minimum_epsilon_map_correlation": minimum_correlation,
            "families_by_epsilon": families,
            "family_jaccards": family_jaccards(families),
            "stable_family": stable,
            "architecture_intersection": intersection,
            "top_mean_candidates": [
                {"candidate": key, "mean_power": mean_values[key]}
                for key in top_candidates
            ],
            "mapping_supported": supported,
        },
        averaged_maps,
    )


def save_plot(
    stage_maps: dict[str, dict[float, np.ndarray]],
    output: Path,
) -> None:
    figure, axes = plt.subplots(
        len(STAGES),
        len(EPSILONS),
        figsize=(10.5, 3.1 * len(STAGES)),
        squeeze=False,
    )
    for row, stage in enumerate(STAGES):
        for column, epsilon in enumerate(EPSILONS):
            power = stage_maps[stage][epsilon]
            view = np.log10(power + 1e-14)
            axes[row, column].imshow(
                view,
                cmap="magma",
                vmin=np.quantile(view, 0.05),
                vmax=np.quantile(view, 0.995),
            )
            axes[row, column].set_title(
                f"{stage}, ε={epsilon:g}",
                fontsize=9,
            )
            axes[row, column].axis("off")
    figure.tight_layout()
    figure.savefig(output / "stage_frequency_maps.png", dpi=180)
    plt.close(figure)


def write_report(metrics: dict[str, object], output: Path) -> None:
    lines = [
        "# Frozen Phase B Stage-frequency mapping",
        "",
        f"Protocol SHA-256: `{metrics['protocol_sha256']}`",
        f"Weight SHA-256: `{metrics['weight_sha256']}`",
        "",
        "该实验只映射一个代表性 Stable Diffusion VAE 的局部响应，不能外推到"
        "全部生成器。",
        "",
        "| Stage | Min ε-map corr | Stable candidates | Architecture overlap | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, result in metrics["stages"].items():
        lines.append(
            f"| {stage} | "
            f"{result['minimum_epsilon_map_correlation']:.4f} | "
            f"{len(result['stable_family'])} | "
            f"{len(result['architecture_intersection'])} | "
            f"{'yes' if result['mapping_supported'] else 'no'} |"
        )
    lines.extend(["", "## Stage families", ""])
    for stage, result in metrics["stages"].items():
        stable = ", ".join(result["stable_family"]) or "none"
        overlap = ", ".join(result["architecture_intersection"]) or "none"
        lines.extend(
            [
                f"### {stage}",
                "",
                f"- Stable family: {stable}",
                f"- Frozen architecture overlap: {overlap}",
                "- Pairwise epsilon-map correlations: "
                + ", ".join(
                    f"{key}={value:.4f}"
                    for key, value in result[
                        "epsilon_map_correlations"
                    ].items()
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Decision",
            "",
            (
                "**Phase C acute intervention is permitted by the frozen "
                "mapping gate.** This is still not a causal result."
                if metrics["phase_c_mapping_gate"]
                else
                "**Phase C is not permitted:** no stage passed the frozen "
                "stable-frequency mapping gate."
            ),
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.latents != 4 or args.resolution != 256:
        raise ValueError(
            "The frozen Phase B protocol requires --latents 4 "
            "and --resolution 256"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = Path(__file__).with_name("phase_b_protocol_v1.json")
    weight_path = args.model / "diffusion_pytorch_model.safetensors"
    actual_weight_hash = sha256(weight_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected_weight_hash = protocol["model"]["weight_sha256"]
    if actual_weight_hash != expected_weight_hash:
        raise RuntimeError(
            f"Weight hash mismatch: {actual_weight_hash} != "
            f"{expected_weight_hash}"
        )

    from diffusers import AutoencoderKL

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "float16" and device.type != "cuda":
        raise ValueError("float16 mapping requires CUDA")
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    vae = AutoencoderKL.from_pretrained(
        args.model,
        local_files_only=True,
    ).to(device=device, dtype=dtype)
    vae.eval()
    vae.requires_grad_(False)

    selected = select_images(args.data_root, args.latents, args.seed)
    all_rows: list[dict[str, object]] = []
    all_maps: dict[str, dict[float, list[np.ndarray]]] = {
        stage: defaultdict(list) for stage in STAGES
    }
    activation_shapes: dict[str, list[list[int]]] = defaultdict(list)
    started = time.perf_counter()
    with torch.inference_mode():
        for latent_index, path in enumerate(
            tqdm(selected, desc="Phase B latents")
        ):
            image = image_tensor(path, args.resolution, device, dtype)
            latent = vae.encode(image, return_dict=True).latent_dist.mode()
            activations = capture_activations(vae, latent)
            for stage in STAGES:
                activation_shapes[stage].append(
                    list(activations[stage].shape)
                )
                rows, maps = response_rows_for_stage(
                    vae,
                    latent,
                    activations[stage],
                    stage,
                    latent_index,
                    args.batch_size,
                )
                all_rows.extend(rows)
                for epsilon, values in maps.items():
                    all_maps[stage][epsilon].extend(values)

    frame = pd.DataFrame(all_rows)
    frame.to_csv(args.output / "candidate_responses.csv", index=False)
    stage_results: dict[str, object] = {}
    averaged_stage_maps: dict[str, dict[float, np.ndarray]] = {}
    for stage in STAGES:
        stage_rows = [
            row for row in all_rows if row["stage"] == stage
        ]
        result, averaged = analyze_stage(stage_rows, all_maps[stage])
        result["activation_shapes"] = activation_shapes[stage]
        result["mean_activation_rms"] = float(
            frame[frame["stage"] == stage]["activation_rms"].mean()
        )
        stage_results[stage] = result
        averaged_stage_maps[stage] = averaged

    metrics: dict[str, object] = {
        "protocol_sha256": sha256(protocol_path),
        "weight_sha256": actual_weight_hash,
        "device": str(device),
        "dtype": str(dtype),
        "selected_images": [str(path) for path in selected],
        "runtime_seconds": time.perf_counter() - started,
        "stages": stage_results,
        "phase_c_mapping_gate": any(
            result["mapping_supported"]
            for result in stage_results.values()
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    arrays = {
        f"{stage.replace('.', '_')}_eps{epsilon:g}": array
        for stage, maps in averaged_stage_maps.items()
        for epsilon, array in maps.items()
    }
    np.savez_compressed(args.output / "averaged_response_maps.npz", **arrays)
    save_plot(averaged_stage_maps, args.output)
    write_report(metrics, args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
