from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_cise_p3_dev as p3
import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral import (
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_residual_features,
    conditional_target_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.heteroscedastic_spectral import (
    HeteroscedasticSpectralMLP,
    heteroscedastic_objective,
    multiphase_conditional_tokens,
)
from cyclo_pilot.pivot import worst_source_quantile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CISE-P4 development."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p4_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p4_dev")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        (
            "heteroscedastic_operator_code",
            "heteroscedastic_operator_code_sha256",
        ),
        ("conditional_token_code", "conditional_token_code_sha256"),
        ("shared_scoring_code", "shared_scoring_code_sha256"),
        ("codec_code", "codec_code_sha256"),
        ("real_metadata", "real_metadata_sha256"),
        ("genimage_train_metadata", "genimage_train_metadata_sha256"),
        (
            "genimage_development_metadata",
            "genimage_development_metadata_sha256",
        ),
        ("dda_development_metadata", "dda_development_metadata_sha256"),
        (
            "chameleon_development_metadata",
            "chameleon_development_metadata_sha256",
        ),
        ("p1_real_scores", "p1_real_scores_sha256"),
        ("p1_genimage_scores", "p1_genimage_scores_sha256"),
        ("p1_dda_scores", "p1_dda_scores_sha256"),
        (
            "p1_chameleon_development_scores",
            "p1_chameleon_development_scores_sha256",
        ),
        ("p3_protocol", "p3_protocol_sha256"),
        ("p3_development_metrics", "p3_development_metrics_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        actual = sha256(path).lower()
        expected = str(parent[hash_key]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent changed: {path}: "
                f"{actual} != {expected}"
            )


def _multiphase_one(
    item: tuple[str, int],
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    path, resolution = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return multiphase_conditional_tokens(luma)


def extract_multiphase(
    paths: list[str],
    resolution: int,
    workers: int,
    label: str,
) -> list[list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]]:
    items = [(path, resolution) for path in paths]
    output = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, tokens in enumerate(
            executor.map(_multiphase_one, items), 1
        ):
            output.append(tokens)
            if index % 64 == 0 or index == len(items):
                print(
                    f"  {label}: {index}/{len(items)} multiphase images",
                    flush=True,
                )
    return output


def flatten_tokens(
    images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
) -> tuple[np.ndarray, np.ndarray]:
    phases = [phase for image in images for phase in image]
    context = np.concatenate([phase[0] for phase in phases])
    target = np.concatenate([phase[1] for phase in phases])
    return context, target


def predict_array(
    model: HeteroscedasticSpectralMLP,
    context_z: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    mean_output = []
    scale_output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(context_z), batch_size):
            values = torch.from_numpy(
                context_z[start : start + batch_size].astype(np.float32)
            ).to(device)
            mean, scale = model(values)
            mean_output.append(mean.cpu().numpy().astype(np.float64))
            scale_output.append(scale.cpu().numpy().astype(np.float64))
    return np.concatenate(mean_output), np.concatenate(scale_output)


def train_predictor(
    reference_images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    protocol: dict[str, object],
    device: torch.device,
) -> tuple[
    HeteroscedasticSpectralMLP,
    dict[str, np.ndarray],
    list[dict[str, float]],
]:
    context, target = flatten_tokens(reference_images)
    context_center = np.mean(context, axis=0)
    context_scale = np.maximum(np.std(context, axis=0), 1e-6)
    target_center, target_scale = p3.robust_fit(target)
    x = np.clip(
        (context - context_center[None, :])
        / context_scale[None, :],
        -8,
        8,
    )
    y = (target - target_center[None, :]) / target_scale[None, :]
    baseline_scale = np.maximum(np.std(y, axis=0), 1e-3)

    config = protocol["conditional_predictor"]
    model = HeteroscedasticSpectralMLP(
        context_dim=len(conditional_context_names()),
        hidden_dim=96,
        target_dim=len(conditional_target_names()),
        scale_minimum=0.05,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    x_tensor = torch.from_numpy(x.astype(np.float32)).to(device)
    y_tensor = torch.from_numpy(y.astype(np.float32)).to(device)
    batch_size = int(config["batch_size"])
    history = []
    model.train()
    for epoch in range(int(config["epochs"])):
        permutation = torch.randperm(len(x_tensor), device=device)
        totals = np.zeros(3, dtype=np.float64)
        count = 0
        for start in range(0, len(x_tensor), batch_size):
            index = permutation[start : start + batch_size]
            mean, scale = model(x_tensor[index])
            total, nll, mean_loss = heteroscedastic_objective(
                y_tensor[index],
                mean,
                scale,
                mean_loss_weight=0.1,
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            values = np.asarray(
                (
                    float(total.detach()),
                    float(nll.detach()),
                    float(mean_loss.detach()),
                )
            )
            totals += values * len(index)
            count += len(index)
        averages = totals / count
        history.append(
            {
                "total": float(averages[0]),
                "nll": float(averages[1]),
                "mean_loss": float(averages[2]),
            }
        )
        print(
            f"  P4 epoch {epoch + 1:02d}/{config['epochs']}: "
            f"total={averages[0]:.6f} "
            f"NLL={averages[1]:.6f} "
            f"mean={averages[2]:.6f}",
            flush=True,
        )

    mean, scale = predict_array(model, x, device)
    raw_residual = (y - mean) / scale
    residual_center, residual_scale = p3.robust_fit(raw_residual)
    transforms = {
        "context_center": context_center,
        "context_scale": context_scale,
        "target_center": target_center,
        "target_scale": target_scale,
        "baseline_scale": baseline_scale,
        "residual_center": residual_center,
        "residual_scale": residual_scale,
    }
    return model, transforms, history


def predictor_gate(
    calibration_images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    protocol: dict[str, object],
) -> dict[str, object]:
    context, target = flatten_tokens(calibration_images)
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
    mean, scale = predict_array(model, context_z, device)
    conditional_mse = np.mean((target_z - mean) ** 2, axis=0)
    unconditional_mse = np.mean(target_z**2, axis=0)
    mean_improvement = 1.0 - float(
        np.mean(conditional_mse) / np.mean(unconditional_mse)
    )
    mean_improved = conditional_mse < unconditional_mse

    conditional_nll = 0.5 * np.mean(
        ((target_z - mean) / scale) ** 2 + 2.0 * np.log(scale),
        axis=0,
    )
    baseline_scale = transforms["baseline_scale"]
    unconditional_nll = 0.5 * np.mean(
        (target_z / baseline_scale[None, :]) ** 2
        + 2.0 * np.log(baseline_scale[None, :]),
        axis=0,
    )
    nll_improvement = float(
        (
            np.mean(unconditional_nll) - np.mean(conditional_nll)
        )
        / max(abs(float(np.mean(unconditional_nll))), 1e-6)
    )
    raw_residual = (target_z - mean) / scale
    residual_second_moment = np.mean(raw_residual**2, axis=0)
    calibrated_targets = int(
        np.sum(
            (residual_second_moment >= 0.5)
            & (residual_second_moment <= 2.0)
        )
    )
    scale_saturation = float(np.mean(scale > 5.0))
    config = protocol["predictor_gate"]
    passed = (
        mean_improvement
        >= float(
            config[
                "conditional_mean_relative_mse_improvement_at_least"
            ]
        )
        and int(np.sum(mean_improved))
        >= int(config["mean_targets_improved_at_least"])
        and nll_improvement
        >= float(
            config[
                "conditional_nll_relative_improvement_at_least"
            ]
        )
        and calibrated_targets
        >= int(
            config[
                "targets_with_residual_second_moment_between_0.5_and_2.0_at_least"
            ]
        )
        and scale_saturation
        <= float(config["predicted_scale_above_5_fraction_at_most"])
    )
    return {
        "passed": passed,
        "mean_relative_mse_improvement": mean_improvement,
        "conditional_mse": conditional_mse.tolist(),
        "unconditional_mse": unconditional_mse.tolist(),
        "mean_targets_improved": int(np.sum(mean_improved)),
        "conditional_nll": conditional_nll.tolist(),
        "unconditional_nll": unconditional_nll.tolist(),
        "conditional_nll_relative_improvement": nll_improvement,
        "residual_second_moment": residual_second_moment.tolist(),
        "calibrated_targets": calibrated_targets,
        "predicted_scale_above_5_fraction": scale_saturation,
    }


def images_to_features(
    images: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ],
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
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
    mean, scale = predict_array(model, context_z, device)
    raw_residual = (target_z - mean) / scale
    residual = (
        raw_residual - transforms["residual_center"][None, :]
    ) / transforms["residual_scale"][None, :]
    phase_rows = []
    offset = 0
    for phase, length in zip(phases, lengths, strict=True):
        phase_rows.append(
            conditional_residual_features(
                residual[offset : offset + length], phase[2]
            )
        )
        offset += length
    phase_array = np.stack(phase_rows).reshape(len(images), 4, -1)
    return np.mean(phase_array, axis=1)


def extract_image_features(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    resolution: int,
    workers: int,
    model: HeteroscedasticSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    preloaded: list[
        list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    ]
    | None = None,
) -> pd.DataFrame:
    cache = output / f"{name}_features.csv"
    if cache.exists():
        print(f"Loading cached P4 {name}: {cache}", flush=True)
        frame = pd.read_csv(cache)
        if frame["path"].astype(str).tolist() != (
            metadata["path"].astype(str).tolist()
        ):
            raise RuntimeError(f"{name} cached path order changed")
        return frame
    rows = []
    chunk_size = 16
    paths = metadata["path"].astype(str).tolist()
    for start in range(0, len(metadata), chunk_size):
        stop = min(start + chunk_size, len(metadata))
        images = (
            preloaded[start:stop]
            if preloaded is not None
            else extract_multiphase(
                paths[start:stop],
                resolution,
                workers,
                f"{name} {start}:{stop}",
            )
        )
        rows.append(
            images_to_features(images, model, transforms, device)
        )
        if stop % 128 == 0 or stop == len(metadata):
            print(
                f"  {name}: {stop}/{len(metadata)} image features",
                flush=True,
            )
    frame = metadata.reset_index(drop=True).copy()
    frame = pd.concat(
        [
            frame,
            pd.DataFrame(
                np.concatenate(rows),
                columns=conditional_residual_feature_names(),
            ),
        ],
        axis=1,
    )
    frame.to_csv(cache, index=False)
    return frame


def apply_projection(
    frame: pd.DataFrame,
    feature_names: list[str],
    projection: dict[str, object],
) -> pd.DataFrame:
    output = p3.apply_conditional_score(
        frame, feature_names, projection
    )
    return output.rename(columns={"S_condlocal": "S_condscale"})


def add_tail_and_fuse(
    frame: pd.DataFrame, tail_path: Path
) -> pd.DataFrame:
    tail = pd.read_csv(tail_path, usecols=["path", "S_tail"])
    tail["_key"] = tail["path"].astype(str).str.lower()
    if tail["_key"].duplicated().any():
        raise RuntimeError(f"Duplicate paths in {tail_path}")
    mapping = tail.set_index("_key")["S_tail"]
    keys = frame["path"].astype(str).str.lower()
    if not keys.isin(mapping.index).all():
        raise RuntimeError(f"Missing frozen tail score: {tail_path}")
    output = frame.copy()
    output["S_tail"] = keys.map(mapping).to_numpy(np.float64)
    output["S_P4"] = (
        np.logaddexp(
            output["S_condscale"].to_numpy(np.float64),
            output["S_tail"].to_numpy(np.float64),
        )
        - math.log(2.0)
    )
    return output


def evaluate_generators(
    frame: pd.DataFrame, column: str = "S_P4"
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"][column].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake[column].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    values = list(by_generator.values())
    return by_generator, float(np.mean(values)), float(np.min(values))


def auc_column(frame: pd.DataFrame, column: str) -> float:
    return global_v2.auc(
        frame[frame["label"] == "real"][column].to_numpy(),
        frame[frame["label"] == "fake"][column].to_numpy(),
    )


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P4 protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = p3.load_metadata(protocol)
    resolution = int(protocol["preprocessing"]["resolution"])
    seed = int(protocol["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_images = extract_multiphase(
        metadata["real_only"]["path"].astype(str).tolist(),
        resolution,
        args.workers,
        "real-only",
    )
    roles = metadata["real_only"]["role"].to_numpy()
    reference_images = [
        image
        for image, role in zip(real_images, roles, strict=True)
        if role == "reference_fit"
    ]
    calibration_images = [
        image
        for image, role in zip(real_images, roles, strict=True)
        if role == "threshold_calibration"
    ]
    model, transforms, history = train_predictor(
        reference_images, protocol, device
    )
    gate = predictor_gate(
        calibration_images, model, transforms, device, protocol
    )
    predictor_path = args.output / "heteroscedastic_predictor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "transforms": transforms,
            "protocol_sha256": sha256(args.protocol),
        },
        predictor_path,
    )
    (args.output / "predictor_gate.json").write_text(
        json.dumps(
            {
                **gate,
                "training_history": history,
                "device": str(device),
                "predictor_sha256": sha256(predictor_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not gate["passed"]:
        print(
            "CISE-P4 stopped: heteroscedastic predictor gate failed",
            flush=True,
        )
        return

    frames = {
        "real_only": extract_image_features(
            "real_only",
            metadata["real_only"],
            args.output,
            resolution,
            args.workers,
            model,
            transforms,
            device,
            preloaded=real_images,
        )
    }
    for name in (
        "genimage_train",
        "genimage_development",
        "dda_development",
        "chameleon_development",
    ):
        frames[name] = extract_image_features(
            name,
            metadata[name],
            args.output,
            resolution,
            args.workers,
            model,
            transforms,
            device,
        )

    feature_names = list(conditional_residual_feature_names())
    projection = p3.learn_projection(
        frames["real_only"],
        frames["genimage_train"],
        feature_names,
    )
    scored = {
        name: apply_projection(frame, feature_names, projection)
        for name, frame in frames.items()
        if name != "genimage_train"
    }
    parent = protocol["parent"]
    scored["real_only"] = add_tail_and_fuse(
        scored["real_only"], Path(str(parent["p1_real_scores"]))
    )
    scored["genimage_development"] = add_tail_and_fuse(
        scored["genimage_development"],
        Path(str(parent["p1_genimage_scores"])),
    )
    scored["dda_development"] = add_tail_and_fuse(
        scored["dda_development"], Path(str(parent["p1_dda_scores"]))
    )
    scored["chameleon_development"] = add_tail_and_fuse(
        scored["chameleon_development"],
        Path(str(parent["p1_chameleon_development_scores"])),
    )

    calibration = scored["real_only"][
        scored["real_only"]["role"] == "threshold_calibration"
    ]
    threshold, source_thresholds = worst_source_quantile(
        {
            str(source): group["S_P4"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(
            np.mean(group["S_P4"].to_numpy() > threshold)
        )
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(
        np.mean(heldout["S_P4"].to_numpy() > threshold)
    )
    real_config = protocol["real_only_gate"]
    real_passed = (
        overall_fpr
        <= float(real_config["heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(real_config["heldout_each_source_fpr_at_most"])
    )
    gen_by, gen_macro, gen_minimum = evaluate_generators(
        scored["genimage_development"]
    )
    dda_by, dda_macro, dda_minimum = evaluate_generators(
        scored["dda_development"]
    )
    cham_auc = auc_column(scored["chameleon_development"], "S_P4")
    requirements = protocol["development_requirements"]
    development_gates = {
        "genimage_macro": gen_macro
        >= float(requirements["genimage_macro_auroc_at_least"]),
        "genimage_minimum": gen_minimum
        >= float(
            requirements[
                "genimage_minimum_generator_auroc_at_least"
            ]
        ),
        "chameleon_development": cham_auc
        >= float(
            requirements[
                "chameleon_development_auroc_at_least"
            ]
        ),
    }
    authorized = real_passed and all(development_gates.values())
    branch_metrics = {
        dataset: {
            column: auc_column(frame, column)
            for column in ("S_condscale", "S_tail", "S_P4")
        }
        for dataset, frame in (
            ("dda_development", scored["dda_development"]),
            (
                "chameleon_development",
                scored["chameleon_development"],
            ),
        )
    }
    branch_metrics["genimage"] = {}
    for column in ("S_condscale", "S_tail", "S_P4"):
        _, macro, minimum = evaluate_generators(
            scored["genimage_development"], column
        )
        branch_metrics["genimage"][column] = {
            "macro_auroc": macro,
            "minimum_generator_auroc": minimum,
        }

    projection_path = args.output / "projection.npz"
    np.savez_compressed(
        projection_path,
        feature_names=np.asarray(feature_names),
        center=projection["center"],
        scale=projection["scale"],
        weight=projection["weight"],
        score_center=np.asarray(projection["score_center"]),
        score_scale=np.asarray(projection["score_scale"]),
        source_shift=projection["source_shift"],
        consistency=projection["consistency"],
        minimum_effect=projection["minimum_effect"],
        fixed_threshold=np.asarray(threshold),
    )
    for name, frame in scored.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
    metrics = {
        "protocol_sha256": sha256(args.protocol),
        "predictor_sha256": sha256(predictor_path),
        "projection_sha256": sha256(projection_path),
        "new_chameleon_images_read": 0,
        "predictor_gate": gate,
        "selected_feature_count": len(projection["selected"]),
        "selected_features": projection["selected"],
        "real_gate": {
            "passed": real_passed,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "overall_fpr": overall_fpr,
            "fpr_by_source": fpr_by_source,
        },
        "development": {
            "genimage": {
                "by_generator_auroc": gen_by,
                "macro_auroc": gen_macro,
                "minimum_generator_auroc": gen_minimum,
            },
            "dda": {
                "by_generator_auroc": dda_by,
                "macro_auroc": dda_macro,
                "minimum_generator_auroc": dda_minimum,
            },
            "chameleon_auroc": cham_auc,
            "gates": development_gates,
        },
        "branch_metrics": branch_metrics,
        "authorized_to_create_new_chameleon_confirmation": authorized,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (args.output / "report.md").write_text(
        "\n".join(
            [
                "# CISE-P4 development",
                "",
                f"- Predictor gate: **{gate['passed']}**",
                f"- Mean MSE improvement: "
                f"**{gate['mean_relative_mse_improvement']:.4f}**",
                f"- NLL improvement: "
                f"**{gate['conditional_nll_relative_improvement']:.4f}**",
                f"- Real-only gate: **{real_passed}**",
                f"- GenImage Macro-AUROC: **{gen_macro:.4f}**",
                f"- GenImage minimum: **{gen_minimum:.4f}**",
                f"- DDA Macro-AUROC: **{dda_macro:.4f}**",
                f"- Chameleon development: **{cham_auc:.4f}**",
                f"- Authorized for confirmation: **{authorized}**",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"CISE-P4 complete: GenImage={gen_macro:.4f}; "
        f"DDA={dda_macro:.4f}; Chameleon={cham_auc:.4f}; "
        f"confirm={authorized}",
        flush=True,
    )


if __name__ == "__main__":
    main()
