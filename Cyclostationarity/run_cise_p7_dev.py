from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import run_cise_p3_dev as p3
from cyclo_pilot.conditional_spectral import (
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_residual_features,
    conditional_target_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.pivot import worst_source_quantile
from cyclo_pilot.spatial_conditional import SpatialConditionalPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CISE-P7 spatial predictor development."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p7_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p7_dev")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def robust_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, 1e-6)


def stack_tokens(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    contexts = []
    targets = []
    for context, target, shape in tokens:
        if shape != (16, 16):
            raise RuntimeError(f"Unexpected patch grid: {shape}")
        contexts.append(
            context.reshape(16, 16, -1).transpose(2, 0, 1)
        )
        targets.append(target.reshape(16, 16, -1).transpose(2, 0, 1))
    return np.stack(contexts), np.stack(targets)


def predict(
    model: SpatialConditionalPredictor,
    context: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(context), batch_size):
            tensor = torch.from_numpy(
                context[start : start + batch_size].astype(np.float32)
            ).to(device)
            output.append(model(tensor).cpu().numpy().astype(np.float64))
    return np.concatenate(output)


def train_predictor(
    reference_tokens: list[
        tuple[np.ndarray, np.ndarray, tuple[int, int]]
    ],
    config: dict[str, object],
    device: torch.device,
) -> tuple[
    SpatialConditionalPredictor, dict[str, np.ndarray], list[float]
]:
    context, target = stack_tokens(reference_tokens)
    context_flat = context.transpose(0, 2, 3, 1).reshape(
        -1, context.shape[1]
    )
    target_flat = target.transpose(0, 2, 3, 1).reshape(
        -1, target.shape[1]
    )
    context_center = np.mean(context_flat, axis=0)
    context_scale = np.maximum(np.std(context_flat, axis=0), 1e-6)
    target_center, target_scale = robust_fit(target_flat)
    x = np.clip(
        (context - context_center[None, :, None, None])
        / context_scale[None, :, None, None],
        -8,
        8,
    )
    y = (
        target - target_center[None, :, None, None]
    ) / target_scale[None, :, None, None]

    model = SpatialConditionalPredictor().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    x_tensor = torch.from_numpy(x.astype(np.float32))
    y_tensor = torch.from_numpy(y.astype(np.float32))
    batch_size = int(config["batch_size_images"])
    border = 2
    losses = []
    model.train()
    for epoch in range(int(config["epochs"])):
        permutation = torch.randperm(len(x_tensor))
        total = 0.0
        count = 0
        for start in range(0, len(x_tensor), batch_size):
            index = permutation[start : start + batch_size]
            batch_x = x_tensor[index].to(device)
            batch_y = y_tensor[index].to(device)
            prediction = model(batch_x)
            loss = F.smooth_l1_loss(
                prediction[:, :, border:-border, border:-border],
                batch_y[:, :, border:-border, border:-border],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        losses.append(total / count)
        print(
            f"  P7 epoch {epoch + 1:02d}/{config['epochs']}: "
            f"SmoothL1={losses[-1]:.6f}",
            flush=True,
        )

    prediction = predict(model, x, device)
    raw = y - prediction
    interior = raw[:, :, border:-border, border:-border]
    interior_flat = interior.transpose(0, 2, 3, 1).reshape(
        -1, interior.shape[1]
    )
    residual_center, residual_scale = robust_fit(interior_flat)
    transforms = {
        "context_center": context_center,
        "context_scale": context_scale,
        "target_center": target_center,
        "target_scale": target_scale,
        "residual_center": residual_center,
        "residual_scale": residual_scale,
    }
    return model, transforms, losses


def residual_grids(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: SpatialConditionalPredictor,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context, target = stack_tokens(tokens)
    context_z = np.clip(
        (
            context
            - transforms["context_center"][None, :, None, None]
        )
        / transforms["context_scale"][None, :, None, None],
        -8,
        8,
    )
    target_z = (
        target - transforms["target_center"][None, :, None, None]
    ) / transforms["target_scale"][None, :, None, None]
    prediction = predict(model, context_z, device)
    raw = target_z - prediction
    residual = (
        raw
        - transforms["residual_center"][None, :, None, None]
    ) / transforms["residual_scale"][None, :, None, None]
    return residual, target_z, prediction


def predictor_gate(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: SpatialConditionalPredictor,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    protocol: dict[str, object],
) -> dict[str, object]:
    _, target, prediction = residual_grids(
        tokens, model, transforms, device
    )
    border = int(protocol["preprocessing"]["excluded_grid_border"])
    target = target[:, :, border:-border, border:-border]
    prediction = prediction[:, :, border:-border, border:-border]
    conditional = np.mean((target - prediction) ** 2, axis=(0, 2, 3))
    unconditional = np.mean(target**2, axis=(0, 2, 3))
    improvement = 1.0 - float(
        np.mean(conditional) / np.mean(unconditional)
    )
    improved = conditional < unconditional
    gate = protocol["predictor_gate"]
    passed = (
        improvement
        >= float(gate["mean_mse_relative_improvement_at_least"])
        and int(np.sum(improved))
        >= int(gate["targets_improved_at_least"])
    )
    return {
        "passed": passed,
        "aggregate_relative_mse_improvement": improvement,
        "conditional_mse": conditional.tolist(),
        "unconditional_mse": unconditional.tolist(),
        "target_improved": improved.tolist(),
        "targets_improved": int(np.sum(improved)),
    }


def tokens_to_features(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: SpatialConditionalPredictor,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    border: int,
) -> np.ndarray:
    residual, _, _ = residual_grids(tokens, model, transforms, device)
    residual = residual[:, :, border:-border, border:-border]
    rows = []
    for image in residual:
        grid = image.transpose(1, 2, 0)
        rows.append(
            conditional_residual_features(
                grid.reshape(-1, grid.shape[-1]),
                (grid.shape[0], grid.shape[1]),
            )
        )
    return np.stack(rows)


def extract_frame(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    workers: int,
    model: SpatialConditionalPredictor,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    border: int,
    preloaded: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
    | None = None,
) -> pd.DataFrame:
    cache = output / f"{name}_features.csv"
    if cache.exists():
        frame = pd.read_csv(cache)
        if frame["path"].astype(str).tolist() != metadata[
            "path"
        ].astype(str).tolist():
            raise RuntimeError(f"Cached path order changed: {name}")
        return frame
    rows = []
    for start in range(0, len(metadata), 32):
        stop = min(start + 32, len(metadata))
        tokens = (
            preloaded[start:stop]
            if preloaded is not None
            else p3.extract_tokens(
                metadata["path"].astype(str).tolist()[start:stop],
                256,
                workers,
                f"P7 {name} {start}:{stop}",
            )
        )
        rows.append(
            tokens_to_features(
                tokens, model, transforms, device, border
            )
        )
        if stop % 128 == 0 or stop == len(metadata):
            print(f"  P7 {name}: {stop}/{len(metadata)}", flush=True)
    feature_frame = pd.DataFrame(
        np.concatenate(rows),
        columns=conditional_residual_feature_names(),
    )
    frame = pd.concat(
        (metadata.reset_index(drop=True), feature_frame), axis=1
    )
    frame.to_csv(cache, index=False)
    return frame


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P7 protocol is not locked")
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p3_protocol", "p3_protocol_sha256"),
        ("conditional_operator_code", "conditional_operator_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")
    p3_protocol = protocol_from_json(Path(str(parent["p3_protocol"])))
    p3.verify_parents(p3_protocol)
    metadata = p3.load_metadata(p3_protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_tokens = p3.extract_tokens(
        metadata["real_only"]["path"].astype(str).tolist(),
        256,
        args.workers,
        "P7 real-only",
    )
    reference_index = np.flatnonzero(
        metadata["real_only"]["role"].to_numpy() == "reference_fit"
    )
    calibration_index = np.flatnonzero(
        metadata["real_only"]["role"].to_numpy()
        == "threshold_calibration"
    )
    model, transforms, losses = train_predictor(
        [real_tokens[index] for index in reference_index],
        protocol["conditional_predictor"],
        device,
    )
    gate = predictor_gate(
        [real_tokens[index] for index in calibration_index],
        model,
        transforms,
        device,
        protocol,
    )
    model_path = args.output / "spatial_predictor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "transforms": transforms,
            "context_names": conditional_context_names(),
            "target_names": conditional_target_names(),
            "protocol_sha256": sha256(args.protocol),
        },
        model_path,
    )
    if not gate["passed"]:
        raise RuntimeError("P7 conditional predictor gate failed")

    border = int(protocol["preprocessing"]["excluded_grid_border"])
    frames = {
        "real_only": extract_frame(
            "real_only",
            metadata["real_only"],
            args.output,
            args.workers,
            model,
            transforms,
            device,
            border,
            preloaded=real_tokens,
        )
    }
    for name in (
        "genimage_train",
        "genimage_development",
        "dda_development",
        "chameleon_development",
    ):
        frames[name] = extract_frame(
            name,
            metadata[name],
            args.output,
            args.workers,
            model,
            transforms,
            device,
            border,
        )

    feature_names = list(conditional_residual_feature_names())
    projection = p3.learn_projection(
        frames["real_only"], frames["genimage_train"], feature_names
    )
    scored = {
        name: p3.apply_conditional_score(
            frame, feature_names, projection
        )
        for name, frame in frames.items()
        if name != "genimage_train"
    }
    p3_parent = p3_protocol["parent"]
    tail_paths = {
        "real_only": "p1_real_scores",
        "genimage_development": "p1_genimage_scores",
        "dda_development": "p1_dda_scores",
        "chameleon_development": "p1_chameleon_development_scores",
    }
    for name, key in tail_paths.items():
        scored[name] = p3.add_tail_and_fuse(
            scored[name], Path(str(p3_parent[key]))
        )

    calibration = scored["real_only"][
        scored["real_only"]["role"] == "threshold_calibration"
    ]
    threshold, source_thresholds = worst_source_quantile(
        {
            str(source): group["S_P3"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(np.mean(group["S_P3"] > threshold))
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(np.mean(heldout["S_P3"] > threshold))
    requirement = protocol["development_requirements"]
    real_gate = (
        overall_fpr
        <= float(requirement["real_heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(
            requirement["real_heldout_each_source_fpr_at_most"]
        )
    )
    gen_by, gen_macro, gen_minimum = p3.evaluate_generators(
        scored["genimage_development"]
    )
    dda_by, dda_macro, dda_minimum = p3.evaluate_generators(
        scored["dda_development"]
    )
    cham_auc = p3.auc_column(
        scored["chameleon_development"], "S_P3"
    )
    p3_metrics = json.loads(
        Path("outputs/cise_p3_dev/metrics.json").read_text(
            encoding="utf-8"
        )
    )
    improvements = {
        "genimage_macro": gen_macro
        > float(p3_metrics["development"]["genimage"]["macro_auroc"]),
        "genimage_minimum": gen_minimum
        > float(
            p3_metrics["development"]["genimage"][
                "minimum_generator_auroc"
            ]
        ),
        "chameleon": cham_auc
        > float(p3_metrics["development"]["chameleon_auroc"]),
    }
    gates = {
        "predictor": bool(gate["passed"]),
        "real": real_gate,
        "genimage_macro": gen_macro
        >= float(requirement["genimage_macro_auroc_at_least"]),
        "genimage_minimum": gen_minimum
        >= float(
            requirement["genimage_minimum_generator_auroc_at_least"]
        ),
        "chameleon": cham_auc
        >= float(requirement["chameleon_development_auroc_at_least"]),
        "two_of_three_improved": sum(improvements.values()) >= 2,
    }
    authorized = all(gates.values())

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
        "verdict": "PASS" if authorized else "FAIL",
        "authorized_for_new_confirmation": authorized,
        "device": str(device),
        "predictor_gate": gate,
        "epoch_losses": losses,
        "selected_features": projection["selected"],
        "real_gate": {
            "passed": real_gate,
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
        },
        "improvement_over_p3": improvements,
        "gates": gates,
        "protocol_sha256": sha256(args.protocol),
        "predictor_sha256": sha256(model_path),
        "projection_sha256": sha256(projection_path),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(
            [
                "# CISE-P7 spatial-context development",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                (
                    "- Predictor relative MSE improvement: "
                    f"{gate['aggregate_relative_mse_improvement']:.4f}"
                ),
                f"- Held-out real FPR: {overall_fpr:.4f}",
                f"- GenImage Macro-AUROC: {gen_macro:.4f}",
                f"- GenImage minimum AUROC: {gen_minimum:.4f}",
                f"- DDA Macro-AUROC: {dda_macro:.4f}",
                f"- Chameleon AUROC: {cham_auc:.4f}",
                "",
                "Only the conditional predictor structure and border "
                "exclusion changed from P3.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
