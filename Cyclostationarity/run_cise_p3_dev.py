from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral import (
    ConditionalSpectralMLP,
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_residual_features,
    conditional_spectral_tokens,
    conditional_target_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.pivot import worst_source_quantile


META_COLUMNS = (
    "path",
    "source",
    "role",
    "label",
    "generator",
    "content_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CISE-P3 development."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p3_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p3_dev")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        (
            "conditional_operator_code",
            "conditional_operator_code_sha256",
        ),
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
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        actual = sha256(path).lower()
        expected = str(parent[hash_key]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent hash mismatch: {path}: "
                f"{actual} != {expected}"
            )


def read_metadata(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    usecols = [column for column in META_COLUMNS if column in header]
    frame = pd.read_csv(path, usecols=usecols)
    missing = {"path", "source", "role", "label", "generator"} - set(
        frame.columns
    )
    if missing:
        raise RuntimeError(f"Missing metadata columns: {sorted(missing)}")
    if "content_id" not in frame:
        frame["content_id"] = frame["path"]
    return frame[list(META_COLUMNS)].copy()


def load_metadata(protocol: dict[str, object]) -> dict[str, pd.DataFrame]:
    parent = protocol["parent"]
    return {
        "real_only": read_metadata(Path(str(parent["real_metadata"]))),
        "genimage_train": read_metadata(
            Path(str(parent["genimage_train_metadata"]))
        ),
        "genimage_development": read_metadata(
            Path(str(parent["genimage_development_metadata"]))
        ),
        "dda_development": read_metadata(
            Path(str(parent["dda_development_metadata"]))
        ),
        "chameleon_development": read_metadata(
            Path(str(parent["chameleon_development_metadata"]))
        ),
    }


def _token_one(
    item: tuple[str, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return conditional_spectral_tokens(luma)


def extract_tokens(
    paths: list[str],
    resolution: int,
    workers: int,
    label: str,
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    items = [(path, resolution) for path in paths]
    output = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, token in enumerate(executor.map(_token_one, items), 1):
            output.append(token)
            if index % 128 == 0 or index == len(items):
                print(
                    f"  {label}: {index}/{len(items)} conditional tokens",
                    flush=True,
                )
    return output


def robust_fit(
    values: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, floor)


def train_predictor(
    reference_tokens: list[
        tuple[np.ndarray, np.ndarray, tuple[int, int]]
    ],
    protocol: dict[str, object],
    device: torch.device,
) -> tuple[ConditionalSpectralMLP, dict[str, np.ndarray], list[float]]:
    context = np.concatenate([item[0] for item in reference_tokens])
    target = np.concatenate([item[1] for item in reference_tokens])
    context_center = np.mean(context, axis=0)
    context_scale = np.maximum(np.std(context, axis=0), 1e-6)
    target_center, target_scale = robust_fit(target)
    x = np.clip(
        (context - context_center[None, :])
        / context_scale[None, :],
        -8,
        8,
    )
    y = (target - target_center[None, :]) / target_scale[None, :]

    config = protocol["conditional_predictor"]
    model = ConditionalSpectralMLP(
        context_dim=len(conditional_context_names()),
        hidden_dim=64,
        target_dim=len(conditional_target_names()),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    x_tensor = torch.from_numpy(x.astype(np.float32)).to(device)
    y_tensor = torch.from_numpy(y.astype(np.float32)).to(device)
    batch_size = int(config["batch_size"])
    epoch_losses = []
    model.train()
    for epoch in range(int(config["epochs"])):
        permutation = torch.randperm(len(x_tensor), device=device)
        total = 0.0
        count = 0
        for start in range(0, len(x_tensor), batch_size):
            index = permutation[start : start + batch_size]
            prediction = model(x_tensor[index])
            loss = F.smooth_l1_loss(prediction, y_tensor[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        epoch_loss = total / count
        epoch_losses.append(epoch_loss)
        print(
            f"  predictor epoch {epoch + 1:02d}/"
            f"{config['epochs']}: SmoothL1={epoch_loss:.6f}",
            flush=True,
        )

    prediction = predict_array(model, x, device)
    residual = y - prediction
    residual_center, residual_scale = robust_fit(residual)
    transforms = {
        "context_center": context_center,
        "context_scale": context_scale,
        "target_center": target_center,
        "target_scale": target_scale,
        "residual_center": residual_center,
        "residual_scale": residual_scale,
    }
    return model, transforms, epoch_losses


def predict_array(
    model: ConditionalSpectralMLP,
    context_z: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> np.ndarray:
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(context_z), batch_size):
            values = torch.from_numpy(
                context_z[start : start + batch_size].astype(np.float32)
            ).to(device)
            output.append(model(values).cpu().numpy().astype(np.float64))
    return np.concatenate(output)


def standardized_residual(
    context: np.ndarray,
    target: np.ndarray,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    prediction = predict_array(model, context_z, device)
    raw = target_z - prediction
    residual = (
        raw - transforms["residual_center"][None, :]
    ) / transforms["residual_scale"][None, :]
    return residual, target_z, prediction


def predictor_gate(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    protocol: dict[str, object],
) -> dict[str, object]:
    context = np.concatenate([item[0] for item in tokens])
    target = np.concatenate([item[1] for item in tokens])
    _, target_z, prediction = standardized_residual(
        context, target, model, transforms, device
    )
    conditional_mse = np.mean((target_z - prediction) ** 2, axis=0)
    unconditional_mse = np.mean(target_z**2, axis=0)
    aggregate_improvement = 1.0 - float(
        np.mean(conditional_mse) / np.mean(unconditional_mse)
    )
    improved = conditional_mse < unconditional_mse
    gate_config = protocol["predictor_gate"]
    passed = (
        aggregate_improvement
        >= float(
            gate_config["mean_mse_relative_improvement_at_least"]
        )
        and int(np.sum(improved))
        >= int(gate_config["targets_improved_at_least"])
    )
    return {
        "passed": passed,
        "aggregate_relative_mse_improvement": aggregate_improvement,
        "target_names": list(conditional_target_names()),
        "conditional_mse": conditional_mse.tolist(),
        "unconditional_mse": unconditional_mse.tolist(),
        "target_improved": improved.tolist(),
        "targets_improved": int(np.sum(improved)),
    }


def tokens_to_image_features(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    lengths = [len(item[0]) for item in tokens]
    context = np.concatenate([item[0] for item in tokens])
    target = np.concatenate([item[1] for item in tokens])
    residual, _, _ = standardized_residual(
        context, target, model, transforms, device
    )
    output = []
    start = 0
    for item, length in zip(tokens, lengths, strict=True):
        output.append(
            conditional_residual_features(
                residual[start : start + length], item[2]
            )
        )
        start += length
    return np.stack(output)


def extract_image_features(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    resolution: int,
    workers: int,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    preloaded_tokens: list[
        tuple[np.ndarray, np.ndarray, tuple[int, int]]
    ]
    | None = None,
) -> pd.DataFrame:
    cache = output / f"{name}_features.csv"
    if cache.exists():
        print(f"Loading cached CISE-P3 {name}: {cache}", flush=True)
        frame = pd.read_csv(cache)
        if frame["path"].astype(str).tolist() != (
            metadata["path"].astype(str).tolist()
        ):
            raise RuntimeError(f"{name} cached path order changed")
        return frame

    rows = []
    chunk_size = 32
    for start in range(0, len(metadata), chunk_size):
        stop = min(start + chunk_size, len(metadata))
        if preloaded_tokens is None:
            tokens = extract_tokens(
                metadata["path"].astype(str).tolist()[start:stop],
                resolution,
                workers,
                f"{name} {start}:{stop}",
            )
        else:
            tokens = preloaded_tokens[start:stop]
        rows.append(
            tokens_to_image_features(
                tokens, model, transforms, device
            )
        )
        if stop % 128 == 0 or stop == len(metadata):
            print(
                f"  {name}: {stop}/{len(metadata)} image features",
                flush=True,
            )
    frame = metadata.reset_index(drop=True).copy()
    feature_frame = pd.DataFrame(
        np.concatenate(rows),
        columns=conditional_residual_feature_names(),
    )
    frame = pd.concat([frame, feature_frame], axis=1)
    frame.to_csv(cache, index=False)
    return frame


def learn_projection(
    real: pd.DataFrame,
    gen_train: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, object]:
    reference = real[real["role"] == "reference_fit"]
    center, scale = robust_fit(
        reference[feature_names].to_numpy(np.float64)
    )
    source_medians = np.stack(
        [
            np.median(
                group[feature_names].to_numpy(np.float64), axis=0
            )
            for _, group in reference.groupby("source")
        ]
    )
    source_shift = np.max(
        np.abs((source_medians - center[None, :]) / scale[None, :]),
        axis=0,
    )
    train_real = gen_train[gen_train["label"] == "real"]
    real_median = np.median(
        train_real[feature_names].to_numpy(np.float64), axis=0
    )
    effects = np.stack(
        [
            (
                np.median(
                    fake[feature_names].to_numpy(np.float64), axis=0
                )
                - real_median
            )
            / scale
            for _, fake in gen_train[
                gen_train["label"] == "fake"
            ].groupby("generator")
        ]
    )
    if effects.shape[0] != 6:
        raise RuntimeError("Expected six GenImage training generators")
    direction = np.sign(np.median(effects, axis=0))
    consistency = np.mean(
        np.sign(effects) == direction[None, :], axis=0
    )
    minimum_effect = np.min(np.abs(effects), axis=0)
    keep = (
        (source_shift <= 1.0)
        & (consistency == 1.0)
        & (minimum_effect >= 0.1)
        & (direction != 0)
    )
    weight = np.where(
        keep,
        direction * np.minimum(minimum_effect, 1.0),
        0.0,
    )
    if np.sum(np.abs(weight)) > 0:
        weight /= np.sum(np.abs(weight))
    reference_z = np.clip(
        (
            reference[feature_names].to_numpy(np.float64)
            - center[None, :]
        )
        / scale[None, :],
        -8,
        8,
    )
    raw = reference_z @ weight
    score_center, score_scale = robust_fit(raw[:, None])
    return {
        "center": center,
        "scale": scale,
        "weight": weight,
        "score_center": score_center[0],
        "score_scale": score_scale[0],
        "source_shift": source_shift,
        "consistency": consistency,
        "minimum_effect": minimum_effect,
        "selected": [
            name
            for name, selected in zip(feature_names, keep, strict=True)
            if selected
        ],
    }


def apply_conditional_score(
    frame: pd.DataFrame,
    feature_names: list[str],
    projection: dict[str, object],
) -> pd.DataFrame:
    output = frame.copy()
    z = np.clip(
        (
            frame[feature_names].to_numpy(np.float64)
            - projection["center"][None, :]
        )
        / projection["scale"][None, :],
        -8,
        8,
    )
    raw = z @ projection["weight"]
    output["S_condlocal"] = (
        raw - projection["score_center"]
    ) / projection["score_scale"]
    return output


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
        raise RuntimeError(f"Missing frozen P1 scores for {tail_path}")
    output = frame.copy()
    output["S_tail"] = keys.map(mapping).to_numpy(np.float64)
    output["S_P3"] = (
        np.logaddexp(
            output["S_condlocal"].to_numpy(np.float64),
            output["S_tail"].to_numpy(np.float64),
        )
        - math.log(2.0)
    )
    return output


def evaluate_generators(
    frame: pd.DataFrame,
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"]["S_P3"].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake["S_P3"].to_numpy()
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
        raise RuntimeError("CISE-P3 protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(protocol)
    resolution = int(protocol["preprocessing"]["resolution"])
    seed = int(protocol["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_tokens = extract_tokens(
        metadata["real_only"]["path"].astype(str).tolist(),
        resolution,
        args.workers,
        "real-only",
    )
    reference_indices = np.flatnonzero(
        metadata["real_only"]["role"].to_numpy() == "reference_fit"
    )
    calibration_indices = np.flatnonzero(
        metadata["real_only"]["role"].to_numpy()
        == "threshold_calibration"
    )
    reference_tokens = [real_tokens[index] for index in reference_indices]
    calibration_tokens = [
        real_tokens[index] for index in calibration_indices
    ]
    model, transforms, epoch_losses = train_predictor(
        reference_tokens, protocol, device
    )
    gate = predictor_gate(
        calibration_tokens, model, transforms, device, protocol
    )
    predictor_path = args.output / "conditional_predictor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "context_names": conditional_context_names(),
            "target_names": conditional_target_names(),
            "transforms": transforms,
            "protocol_sha256": sha256(args.protocol),
        },
        predictor_path,
    )
    gate_path = args.output / "predictor_gate.json"
    gate_path.write_text(
        json.dumps(
            {
                **gate,
                "epoch_losses": epoch_losses,
                "device": str(device),
                "predictor_sha256": sha256(predictor_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not gate["passed"]:
        print(
            "CISE-P3 stopped: conditional predictor not established",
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
            preloaded_tokens=real_tokens,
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
    projection = learn_projection(
        frames["real_only"],
        frames["genimage_train"],
        feature_names,
    )
    scored = {
        name: apply_conditional_score(
            frame, feature_names, projection
        )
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
            str(source): group["S_P3"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(
            np.mean(group["S_P3"].to_numpy() > threshold)
        )
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(
        np.mean(heldout["S_P3"].to_numpy() > threshold)
    )
    gate_config = protocol["real_only_gate"]
    real_gate_passed = (
        overall_fpr
        <= float(gate_config["heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(gate_config["heldout_each_source_fpr_at_most"])
    )

    gen_by, gen_macro, gen_minimum = evaluate_generators(
        scored["genimage_development"]
    )
    dda_by, dda_macro, dda_minimum = evaluate_generators(
        scored["dda_development"]
    )
    cham_auc = auc_column(scored["chameleon_development"], "S_P3")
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
    authorized = real_gate_passed and all(development_gates.values())
    branch_metrics = {
        dataset: {
            column: auc_column(frame, column)
            for column in ("S_condlocal", "S_tail", "S_P3")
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
    for column in ("S_condlocal", "S_tail", "S_P3"):
        renamed = scored["genimage_development"].copy()
        renamed["S_P3"] = renamed[column]
        _, macro, minimum = evaluate_generators(renamed)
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
        "selected_conditional_feature_count": len(
            projection["selected"]
        ),
        "selected_conditional_features": projection["selected"],
        "real_gate": {
            "passed": real_gate_passed,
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
    report = [
        "# CISE-P3 development",
        "",
        f"- Conditional predictor gate: **{gate['passed']}**",
        f"- Predictor relative MSE improvement: "
        f"**{gate['aggregate_relative_mse_improvement']:.4f}**",
        f"- Real-only gate: **{real_gate_passed}**",
        f"- Held-out real FPR: **{overall_fpr:.4f}**",
        f"- GenImage Macro-AUROC: **{gen_macro:.4f}**",
        f"- GenImage minimum-generator AUROC: **{gen_minimum:.4f}**",
        f"- DDA Macro-AUROC: **{dda_macro:.4f}**",
        f"- Chameleon development AUROC: **{cham_auc:.4f}**",
        f"- Authorized for new confirmation: **{authorized}**",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P3 complete: GenImage={gen_macro:.4f}; "
        f"DDA={dda_macro:.4f}; Chameleon={cham_auc:.4f}; "
        f"confirm={authorized}",
        flush=True,
    )


if __name__ == "__main__":
    main()
