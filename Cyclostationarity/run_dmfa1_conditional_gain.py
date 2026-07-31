from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score

import run_dmfa0 as dmfa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DMFA1 real-only conditional likelihood-gain detector."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("dmfa1_conditional_gain_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/dmfa1_conditional_gain")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def stable_split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_parts, calibration_parts = [], []
    for source, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_order"] = group["path"].astype(str).map(
            lambda value: hashlib.sha256(f"{seed}|{value.lower()}".encode()).hexdigest()
        )
        group = group.sort_values("_order").drop(columns="_order").reset_index(drop=True)
        midpoint = len(group) // 2
        fit_parts.append(group.iloc[:midpoint])
        calibration_parts.append(group.iloc[midpoint:])
    return (
        pd.concat(fit_parts, ignore_index=True),
        pd.concat(calibration_parts, ignore_index=True),
    )


def neighbor_autocorrelation(values: np.ndarray, shape: tuple[int, int]) -> float:
    image = values.reshape(shape)
    centered = image - np.mean(image)
    variance = float(np.mean(centered**2))
    if variance <= 1e-12:
        return 0.0
    horizontal = float(np.mean(centered[:, 1:] * centered[:, :-1]))
    vertical = float(np.mean(centered[1:, :] * centered[:-1, :]))
    return 0.5 * (horizontal + vertical) / variance


def uniform_gof(values: np.ndarray) -> tuple[float, float]:
    ordered = np.sort(np.clip(values, 0.0, 1.0))
    n = len(ordered)
    target = (np.arange(n, dtype=np.float64) + 0.5) / n
    ks = float(np.max(np.abs(ordered - target)))
    cvm = float(np.mean((ordered - target) ** 2))
    return ks, cvm


def image_features(
    patch_scores: dict[str, np.ndarray],
    unconditional_patch_nll: np.ndarray,
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    tangent_rank: int,
    target_dimension: int,
) -> pd.DataFrame:
    gain = unconditional_patch_nll - patch_scores["nll"]
    channels = {
        "conditional_gain": gain,
        "conditional_nll": patch_scores["nll"],
        "parallel_energy": patch_scores["parallel"],
        "perp_energy": patch_scores["perp"],
    }
    rows = []
    start = 0
    for token in tokens:
        length = len(token[0])
        stop = start + length
        row: dict[str, float] = {}
        for name, all_values in channels.items():
            values = all_values[start:stop]
            row[f"{name}_mean"] = float(np.mean(values))
            row[f"{name}_std"] = float(np.std(values))
            row[f"{name}_q10"] = float(np.quantile(values, 0.10))
            row[f"{name}_median"] = float(np.median(values))
            row[f"{name}_q90"] = float(np.quantile(values, 0.90))
            row[f"{name}_neighbor"] = neighbor_autocorrelation(values, token[2])
        parallel_uniform = chi2.cdf(
            channels["parallel_energy"][start:stop] * tangent_rank,
            df=tangent_rank,
        )
        normal_dimension = target_dimension - tangent_rank
        perp_uniform = chi2.cdf(
            channels["perp_energy"][start:stop] * normal_dimension,
            df=normal_dimension,
        )
        row["parallel_pit_ks"], row["parallel_pit_cvm"] = uniform_gof(parallel_uniform)
        row["perp_pit_ks"], row["perp_pit_cvm"] = uniform_gof(perp_uniform)
        rows.append(row)
        start = stop
    if start != len(gain):
        raise RuntimeError("Token lengths do not consume all conditional-gain patches")
    return pd.DataFrame(rows)


def evaluate_dataset(
    metadata: pd.DataFrame,
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: dmfa.ConditionalDensityNet,
    transforms: dict[str, np.ndarray],
    unconditional: dict[str, np.ndarray],
    device: torch.device,
    rank: int,
) -> pd.DataFrame:
    context, target, _ = dmfa.flatten_tokens(tokens)
    x, y = dmfa.standardized_arrays(context, target, transforms)
    patch_scores = dmfa.score_arrays(model, x, y, device)
    unconditional_scores = dmfa.unconditional_nll(y, unconditional)
    features = image_features(
        patch_scores, unconditional_scores, tokens, rank, y.shape[1]
    )
    return pd.concat([metadata.reset_index(drop=True), features], axis=1)


def fit_one_class(
    fit: pd.DataFrame, feature_names: list[str]
) -> tuple[dict[str, np.ndarray], LedoitWolf]:
    values = fit[feature_names].to_numpy(dtype=np.float64)
    center, scale = dmfa.robust_fit(values, floor=1e-5)
    standardized = np.clip((values - center[None, :]) / scale[None, :], -10, 10)
    covariance = LedoitWolf(assume_centered=False).fit(standardized)
    return {"center": center, "scale": scale}, covariance


def add_scores(
    frame: pd.DataFrame,
    feature_names: list[str],
    transform: dict[str, np.ndarray],
    covariance: LedoitWolf,
    gain_center: float,
    gain_scale: float,
) -> None:
    values = frame[feature_names].to_numpy(dtype=np.float64)
    z = np.clip(
        (values - transform["center"][None, :]) / transform["scale"][None, :],
        -10,
        10,
    )
    delta = z - covariance.location_[None, :]
    frame["S_joint_gof"] = np.einsum(
        "ni,ij,nj->n", delta, covariance.precision_, delta
    ) / len(feature_names)
    gain_z = (
        frame["conditional_gain_mean"].to_numpy(dtype=np.float64) - gain_center
    ) / gain_scale
    frame["S_gain_low"] = -gain_z
    frame["S_gain_typicality"] = np.abs(gain_z)


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


def metrics(
    frame: pd.DataFrame, score: str, threshold: float
) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    decision = values > threshold
    real, fake = label == 0, label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(
            0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))
        ),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    args = parse_args()
    protocol = dmfa.read_protocol(args.protocol)
    dmfa.verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_output = Path(str(protocol["parent_model"]["directory"]))
    transforms_file = np.load(parent_output / "transforms.npz")
    transforms = {name: transforms_file[name] for name in transforms_file.files}
    spec = dmfa.ModelSpec(**protocol["parent_model"]["spec"])
    checkpoint = torch.load(
        parent_output / str(protocol["parent_model"]["checkpoint"]),
        map_location=device,
        weights_only=True,
    )
    if checkpoint["spec"] != spec.__dict__:
        raise RuntimeError("Frozen FA checkpoint spec mismatch")
    dmfa0_protocol = dmfa.read_protocol(Path(str(protocol["parent_model"]["protocol"])))
    model = dmfa.make_model(spec, dmfa0_protocol, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    data = protocol["data"]
    real = dmfa.read_real_metadata(Path(str(data["real_metadata"])))
    reference_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    pool = real.loc[real["role"].eq("threshold_calibration")].reset_index(drop=True)
    image_fit_meta, calibration_meta = stable_split(pool, seed)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    resolution = int(protocol["preprocessing"]["resolution"])
    reference_tokens = dmfa.extract_tokens(
        reference_meta, resolution, args.workers, "DMFA1 unconditional reference"
    )
    _, reference_target, _ = dmfa.flatten_tokens(reference_tokens)
    _, y_reference = dmfa.standardized_arrays(
        np.concatenate([item[0] for item in reference_tokens]),
        reference_target,
        transforms,
    )
    unconditional = dmfa.fit_unconditional_gaussian(
        y_reference, float(protocol["conditional_gain"]["unconditional_covariance_ridge"])
    )

    real_sets = {
        "image_fit": image_fit_meta,
        "calibration": calibration_meta,
        "heldout": heldout_meta,
    }
    real_frames = {}
    for name, metadata in real_sets.items():
        tokens = dmfa.extract_tokens(metadata, resolution, args.workers, f"DMFA1 {name} real")
        real_frames[name] = evaluate_dataset(
            metadata, tokens, model, transforms, unconditional, device, spec.rank
        )
    feature_names = [
        column
        for column in real_frames["image_fit"].columns
        if column not in dmfa.p3.META_COLUMNS
    ]
    feature_transform, covariance = fit_one_class(
        real_frames["image_fit"], feature_names
    )
    gain_center, gain_scale_array = dmfa.robust_fit(
        real_frames["image_fit"][["conditional_gain_mean"]].to_numpy(), floor=1e-5
    )
    gain_scale = float(gain_scale_array[0])
    for frame in real_frames.values():
        add_scores(
            frame,
            feature_names,
            feature_transform,
            covariance,
            float(gain_center[0]),
            gain_scale,
        )
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], primary, threshold)
    gate_config = protocol["real_only_gate"]
    gate_passed = bool(
        fpr["overall"] <= float(gate_config["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate_config["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(args.protocol),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "density_model": spec.__dict__,
        "fake_images_read_before_gate": 0,
        "gate": {
            "passed": gate_passed,
            "primary_score": primary,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
    }
    with (args.output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    np.savez(
        args.output / "one_class_model.npz",
        feature_names=np.asarray(feature_names),
        feature_center=feature_transform["center"],
        feature_scale=feature_transform["scale"],
        covariance_location=covariance.location_,
        covariance_precision=covariance.precision_,
        covariance_shrinkage=np.asarray(covariance.shrinkage_),
        gain_center=np.asarray(gain_center[0]),
        gain_scale=np.asarray(gain_scale),
        unconditional_mean=unconditional["mean"],
        unconditional_chol=unconditional["chol"],
    )
    for name, frame in real_frames.items():
        frame.to_csv(args.output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not gate_passed:
        (args.output / "report.md").write_text(
            "# DMFA1 result\n\nReal-only score gate failed; no fake or Chameleon image was read.\n",
            encoding="utf-8",
        )
        return

    test_meta = {
        "genimage": dmfa.read_test_metadata(
            Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
        ),
        "chameleon_a": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_a_metadata"])),
            "chameleon_a",
            "strict_zero_shot",
        ),
        "chameleon_b": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_b_metadata"])),
            "chameleon_b",
            "strict_zero_shot",
        ),
    }
    test_frames = {}
    for name, metadata in test_meta.items():
        tokens = dmfa.extract_tokens(metadata, resolution, args.workers, f"DMFA1 {name}")
        frame = evaluate_dataset(
            metadata, tokens, model, transforms, unconditional, device, spec.rank
        )
        add_scores(
            frame,
            feature_names,
            feature_transform,
            covariance,
            float(gain_center[0]),
            gain_scale,
        )
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
        test_frames[name] = frame
    evaluation: dict[str, object] = {"scores": {}}
    score_names = ["S_joint_gof", "S_gain_low", "S_gain_typicality"]
    chameleon = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]],
        ignore_index=True,
    )
    for score in score_names:
        score_threshold, _ = dmfa.source_worst_threshold(
            real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        evaluation["scores"][score] = {
            "threshold": score_threshold,
            "heldout_real_fpr": dmfa.real_fpr(
                real_frames["heldout"], score, score_threshold
            ),
            "genimage": {
                **metrics(test_frames["genimage"], score, score_threshold),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": metrics(
                test_frames["chameleon_a"], score, score_threshold
            ),
            "chameleon_b": metrics(
                test_frames["chameleon_b"], score, score_threshold
            ),
            "chameleon_combined": metrics(chameleon, score, score_threshold),
        }
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, ensure_ascii=False)
    main_result = evaluation["scores"][primary]
    report = (
        "# DMFA1 conditional-gain result\n\n"
        f"Real-only gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{main_result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon strict zero-shot combined AUROC: "
        f"**{main_result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
