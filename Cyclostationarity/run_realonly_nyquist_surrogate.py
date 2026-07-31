from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

import run_cise_p3_dev as p3
import run_dmfa0 as dmfa
from cyclo_pilot.codec_match import center_crop_rgb, rgb_to_luma
from cyclo_pilot.conditional_spectral import (
    ConditionalSpectralMLP,
    conditional_residual_feature_names,
    conditional_spectral_tokens,
)


FEATURES = list(conditional_residual_feature_names())


def jpeg_roundtrip(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=75,
        subsampling=2,
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def surrogate_token(
    item: tuple[str, int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution, factor = item
    crop, _, _ = center_crop_rgb(Path(path), resolution)
    down = crop.resize(
        (resolution // factor, resolution // factor), Image.Resampling.LANCZOS
    )
    reconstructed = down.resize(
        (resolution, resolution), Image.Resampling.LANCZOS
    )
    luma = rgb_to_luma(jpeg_roundtrip(reconstructed))
    return conditional_spectral_tokens(luma)


def extract_surrogate_features(
    metadata: pd.DataFrame,
    factor: int,
    resolution: int,
    workers: int,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    items = [
        (str(path), resolution, factor)
        for path in metadata["path"].astype(str).tolist()
    ]
    tokens = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, token in enumerate(executor.map(surrogate_token, items), 1):
            tokens.append(token)
            if index % 128 == 0 or index == len(items):
                print(
                    f"  factor-{factor} Nyquist surrogate: {index}/{len(items)}",
                    flush=True,
                )
    return p3.tokens_to_image_features(tokens, model, transforms, device)


def stable_subset(frame: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    groups = []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_hash"] = group["path"].astype(str).map(
            lambda value: hashlib.sha256(
                f"{seed}|{value.lower()}".encode()
            ).hexdigest()
        )
        groups.append(group.sort_values("_hash").head(count).drop(columns="_hash"))
    return pd.concat(groups, ignore_index=True)


def load_predictor(
    checkpoint_path: Path, device: torch.device
) -> tuple[ConditionalSpectralMLP, dict[str, np.ndarray]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ConditionalSpectralMLP(context_dim=19, hidden_dim=64, target_dim=5).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in checkpoint["transforms"].items()
    }
    return model, transforms


def learn_surrogate_projection(
    reference: pd.DataFrame,
    originals: pd.DataFrame,
    variants: dict[int, np.ndarray],
    protocol: dict[str, object],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    center, scale = dmfa.robust_fit(reference[FEATURES].to_numpy(np.float64))
    original_lookup = originals.set_index("path")
    original_values = original_lookup.loc[
        originals["path"].astype(str), FEATURES
    ].to_numpy(np.float64)
    effect_rows, names = [], []
    for factor, values in variants.items():
        for source, index in originals.groupby("source", sort=True).groups.items():
            index = np.asarray(list(index), dtype=np.int64)
            paired = (values[index] - original_values[index]) / scale[None, :]
            effect_rows.append(np.median(paired, axis=0))
            names.append(f"{source}_factor{factor}")
    effects = np.stack(effect_rows)
    signs = np.sign(effects)
    consistent = np.all(signs == signs[0:1], axis=0) & (signs[0] != 0)
    minimum_effect = np.min(np.abs(effects), axis=0)
    source_medians = np.stack(
        [
            np.median(group[FEATURES].to_numpy(np.float64), axis=0)
            for _, group in reference.groupby("source", sort=True)
        ]
    )
    source_shift = np.max(
        np.abs((source_medians - center[None, :]) / scale[None, :]), axis=0
    )
    config = protocol["surrogate_projection"]
    selected = (
        consistent
        & (minimum_effect >= float(config["minimum_stable_effect"]))
        & (source_shift <= float(config["maximum_real_source_shift"]))
    )
    weight = np.zeros(len(FEATURES), dtype=np.float64)
    weight[selected] = signs[0, selected] * np.minimum(minimum_effect[selected], 1.0)
    if np.sum(np.abs(weight)) > 0:
        weight /= np.sum(np.abs(weight))
    projection = {
        "center": center,
        "scale": scale,
        "weight": weight,
        "selected": selected.astype(np.int8),
        "minimum_effect": minimum_effect,
        "source_shift": source_shift,
    }
    audit = {
        "effect_groups": names,
        "selected_count": int(np.sum(selected)),
        "selected_features": [FEATURES[i] for i in np.flatnonzero(selected)],
        "selected_minimum_effects": {
            FEATURES[i]: float(minimum_effect[i]) for i in np.flatnonzero(selected)
        },
    }
    return projection, audit


def raw_score(frame: pd.DataFrame, projection: dict[str, np.ndarray]) -> np.ndarray:
    z = np.clip(
        (frame[FEATURES].to_numpy(np.float64) - projection["center"][None, :])
        / projection["scale"][None, :],
        -8,
        8,
    )
    return z @ projection["weight"]


def add_score(
    frame: pd.DataFrame,
    projection: dict[str, np.ndarray],
    score_center: float,
    score_scale: float,
) -> None:
    frame["S_nyquist_surrogate"] = (
        raw_score(frame, projection) - score_center
    ) / score_scale


def pair_auc(original: np.ndarray, degraded: np.ndarray) -> float:
    labels = np.concatenate((np.zeros(len(original)), np.ones(len(degraded))))
    scores = np.concatenate((original, degraded))
    return float(roc_auc_score(labels, scores))


def metrics(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, float]:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy()
    decision = values > threshold
    real, fake = labels == 0, labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    values = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat((real, fake), ignore_index=True)
        y = pair["label"].astype(str).str.lower().eq("fake").astype(int)
        values[str(generator)] = float(roc_auc_score(y, pair[score]))
    return {
        "by_generator": values,
        "macro": float(np.mean(list(values.values()))),
        "minimum": float(min(values.values())),
    }


def main() -> None:
    protocol_path = Path("realonly_nyquist_surrogate_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_nyquist_surrogate")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transforms = load_predictor(
        Path(str(protocol["predictor"]["checkpoint"])), device
    )
    real = dmfa.read_real_metadata(Path(str(protocol["data"]["real_metadata"])))
    reference_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    calibration_meta = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    real_features = p3.extract_image_features(
        "expanded_real_original",
        real,
        output,
        int(protocol["preprocessing"]["resolution"]),
        int(protocol["runtime"]["workers"]),
        model,
        transforms,
        device,
    )
    reference = real_features.loc[real_features["role"].eq("reference_fit")]
    surrogate_meta = stable_subset(
        reference_meta,
        int(protocol["surrogate_projection"]["images_per_source"]),
        int(protocol["seed"]),
    )
    original_surrogate = surrogate_meta.merge(
        real_features[["path", *FEATURES]], on="path", how="left", validate="one_to_one"
    )
    variants = {}
    for factor in protocol["surrogate_projection"]["factors"]:
        variants[int(factor)] = extract_surrogate_features(
            surrogate_meta,
            int(factor),
            int(protocol["preprocessing"]["resolution"]),
            int(protocol["runtime"]["workers"]),
            model,
            transforms,
            device,
        )
    projection, audit = learn_surrogate_projection(
        reference, original_surrogate, variants, protocol
    )
    original_raw = raw_score(original_surrogate, projection)
    pseudo_aucs = {}
    for factor, values in variants.items():
        pseudo = original_surrogate.copy()
        pseudo.loc[:, FEATURES] = values
        pseudo_aucs[str(factor)] = pair_auc(original_raw, raw_score(pseudo, projection))
    pseudo_gate = bool(
        audit["selected_count"]
        >= int(protocol["surrogate_gate"]["selected_coordinates_at_least"])
        and min(pseudo_aucs.values())
        >= float(protocol["surrogate_gate"]["each_factor_pair_auroc_at_least"])
    )
    real_frames = {
        "reference": reference.copy(),
        "calibration": calibration_meta.merge(
            real_features[["path", *FEATURES]], on="path", validate="one_to_one"
        ),
        "heldout": heldout_meta.merge(
            real_features[["path", *FEATURES]], on="path", validate="one_to_one"
        ),
    }
    reference_score = raw_score(real_frames["reference"], projection)
    score_center = float(np.median(reference_score))
    score_scale = float(
        max(1.4826 * np.median(np.abs(reference_score - score_center)), 1e-6)
    )
    for frame in real_frames.values():
        add_score(frame, projection, score_center, score_scale)
    score = "S_nyquist_surrogate"
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], score, threshold)
    gate = protocol["real_only_gate"]
    real_gate = bool(
        fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    gate_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_images_read_before_gate": 0,
        "surrogate_gate": {
            "passed": pseudo_gate,
            "pair_auroc_by_factor": pseudo_aucs,
            **audit,
        },
        "real_score_gate": {
            "passed": real_gate,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
    }
    np.savez(
        output / "projection.npz",
        feature_names=np.asarray(FEATURES),
        score_center=score_center,
        score_scale=score_scale,
        **projection,
    )
    (output / "real_only_metrics.json").write_text(
        json.dumps(gate_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(gate_metrics, indent=2), flush=True)
    if not (pseudo_gate and real_gate):
        (output / "report.md").write_text(
            "# Real-only Nyquist surrogate\n\nA frozen real-only gate failed; no fake image was read.\n",
            encoding="utf-8",
        )
        return
    for parent in protocol["deferred_test_parents"]:
        if dmfa.sha256(Path(str(parent["path"]))).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent mismatch: {parent['path']}")
    test_frames = {
        "genimage": pd.read_csv(protocol["data"]["genimage_features"]),
        "chameleon_a": pd.read_csv(protocol["data"]["chameleon_block_a_features"]),
        "chameleon_b": pd.read_csv(protocol["data"]["chameleon_block_b_features"]),
    }
    for name, frame in test_frames.items():
        if "generator" not in frame:
            frame["generator"] = np.where(
                frame["label"].astype(str).str.lower().eq("real"), "real", "fake"
            )
        add_score(frame, projection, score_center, score_scale)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
    combined = pd.concat(
        (test_frames["chameleon_a"], test_frames["chameleon_b"]), ignore_index=True
    )
    gen = generator_metrics(test_frames["genimage"], score)
    result = {
        "threshold": threshold,
        "heldout_fpr": fpr,
        "genimage": {
            **metrics(test_frames["genimage"], score, threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": metrics(test_frames["chameleon_a"], score, threshold),
        "chameleon_b": metrics(test_frames["chameleon_b"], score, threshold),
        "chameleon_combined": metrics(combined, score, threshold),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = (
        "# Real-only Nyquist-surrogate result\n\n"
        f"Surrogate coordinates: **{audit['selected_count']}**; "
        f"pair-AUCs: {pseudo_aucs}.\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**, minimum "
        f"**{gen['minimum']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
