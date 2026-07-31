from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

import run_dmfa0 as dmfa
import run_realonly_nyquist_surrogate as v1
from cyclo_pilot.codec_match import center_crop_rgb, rgb_to_luma
from cyclo_pilot.conditional_spectral import conditional_spectral_tokens


FEATURES = v1.FEATURES
KERNELS = {
    "lanczos_bicubic": (Image.Resampling.LANCZOS, Image.Resampling.BICUBIC),
    "bicubic_bicubic": (Image.Resampling.BICUBIC, Image.Resampling.BICUBIC),
    "box_bicubic": (Image.Resampling.BOX, Image.Resampling.BICUBIC),
}


def feature_family(name: str) -> str:
    if name.startswith("conditional_correlation_"):
        return "cross_target_correlation"
    if name.endswith("_neighbor_autocorrelation"):
        return "spatial_autocorrelation"
    if "ultratail_minus_mid" in name:
        return "ultratail_marginal"
    if "tail_minus_mid" in name:
        return "tail_marginal"
    if "high_fraction_logit" in name:
        return "high_fraction_marginal"
    if "high_entropy" in name:
        return "entropy_marginal"
    if "top10_concentration" in name:
        return "concentration_marginal"
    raise ValueError(f"Unassigned frozen feature family: {name}")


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
    item: tuple[str, int, int, str],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution, factor, kernel_name = item
    if kernel_name not in KERNELS:
        raise ValueError(f"Unknown frozen surrogate kernel: {kernel_name}")
    down_filter, up_filter = KERNELS[kernel_name]
    crop, _, _ = center_crop_rgb(Path(path), resolution)
    down = crop.resize(
        (resolution // factor, resolution // factor), down_filter
    )
    reconstructed = down.resize((resolution, resolution), up_filter)
    luma = rgb_to_luma(jpeg_roundtrip(reconstructed))
    return conditional_spectral_tokens(luma)


def extract_surrogate_features(
    metadata: pd.DataFrame,
    factor: int,
    kernel_name: str,
    resolution: int,
    workers: int,
    model: torch.nn.Module,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    items = [
        (str(path), resolution, factor, kernel_name)
        for path in metadata["path"].astype(str).tolist()
    ]
    tokens = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, token in enumerate(executor.map(surrogate_token, items), 1):
            tokens.append(token)
            if index % 128 == 0 or index == len(items):
                print(
                    f"  {kernel_name} factor-{factor}: {index}/{len(items)}",
                    flush=True,
                )
    return v1.p3.tokens_to_image_features(tokens, model, transforms, device)


def blur_token(
    item: tuple[str, int, float],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution, radius = item
    crop, _, _ = center_crop_rgb(Path(path), resolution)
    blurred = crop.filter(ImageFilter.GaussianBlur(radius=radius))
    luma = rgb_to_luma(jpeg_roundtrip(blurred))
    return conditional_spectral_tokens(luma)


def extract_blur_features(
    metadata: pd.DataFrame,
    radius: float,
    resolution: int,
    workers: int,
    model: torch.nn.Module,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    items = [
        (str(path), resolution, radius)
        for path in metadata["path"].astype(str).tolist()
    ]
    tokens = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, token in enumerate(executor.map(blur_token, items), 1):
            tokens.append(token)
            if index % 128 == 0 or index == len(items):
                print(
                    f"  Gaussian blur radius-{radius:g}: {index}/{len(items)}",
                    flush=True,
                )
    return v1.p3.tokens_to_image_features(tokens, model, transforms, device)


def disjoint_stable_subsets(
    frame: pd.DataFrame, count: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, second = [], []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_hash"] = group["path"].astype(str).map(
            lambda value: hashlib.sha256(
                f"{seed}|{value.lower()}".encode()
            ).hexdigest()
        )
        ordered = group.sort_values("_hash").drop(columns="_hash")
        if len(ordered) < 2 * count:
            raise RuntimeError("Insufficient reference real images for disjoint surrogate splits")
        first.append(ordered.iloc[:count])
        second.append(ordered.iloc[count : 2 * count])
    fit = pd.concat(first, ignore_index=True)
    gate = pd.concat(second, ignore_index=True)
    if set(fit["path"].astype(str).str.lower()) & set(
        gate["path"].astype(str).str.lower()
    ):
        raise RuntimeError("Surrogate direction-fit and gate paths overlap")
    return fit, gate


def paired_effects(
    metadata: pd.DataFrame,
    originals: np.ndarray,
    variants: dict[str, np.ndarray],
    feature_scale: np.ndarray,
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    rows, names = [], []
    pooled = {}
    for variant_name, values in variants.items():
        variant_rows = []
        for source, index in metadata.groupby("source", sort=True).groups.items():
            index = np.asarray(list(index), dtype=np.int64)
            effect = np.median(
                (values[index] - originals[index]) / feature_scale[None, :],
                axis=0,
            )
            rows.append(effect)
            variant_rows.append(effect)
            names.append(f"{source}|{variant_name}")
        pooled[variant_name] = np.median(np.stack(variant_rows), axis=0)
    return np.stack(rows), names, pooled


def cosine(left: np.ndarray, right: np.ndarray, selected: np.ndarray) -> float:
    left = left[selected]
    right = right[selected]
    denominator = max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12)
    return float(np.dot(left, right) / denominator)


def family_balanced_weight(
    selected: np.ndarray,
    signs: np.ndarray,
    minimum_effect: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    weight = np.zeros(len(FEATURES), dtype=np.float64)
    family_quality = {}
    for family in sorted({feature_family(name) for name in FEATURES}):
        indices = np.asarray(
            [
                index
                for index, name in enumerate(FEATURES)
                if selected[index] and feature_family(name) == family
            ],
            dtype=np.int64,
        )
        if len(indices) == 0:
            continue
        coordinate_quality = np.minimum(minimum_effect[indices], 1.0)
        coordinate_quality /= np.sum(coordinate_quality)
        family_quality[family] = float(
            min(np.median(minimum_effect[indices]), 1.0)
        )
        weight[indices] = signs[indices] * coordinate_quality
    if not family_quality:
        return weight, family_quality
    total_quality = sum(family_quality.values())
    for family, quality in family_quality.items():
        indices = np.asarray(
            [
                index
                for index, name in enumerate(FEATURES)
                if selected[index] and feature_family(name) == family
            ],
            dtype=np.int64,
        )
        weight[indices] *= quality / total_quality
    weight /= max(np.sum(np.abs(weight)), 1e-12)
    return weight, family_quality


def learn_projection(
    reference: pd.DataFrame,
    fit_meta: pd.DataFrame,
    fit_original_values: np.ndarray,
    fit_variants: dict[str, np.ndarray],
    validation_meta: pd.DataFrame,
    validation_original_values: np.ndarray,
    validation_variants: dict[str, np.ndarray],
    protocol: dict[str, object],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    center, scale = dmfa.robust_fit(reference[FEATURES].to_numpy(np.float64))
    fit_effects, fit_names, fit_pooled = paired_effects(
        fit_meta, fit_original_values, fit_variants, scale
    )
    signs = np.sign(fit_effects)
    consistent = np.all(signs == signs[0:1], axis=0) & (signs[0] != 0)
    minimum_effect = np.min(np.abs(fit_effects), axis=0)
    fit_kernels = [str(value) for value in protocol["surrogate_projection"]["fit_kernels"]]
    per_kernel_effect = []
    for kernel_name in fit_kernels:
        rows = np.asarray(
            [index for index, name in enumerate(fit_names) if f"|{kernel_name}|" in name],
            dtype=np.int64,
        )
        per_kernel_effect.append(np.median(np.abs(fit_effects[rows]), axis=0))
    per_kernel_effect = np.stack(per_kernel_effect)
    kernel_balance = np.min(per_kernel_effect, axis=0) / np.maximum(
        np.max(per_kernel_effect, axis=0), 1e-12
    )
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
        & (kernel_balance >= float(config["minimum_kernel_balance"]))
    )
    per_kernel_eligible = {}
    per_kernel_masks = []
    for kernel_name in fit_kernels:
        rows = np.asarray(
            [index for index, name in enumerate(fit_names) if f"|{kernel_name}|" in name],
            dtype=np.int64,
        )
        kernel_signs = np.sign(fit_effects[rows])
        kernel_mask = (
            np.all(kernel_signs == kernel_signs[0:1], axis=0)
            & (kernel_signs[0] != 0)
            & (
                np.min(np.abs(fit_effects[rows]), axis=0)
                >= float(config["minimum_stable_effect"])
            )
            & (source_shift <= float(config["maximum_real_source_shift"]))
        )
        per_kernel_masks.append(kernel_mask)
        per_kernel_eligible[kernel_name] = {
            "count": int(np.sum(kernel_mask)),
            "features": [
                FEATURES[index] for index in np.flatnonzero(kernel_mask)
            ],
        }
    eligible_union = np.logical_or.reduce(per_kernel_masks)
    eligible_intersection = np.logical_and.reduce(per_kernel_masks)
    eligible_jaccard = float(
        np.sum(eligible_intersection) / max(np.sum(eligible_union), 1)
    )
    weight, family_quality = family_balanced_weight(
        selected, signs[0], minimum_effect
    )

    validation_effects, validation_names, validation_pooled = paired_effects(
        validation_meta,
        validation_original_values,
        validation_variants,
        scale,
    )
    if np.any(selected):
        expected = np.sign(weight[selected])[None, :]
        validation_sign_agreement = float(
            np.mean(np.sign(validation_effects[:, selected]) == expected)
        )
        strict_validation_coordinate_fraction = float(
            np.mean(
                np.all(
                    np.sign(validation_effects[:, selected]) == expected,
                    axis=0,
                )
            )
        )
    else:
        validation_sign_agreement = 0.0
        strict_validation_coordinate_fraction = 0.0
    fit_kernel_cosines = {}
    validation_cross_kernel_cosines = {}
    scale_cosines = {}
    factors = [int(value) for value in config["factors"]]
    validation_kernels = [str(value) for value in config["validation_kernels"]]
    if np.any(selected):
        for factor in factors:
            first_name = f"{fit_kernels[0]}|factor{factor}"
            second_name = f"{fit_kernels[1]}|factor{factor}"
            fit_kernel_cosines[f"factor{factor}"] = cosine(
                fit_pooled[first_name], fit_pooled[second_name], selected
            )
            fit_mean = 0.5 * (fit_pooled[first_name] + fit_pooled[second_name])
            for validation_kernel in validation_kernels:
                validation_name = f"{validation_kernel}|factor{factor}"
                validation_cross_kernel_cosines[
                    f"{validation_kernel}|factor{factor}"
                ] = cosine(fit_mean, validation_pooled[validation_name], selected)
        for kernel_name in [*fit_kernels, *validation_kernels]:
            scale_cosines[kernel_name] = cosine(
                (
                    fit_pooled
                    if kernel_name in fit_kernels
                    else validation_pooled
                )[f"{kernel_name}|factor{factors[0]}"],
                (
                    fit_pooled
                    if kernel_name in fit_kernels
                    else validation_pooled
                )[f"{kernel_name}|factor{factors[1]}"],
                selected,
            )
    projection = {
        "center": center,
        "scale": scale,
        "weight": weight,
        "selected": selected.astype(np.int8),
        "minimum_effect": minimum_effect,
        "source_shift": source_shift,
        "kernel_balance": kernel_balance,
        "fit_effects": fit_effects,
        "fit_effect_group_names": np.asarray(fit_names),
        "validation_effects": validation_effects,
        "validation_effect_group_names": np.asarray(validation_names),
    }
    selected_families = sorted(
        {feature_family(FEATURES[index]) for index in np.flatnonzero(selected)}
    )
    audit = {
        "fit_effect_groups": fit_names,
        "validation_effect_groups": validation_names,
        "selected_count": int(np.sum(selected)),
        "selected_features": [FEATURES[index] for index in np.flatnonzero(selected)],
        "selected_families": selected_families,
        "selected_family_count": len(selected_families),
        "family_quality": family_quality,
        "per_fit_kernel_eligible_coordinates": per_kernel_eligible,
        "fit_kernel_eligible_intersection_count": int(
            np.sum(eligible_intersection)
        ),
        "fit_kernel_eligible_union_count": int(np.sum(eligible_union)),
        "fit_kernel_eligible_jaccard": eligible_jaccard,
        "selected_minimum_effects": {
            FEATURES[index]: float(minimum_effect[index])
            for index in np.flatnonzero(selected)
        },
        "selected_kernel_balance": {
            FEATURES[index]: float(kernel_balance[index])
            for index in np.flatnonzero(selected)
        },
        "fit_kernel_cosines_by_factor": fit_kernel_cosines,
        "validation_cross_kernel_cosines": validation_cross_kernel_cosines,
        "scale_cosines_by_kernel": scale_cosines,
        "validation_sign_agreement": validation_sign_agreement,
        "strict_validation_coordinate_fraction": strict_validation_coordinate_fraction,
        "fit_effect_matrix": fit_effects.tolist(),
        "validation_effect_matrix": validation_effects.tolist(),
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
    frame["S_nyquist_surrogate_v2"] = (
        raw_score(frame, projection) - score_center
    ) / score_scale


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent mismatch: {path}")


def paired_variant_diagnostics(
    metadata: pd.DataFrame,
    original_frame: pd.DataFrame,
    variants: dict[str, np.ndarray],
    projection: dict[str, np.ndarray],
) -> dict[str, dict[str, object]]:
    original_score = raw_score(original_frame, projection)
    output = {}
    for name, values in variants.items():
        variant = original_frame.copy()
        variant.loc[:, FEATURES] = values
        degraded_score = raw_score(variant, projection)
        delta = degraded_score - original_score
        by_source = {}
        for source, index in metadata.groupby("source", sort=True).groups.items():
            index = np.asarray(list(index), dtype=np.int64)
            by_source[str(source)] = {
                "paired_win_rate": float(np.mean(delta[index] > 0)),
                "paired_median_delta": float(np.median(delta[index])),
            }
        output[name] = {
            "two_sample_auroc": v1.pair_auc(original_score, degraded_score),
            "paired_win_rate": float(np.mean(delta > 0)),
            "paired_median_delta": float(np.median(delta)),
            "by_source": by_source,
        }
    return output


def leave_one_source_out_audit(
    calibration: pd.DataFrame,
    heldout: pd.DataFrame,
    score: str,
    quantile: float,
) -> dict[str, dict[str, float]]:
    output = {}
    for source in sorted(calibration["source"].astype(str).unique()):
        other = calibration.loc[~calibration["source"].astype(str).eq(source)]
        thresholds = [
            dmfa.higher_quantile(group[score].to_numpy(np.float64), quantile)
            for _, group in other.groupby("source", sort=True)
        ]
        threshold = float(max(thresholds))
        target = heldout.loc[heldout["source"].astype(str).eq(source), score]
        output[source] = {
            "threshold_from_other_sources": threshold,
            "excluded_source_heldout_fpr": float(np.mean(target.to_numpy() > threshold)),
        }
    return output


def main() -> None:
    protocol_path = Path("realonly_nyquist_surrogate_v2_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_nyquist_surrogate_v2")
    output.mkdir(parents=True, exist_ok=True)
    dmfa.seed_everything(int(protocol["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transforms = v1.load_predictor(
        Path(str(protocol["predictor"]["checkpoint"])), device
    )
    real = dmfa.read_real_metadata(Path(str(protocol["data"]["real_metadata"])))
    real_features = pd.read_csv(Path(str(protocol["data"]["real_original_features"])))
    if real_features["path"].astype(str).tolist() != real["path"].astype(str).tolist():
        raise RuntimeError("Frozen expanded-real feature order differs from its manifest")
    reference_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    calibration_meta = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    reference = real_features.loc[real_features["role"].eq("reference_fit")].copy()
    fit_meta, validation_meta = disjoint_stable_subsets(
        reference_meta,
        int(protocol["surrogate_projection"]["images_per_source"]),
        int(protocol["seed"]),
    )
    for name, frame in (("direction_fit", fit_meta), ("surrogate_gate", validation_meta)):
        counts = frame.groupby("source").size().to_dict()
        expected = int(protocol["surrogate_projection"]["images_per_source"])
        if set(counts.values()) != {expected}:
            raise RuntimeError(f"{name} split is not source balanced: {counts}")
        frame.to_csv(output / f"{name}_real_manifest.csv", index=False)
    fit_original = fit_meta.merge(
        real_features[["path", *FEATURES]],
        on="path",
        how="left",
        validate="one_to_one",
    )
    validation_original = validation_meta.merge(
        real_features[["path", *FEATURES]],
        on="path",
        how="left",
        validate="one_to_one",
    )
    if fit_original[FEATURES].isna().any().any() or validation_original[
        FEATURES
    ].isna().any().any():
        raise RuntimeError("A frozen surrogate split lacks original real features")
    if fit_original["path"].astype(str).tolist() != fit_meta["path"].astype(str).tolist():
        raise RuntimeError("Direction-fit merge changed the frozen path order")
    if validation_original["path"].astype(str).tolist() != validation_meta[
        "path"
    ].astype(str).tolist():
        raise RuntimeError("Surrogate-gate merge changed the frozen path order")
    fit_original_values = fit_original[FEATURES].to_numpy(np.float64)
    validation_original_values = validation_original[FEATURES].to_numpy(np.float64)
    fit_variants, validation_variants = {}, {}
    for kernel_name in protocol["surrogate_projection"]["fit_kernels"]:
        for factor in protocol["surrogate_projection"]["factors"]:
            name = f"{kernel_name}|factor{int(factor)}"
            fit_variants[name] = extract_surrogate_features(
                fit_meta,
                int(factor),
                str(kernel_name),
                int(protocol["preprocessing"]["resolution"]),
                int(protocol["runtime"]["workers"]),
                model,
                transforms,
                device,
            )
    for kernel_name in protocol["surrogate_projection"]["validation_kernels"]:
        for factor in protocol["surrogate_projection"]["factors"]:
            name = f"{kernel_name}|factor{int(factor)}"
            validation_variants[name] = extract_surrogate_features(
                validation_meta,
                int(factor),
                str(kernel_name),
                int(protocol["preprocessing"]["resolution"]),
                int(protocol["runtime"]["workers"]),
                model,
                transforms,
                device,
            )
    blur_variants = {}
    for radius in protocol["negative_control"]["gaussian_blur_radii"]:
        name = f"gaussian_blur_radius{float(radius):g}"
        blur_variants[name] = extract_blur_features(
            validation_meta,
            float(radius),
            int(protocol["preprocessing"]["resolution"]),
            int(protocol["runtime"]["workers"]),
            model,
            transforms,
            device,
        )
    projection, audit = learn_projection(
        reference,
        fit_meta,
        fit_original_values,
        fit_variants,
        validation_meta,
        validation_original_values,
        validation_variants,
        protocol,
    )
    fit_diagnostics = paired_variant_diagnostics(
        fit_meta, fit_original, fit_variants, projection
    )
    validation_diagnostics = paired_variant_diagnostics(
        validation_meta, validation_original, validation_variants, projection
    )
    blur_diagnostics = paired_variant_diagnostics(
        validation_meta, validation_original, blur_variants, projection
    )
    minimum_validation_auc = min(
        row["two_sample_auroc"] for row in validation_diagnostics.values()
    )
    minimum_validation_source_win_rate = min(
        source_row["paired_win_rate"]
        for row in validation_diagnostics.values()
        for source_row in row["by_source"].values()
    )
    minimum_fit_kernel_cosine = min(
        audit["fit_kernel_cosines_by_factor"].values(), default=-1.0
    )
    minimum_validation_kernel_cosine = min(
        audit["validation_cross_kernel_cosines"].values(), default=-1.0
    )
    gate_config = protocol["surrogate_gate"]
    surrogate_gate = bool(
        audit["selected_count"]
        >= int(gate_config["selected_coordinates_at_least"])
        and audit["selected_family_count"]
        >= int(gate_config["selected_semantic_families_at_least"])
        and minimum_validation_auc
        >= float(gate_config["each_validation_variant_pair_auroc_at_least"])
        and minimum_validation_source_win_rate
        >= float(gate_config["each_source_variant_paired_win_rate_at_least"])
        and audit["validation_sign_agreement"]
        >= float(gate_config["validation_sign_agreement_at_least"])
        and audit["strict_validation_coordinate_fraction"]
        >= float(gate_config["strict_validation_coordinate_fraction_at_least"])
        and minimum_fit_kernel_cosine
        >= float(gate_config["fit_kernel_direction_cosine_at_least"])
        and minimum_validation_kernel_cosine
        >= float(gate_config["validation_kernel_direction_cosine_at_least"])
    )
    minimum_downup_auc = minimum_validation_auc
    maximum_blur_auc = max(
        row["two_sample_auroc"] for row in blur_diagnostics.values()
    )
    specificity_delta = float(minimum_downup_auc - maximum_blur_auc)
    specificity_passed = bool(
        specificity_delta
        >= float(protocol["negative_control"]["specificity_auc_margin_at_least"])
    )
    real_frames = {
        "reference": reference,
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
    score = "S_nyquist_surrogate_v2"
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], score, threshold)
    leave_one_source_out = leave_one_source_out_audit(
        real_frames["calibration"],
        real_frames["heldout"],
        score,
        float(protocol["score"]["real_quantile"]),
    )
    real_gate_config = protocol["real_only_gate"]
    real_gate = bool(
        fpr["overall"]
        <= float(real_gate_config["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(real_gate_config["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_images_read_before_gate": 0,
        "real_split_manifests": {
            "direction_fit": {
                "path": str(output / "direction_fit_real_manifest.csv"),
                "sha256": dmfa.sha256(output / "direction_fit_real_manifest.csv"),
            },
            "surrogate_gate": {
                "path": str(output / "surrogate_gate_real_manifest.csv"),
                "sha256": dmfa.sha256(output / "surrogate_gate_real_manifest.csv"),
            },
        },
        "surrogate_gate": {
            "passed": surrogate_gate,
            "fit_diagnostics_in_sample": fit_diagnostics,
            "validation_diagnostics_disjoint_real": validation_diagnostics,
            **audit,
        },
        "negative_control": {
            "blocking_detector_evaluation": False,
            "blur_diagnostics": blur_diagnostics,
            "minimum_downup_auroc": minimum_downup_auc,
            "maximum_blur_auroc": maximum_blur_auc,
            "specificity_auc_margin": specificity_delta,
            "sampling_specificity_passed": specificity_passed,
            "interpretation_if_failed": "generic low-pass surrogate; no sampling-specific attribution",
        },
        "real_score_gate": {
            "passed": real_gate,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
            "leave_one_source_out_audit": leave_one_source_out,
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
        json.dumps(real_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics, indent=2), flush=True)
    if not (surrogate_gate and real_gate):
        failures = []
        if not surrogate_gate:
            failures.append("surrogate transfer gate")
        if not real_gate:
            failures.append("real FPR gate")
        (output / "report.md").write_text(
            "# Real-only Nyquist surrogate v2\n\n"
            f"Frozen gate failure: **{', '.join(failures)}**. "
            "No fake feature file was read.\n",
            encoding="utf-8",
        )
        return
    verify_deferred(protocol)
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
    gen = v1.generator_metrics(test_frames["genimage"], score)
    result = {
        "threshold": threshold,
        "heldout_fpr": fpr,
        "genimage": {
            **v1.metrics(test_frames["genimage"], score, threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": v1.metrics(test_frames["chameleon_a"], score, threshold),
        "chameleon_b": v1.metrics(test_frames["chameleon_b"], score, threshold),
        "chameleon_combined": v1.metrics(combined, score, threshold),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = (
        "# Cross-kernel Nyquist-surrogate v2\n\n"
        f"Selected coordinates: **{audit['selected_count']}**.\n\n"
        f"Selected semantic families: **{audit['selected_family_count']}**.\n\n"
        f"Heldout-kernel sign agreement: **{audit['validation_sign_agreement']:.4f}**.\n\n"
        f"Gaussian-blur specificity margin: **{specificity_delta:.4f}** "
        f"({'PASS' if specificity_passed else 'FAIL'}).\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**, minimum "
        f"**{gen['minimum']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
