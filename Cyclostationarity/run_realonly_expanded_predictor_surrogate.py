from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_cise_p3_dev as p3
import run_dmfa0 as dmfa
import run_realonly_nyquist_surrogate as v1
import run_realonly_nyquist_surrogate_v2 as v2
from cyclo_pilot.conditional_spectral import (
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_target_names,
)


FEATURES = list(conditional_residual_feature_names())
SCORE = "S_expanded_real_surrogate"


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent mismatch: {path}")


def predict_raw_and_standardized_mse(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: torch.nn.Module,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = np.asarray([len(token[0]) for token in tokens], dtype=np.int64)
    if len(set(lengths.tolist())) != 1:
        raise RuntimeError("Predictor validation tokens have unequal patch counts")
    context = np.concatenate([token[0] for token in tokens])
    target = np.concatenate([token[1] for token in tokens])
    context_z = np.clip(
        (context - transforms["context_center"][None, :])
        / transforms["context_scale"][None, :],
        -8,
        8,
    )
    prediction_z = p3.predict_array(model, context_z, device)
    target_z = (target - transforms["target_center"][None, :]) / transforms[
        "target_scale"
    ][None, :]
    prediction_raw = (
        prediction_z * transforms["target_scale"][None, :]
        + transforms["target_center"][None, :]
    )
    patches = int(lengths[0])
    conditional_mse = np.mean(
        (target_z - prediction_z).reshape(len(tokens), patches, -1) ** 2,
        axis=1,
    )
    unconditional_mse = np.mean(
        target_z.reshape(len(tokens), patches, -1) ** 2, axis=1
    )
    return conditional_mse, unconditional_mse, prediction_raw


def raw_mse_with_common_scale(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    prediction_raw: np.ndarray,
    common_scale: np.ndarray,
) -> np.ndarray:
    target = np.concatenate([token[1] for token in tokens])
    patches = len(tokens[0][0])
    standardized = (target - prediction_raw) / common_scale[None, :]
    return np.mean(
        standardized.reshape(len(tokens), patches, -1) ** 2, axis=(1, 2)
    )


def source_stratified_bootstrap_mean(
    values: np.ndarray,
    metadata: pd.DataFrame,
    sources: list[str],
    replicates: int,
    seed: int,
) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    groups = {
        source: np.flatnonzero(metadata["source"].astype(str).eq(source))
        for source in sources
    }
    if any(len(index) == 0 for index in groups.values()):
        raise RuntimeError("A source-stratified bootstrap group is empty")
    point = float(np.mean([np.mean(values[index]) for index in groups.values()]))
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        samples[replicate] = float(
            np.mean(
                [
                    np.mean(values[rng.choice(index, len(index), replace=True)])
                    for index in groups.values()
                ]
            )
        )
    return point, np.quantile(samples, (0.025, 0.975)).tolist()


def source_stratified_bootstrap_relative(
    numerator: np.ndarray,
    denominator: np.ndarray,
    metadata: pd.DataFrame,
    sources: list[str],
    replicates: int,
    seed: int,
) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    groups = {
        source: np.flatnonzero(metadata["source"].astype(str).eq(source))
        for source in sources
    }
    point = float(
        np.mean(
            [
                np.mean(numerator[index]) / max(np.mean(denominator[index]), 1e-12)
                - 1.0
                for index in groups.values()
            ]
        )
    )
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        ratios = []
        for index in groups.values():
            sampled = np.random.default_rng(
                rng.integers(0, np.iinfo(np.int64).max)
            ).choice(index, len(index), replace=True)
            ratios.append(
                np.mean(numerator[sampled])
                / max(np.mean(denominator[sampled]), 1e-12)
                - 1.0
            )
        samples[replicate] = float(np.mean(ratios))
    return point, np.quantile(samples, (0.025, 0.975)).tolist()


def expanded_predictor_gate(
    validation_tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    validation_meta: pd.DataFrame,
    new_model: torch.nn.Module,
    new_transforms: dict[str, np.ndarray],
    old_model: torch.nn.Module,
    old_transforms: dict[str, np.ndarray],
    device: torch.device,
    protocol: dict[str, object],
) -> dict[str, object]:
    new_cond, new_uncond, new_prediction_raw = predict_raw_and_standardized_mse(
        validation_tokens, new_model, new_transforms, device
    )
    _, _, old_prediction_raw = predict_raw_and_standardized_mse(
        validation_tokens, old_model, old_transforms, device
    )
    new_raw_mse = raw_mse_with_common_scale(
        validation_tokens, new_prediction_raw, old_transforms["target_scale"]
    )
    old_raw_mse = raw_mse_with_common_scale(
        validation_tokens, old_prediction_raw, old_transforms["target_scale"]
    )
    config = protocol["predictor_gate"]
    sources = [str(value) for value in config["sources"]]
    old_sources = [str(value) for value in config["old_sources"]]
    new_sources = [str(value) for value in config["new_sources"]]
    replicates = int(config["bootstrap_replicates"])
    gain_per_image = np.mean(new_uncond - new_cond, axis=1)
    gain_point, gain_ci = source_stratified_bootstrap_mean(
        gain_per_image,
        validation_meta,
        sources,
        replicates,
        int(protocol["seed"]) + 11,
    )
    new_source_gain, new_source_gain_ci = source_stratified_bootstrap_mean(
        old_raw_mse - new_raw_mse,
        validation_meta,
        new_sources,
        replicates,
        int(protocol["seed"]) + 12,
    )
    old_source_relative, old_source_relative_ci = source_stratified_bootstrap_relative(
        new_raw_mse,
        old_raw_mse,
        validation_meta,
        old_sources,
        replicates,
        int(protocol["seed"]) + 13,
    )
    by_source = {}
    for source in sources:
        index = np.flatnonzero(validation_meta["source"].astype(str).eq(source))
        conditional = np.mean(new_cond[index], axis=0)
        unconditional = np.mean(new_uncond[index], axis=0)
        improved = conditional < unconditional
        by_source[source] = {
            "conditional_mse": conditional.tolist(),
            "unconditional_mse": unconditional.tolist(),
            "targets_improved": int(np.sum(improved)),
            "relative_mse_improvement": float(
                1.0 - np.mean(conditional) / max(np.mean(unconditional), 1e-12)
            ),
        }
    passed = bool(
        gain_ci[0] > 0
        and all(
            row["targets_improved"] >= int(config["targets_improved_per_source_at_least"])
            for row in by_source.values()
        )
        and new_source_gain_ci[0] > 0
        and old_source_relative_ci[1]
        <= float(config["old_source_relative_mse_noninferiority_at_most"])
    )
    return {
        "passed": passed,
        "source_macro_mse_gain": gain_point,
        "source_macro_mse_gain_ci95": gain_ci,
        "new_sources_old_minus_new_raw_mse": new_source_gain,
        "new_sources_old_minus_new_raw_mse_ci95": new_source_gain_ci,
        "old_sources_new_over_old_mse_minus_one": old_source_relative,
        "old_sources_new_over_old_mse_minus_one_ci95": old_source_relative_ci,
        "by_source": by_source,
    }


def save_feature_sidecar(
    path: Path,
    manifest_hash: str,
    predictor_hash: str,
    protocol: dict[str, object],
) -> None:
    feature_order_hash = hashlib.sha256(
        json.dumps(FEATURES, separators=(",", ":")).encode()
    ).hexdigest()
    sidecar = {
        "feature_csv_sha256": dmfa.sha256(path),
        "manifest_sha256": manifest_hash,
        "predictor_sha256": predictor_hash,
        "conditional_token_code_sha256": protocol["code_identity"][
            "conditional_spectral_sha256"
        ],
        "preprocessing_code_sha256": protocol["code_identity"]["codec_match_sha256"],
        "feature_order_sha256": feature_order_hash,
    }
    path.with_suffix(".sidecar.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )


def read_test_metadata(path: str, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    keep = [
        column
        for column in ("path", "source", "role", "label", "generator", "content_id")
        if column in frame.columns
    ]
    frame = frame[keep].copy()
    if "source" not in frame:
        frame["source"] = source
    if "role" not in frame:
        frame["role"] = "external_test"
    if "generator" not in frame:
        frame["generator"] = np.where(
            frame["label"].astype(str).str.lower().eq("real"), "real", "fake"
        )
    if "content_id" not in frame:
        frame["content_id"] = frame["path"]
    return frame


def extract_features_fresh(
    name: str,
    metadata: pd.DataFrame,
    resolution: int,
    workers: int,
    model: torch.nn.Module,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    chunk_size = 32
    for start in range(0, len(metadata), chunk_size):
        stop = min(start + chunk_size, len(metadata))
        tokens = p3.extract_tokens(
            metadata["path"].astype(str).tolist()[start:stop],
            resolution,
            workers,
            f"{name} {start}:{stop}",
        )
        rows.append(p3.tokens_to_image_features(tokens, model, transforms, device))
        if stop % 128 == 0 or stop == len(metadata):
            print(f"  {name}: {stop}/{len(metadata)} fresh image features", flush=True)
    return pd.concat(
        [
            metadata.reset_index(drop=True),
            pd.DataFrame(np.concatenate(rows), columns=FEATURES),
        ],
        axis=1,
    )


def main() -> None:
    protocol_path = Path("realonly_expanded_predictor_surrogate_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_expanded_predictor_surrogate")
    output.mkdir(parents=True, exist_ok=True)
    dmfa.seed_everything(int(protocol["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = Path(str(protocol["data"]["real_manifest"]))
    real_meta = pd.read_csv(manifest_path)
    if not real_meta["label"].astype(str).eq("real").all():
        raise RuntimeError("Expanded predictor manifest contains a non-real row")
    if real_meta["path"].astype(str).str.lower().duplicated().any():
        raise RuntimeError("Expanded predictor manifest contains a duplicate path")
    if real_meta["content_sha256"].astype(str).duplicated().any():
        raise RuntimeError("Expanded predictor manifest contains a duplicate content hash")
    if real_meta["phash64"].astype(str).duplicated().any():
        raise RuntimeError("Expanded predictor manifest contains an exact pHash duplicate")
    internal = real_meta.loc[~real_meta["role"].eq("external_heldout_gate")].copy()
    expected = protocol["data"]["expected_internal_counts_per_source"]
    observed = internal.groupby(["source", "role"]).size().unstack(fill_value=0)
    expected_sources = {str(value) for value in protocol["predictor_gate"]["sources"]}
    if set(observed.index.astype(str)) != expected_sources:
        raise RuntimeError("Expanded predictor source set changed")
    for source, row in observed.iterrows():
        for role, count in expected.items():
            if int(row.get(role, 0)) != int(count):
                raise RuntimeError(f"Frozen count mismatch for {source}/{role}")

    resolution = int(protocol["preprocessing"]["resolution"])
    workers = int(protocol["runtime"]["workers"])
    train_meta = real_meta.loc[real_meta["role"].eq("predictor_fit")].reset_index(drop=True)
    validation_meta = real_meta.loc[
        real_meta["role"].eq("predictor_validation")
    ].reset_index(drop=True)
    train_tokens = p3.extract_tokens(
        train_meta["path"].astype(str).tolist(), resolution, workers, "expanded predictor fit"
    )
    validation_tokens = p3.extract_tokens(
        validation_meta["path"].astype(str).tolist(),
        resolution,
        workers,
        "expanded predictor validation",
    )
    model, transforms, epoch_losses = p3.train_predictor(
        train_tokens, protocol, device
    )
    old_model, old_transforms = v1.load_predictor(
        Path(str(protocol["predictor_gate"]["old_predictor_checkpoint"])), device
    )
    predictor_gate = expanded_predictor_gate(
        validation_tokens,
        validation_meta,
        model,
        transforms,
        old_model,
        old_transforms,
        device,
        protocol,
    )
    predictor_path = output / "conditional_predictor.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "context_names": conditional_context_names(),
            "target_names": conditional_target_names(),
            "transforms": transforms,
            "protocol_sha256": dmfa.sha256(protocol_path),
        },
        predictor_path,
    )
    predictor_hash = dmfa.sha256(predictor_path)
    predictor_gate.update(
        {
            "epoch_losses": epoch_losses,
            "device": str(device),
            "predictor_sha256": predictor_hash,
            "fake_images_read_before_gate": 0,
        }
    )
    (output / "predictor_gate.json").write_text(
        json.dumps(predictor_gate, indent=2), encoding="utf-8"
    )
    print(json.dumps(predictor_gate, indent=2), flush=True)
    if not predictor_gate["passed"]:
        (output / "report.md").write_text(
            "# Expanded-real predictor surrogate\n\n"
            "Predictor gate failed; no surrogate test, fake image, or Chameleon file was read.\n",
            encoding="utf-8",
        )
        return

    token_lookup = {
        str(path): token
        for path, token in zip(train_meta["path"], train_tokens, strict=True)
    }
    token_lookup.update(
        {
            str(path): token
            for path, token in zip(validation_meta["path"], validation_tokens, strict=True)
        }
    )
    feature_rows = []
    chunk_size = 32
    for start in range(0, len(real_meta), chunk_size):
        chunk = real_meta.iloc[start : start + chunk_size]
        tokens = []
        missing_paths = []
        missing_positions = []
        for position, path in enumerate(chunk["path"].astype(str)):
            if path in token_lookup:
                tokens.append(token_lookup[path])
            else:
                tokens.append(None)
                missing_paths.append(path)
                missing_positions.append(position)
        if missing_paths:
            extracted = p3.extract_tokens(
                missing_paths, resolution, workers, f"expanded real {start}"
            )
            for position, token in zip(missing_positions, extracted, strict=True):
                tokens[position] = token
        feature_rows.append(p3.tokens_to_image_features(tokens, model, transforms, device))
        if min(start + chunk_size, len(real_meta)) % 200 == 0 or start + chunk_size >= len(real_meta):
            print(f"  expanded real features: {min(start + chunk_size, len(real_meta))}/{len(real_meta)}", flush=True)
    real_features = pd.concat(
        [
            real_meta.reset_index(drop=True),
            pd.DataFrame(np.concatenate(feature_rows), columns=FEATURES),
        ],
        axis=1,
    )
    real_features_path = output / "real_features.csv"
    real_features.to_csv(real_features_path, index=False)
    save_feature_sidecar(
        real_features_path, dmfa.sha256(manifest_path), predictor_hash, protocol
    )

    fit_meta = real_meta.loc[
        real_meta["role"].eq("predictor_fit")
        & real_meta["surrogate_fit"].astype(str).str.lower().eq("true")
    ].reset_index(drop=True)
    surrogate_validation_meta = real_meta.loc[
        real_meta["role"].eq("surrogate_validation")
    ].reset_index(drop=True)
    fit_original = fit_meta.merge(
        real_features[["path", *FEATURES]], on="path", validate="one_to_one"
    )
    validation_original = surrogate_validation_meta.merge(
        real_features[["path", *FEATURES]], on="path", validate="one_to_one"
    )
    if fit_original["path"].astype(str).tolist() != fit_meta["path"].astype(str).tolist():
        raise RuntimeError("Surrogate-fit feature merge changed path order")
    if validation_original["path"].astype(str).tolist() != surrogate_validation_meta[
        "path"
    ].astype(str).tolist():
        raise RuntimeError("Surrogate-validation feature merge changed path order")
    fit_variants, validation_variants = {}, {}
    surrogate_config = protocol["surrogate_projection"]
    for kernel in surrogate_config["fit_kernels"]:
        for factor in surrogate_config["factors"]:
            name = f"{kernel}|factor{int(factor)}"
            fit_variants[name] = v2.extract_surrogate_features(
                fit_meta,
                int(factor),
                str(kernel),
                resolution,
                workers,
                model,
                transforms,
                device,
            )
    for kernel in surrogate_config["validation_kernels"]:
        for factor in surrogate_config["factors"]:
            name = f"{kernel}|factor{int(factor)}"
            validation_variants[name] = v2.extract_surrogate_features(
                surrogate_validation_meta,
                int(factor),
                str(kernel),
                resolution,
                workers,
                model,
                transforms,
                device,
            )
    blur_variants = {
        f"gaussian_blur_radius{float(radius):g}": v2.extract_blur_features(
            surrogate_validation_meta,
            float(radius),
            resolution,
            workers,
            model,
            transforms,
            device,
        )
        for radius in protocol["negative_control"]["gaussian_blur_radii"]
    }
    reference = real_features.loc[real_features["role"].eq("predictor_fit")].copy()
    projection, projection_audit = v2.learn_projection(
        reference,
        fit_meta,
        fit_original[FEATURES].to_numpy(np.float64),
        fit_variants,
        surrogate_validation_meta,
        validation_original[FEATURES].to_numpy(np.float64),
        validation_variants,
        protocol,
    )
    fit_diagnostics = v2.paired_variant_diagnostics(
        fit_meta, fit_original, fit_variants, projection
    )
    validation_diagnostics = v2.paired_variant_diagnostics(
        surrogate_validation_meta, validation_original, validation_variants, projection
    )
    blur_diagnostics = v2.paired_variant_diagnostics(
        surrogate_validation_meta, validation_original, blur_variants, projection
    )
    minimum_validation_auc = min(
        row["two_sample_auroc"] for row in validation_diagnostics.values()
    )
    minimum_source_win = min(
        source_row["paired_win_rate"]
        for row in validation_diagnostics.values()
        for source_row in row["by_source"].values()
    )
    minimum_fit_cosine = min(
        projection_audit["fit_kernel_cosines_by_factor"].values(), default=-1.0
    )
    minimum_validation_cosine = min(
        projection_audit["validation_cross_kernel_cosines"].values(), default=-1.0
    )
    gate_config = protocol["surrogate_gate"]
    surrogate_gate = bool(
        projection_audit["selected_count"] >= int(gate_config["selected_coordinates_at_least"])
        and projection_audit["selected_family_count"]
        >= int(gate_config["selected_semantic_families_at_least"])
        and minimum_validation_auc
        >= float(gate_config["each_validation_variant_pair_auroc_at_least"])
        and minimum_source_win
        >= float(gate_config["each_source_variant_paired_win_rate_at_least"])
        and projection_audit["validation_sign_agreement"]
        >= float(gate_config["validation_sign_agreement_at_least"])
        and projection_audit["strict_validation_coordinate_fraction"]
        >= float(gate_config["strict_validation_coordinate_fraction_at_least"])
        and minimum_fit_cosine
        >= float(gate_config["fit_kernel_direction_cosine_at_least"])
        and minimum_validation_cosine
        >= float(gate_config["validation_kernel_direction_cosine_at_least"])
    )
    specificity_delta = float(
        minimum_validation_auc
        - max(row["two_sample_auroc"] for row in blur_diagnostics.values())
    )

    raw_reference = v2.raw_score(reference, projection)
    score_center = float(np.median(raw_reference))
    score_scale = float(
        max(1.4826 * np.median(np.abs(raw_reference - score_center)), 1e-6)
    )
    real_frames = {
        "reference": reference,
        "calibration": real_features.loc[
            real_features["role"].eq("threshold_calibration")
        ].copy(),
        "heldout": real_features.loc[real_features["role"].eq("heldout_gate")].copy(),
        "external_div2k_valid": real_features.loc[
            real_features["role"].eq("external_heldout_gate")
        ].copy(),
    }
    for frame in real_frames.values():
        frame[SCORE] = (
            v2.raw_score(frame, projection) - score_center
        ) / score_scale
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], SCORE, float(protocol["score"]["real_quantile"])
    )
    heldout_fpr = dmfa.real_fpr(real_frames["heldout"], SCORE, threshold)
    external_fpr = float(np.mean(real_frames["external_div2k_valid"][SCORE] > threshold))
    loso = v2.leave_one_source_out_audit(
        real_frames["calibration"],
        real_frames["heldout"],
        SCORE,
        float(protocol["score"]["real_quantile"]),
    )
    real_gate_config = protocol["real_only_gate"]
    real_gate = bool(
        heldout_fpr["overall"]
        <= float(real_gate_config["heldout_overall_fpr_at_most"])
        and max(heldout_fpr["by_source"].values())
        <= float(real_gate_config["heldout_each_source_fpr_at_most"])
        and external_fpr <= float(real_gate_config["external_div2k_valid_fpr_at_most"])
    )
    real_only_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "predictor_gate": predictor_gate,
        "fake_images_read_before_all_real_gates": 0,
        "surrogate_gate": {
            "passed": surrogate_gate,
            "fit_diagnostics_in_sample": fit_diagnostics,
            "validation_diagnostics": validation_diagnostics,
            **projection_audit,
        },
        "negative_control": {
            "blur_diagnostics": blur_diagnostics,
            "specificity_auc_margin": specificity_delta,
            "sampling_specificity_passed": bool(
                specificity_delta
                >= float(protocol["negative_control"]["specificity_auc_margin_at_least"])
            ),
        },
        "real_score_gate": {
            "passed": real_gate,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": heldout_fpr,
            "external_div2k_valid_fpr": external_fpr,
            "leave_one_source_out_audit": loso,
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
        json.dumps(real_only_metrics, indent=2), encoding="utf-8"
    )
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_only_metrics, indent=2), flush=True)
    if not (surrogate_gate and real_gate):
        (output / "report.md").write_text(
            "# Expanded-real predictor surrogate\n\n"
            "A frozen real-only gate failed; no fake image or Chameleon file was read.\n",
            encoding="utf-8",
        )
        return

    verify_deferred(protocol)
    tests_meta = {
        "genimage": read_test_metadata(protocol["data"]["genimage_metadata"], "genimage"),
        "chameleon_a": read_test_metadata(protocol["data"]["chameleon_a_metadata"], "chameleon_a"),
        "chameleon_b": read_test_metadata(protocol["data"]["chameleon_b_metadata"], "chameleon_b"),
    }
    tests = {}
    for name, metadata in tests_meta.items():
        tests[name] = extract_features_fresh(
            name,
            metadata,
            resolution,
            workers,
            model,
            transforms,
            device,
        )
        tests[name][SCORE] = (
            v2.raw_score(tests[name], projection) - score_center
        ) / score_scale
        tests[name].to_csv(output / f"{name}_scores.csv", index=False)
        save_feature_sidecar(
            output / f"{name}_scores.csv",
            dmfa.sha256(Path(str(protocol["data"][f"{name}_metadata"]))),
            predictor_hash,
            protocol,
        )
    combined = pd.concat((tests["chameleon_a"], tests["chameleon_b"]), ignore_index=True)
    gen = v1.generator_metrics(tests["genimage"], SCORE)
    results = {
        "threshold": threshold,
        "heldout_fpr": heldout_fpr,
        "external_div2k_valid_fpr": external_fpr,
        "genimage": {
            **v1.metrics(tests["genimage"], SCORE, threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": v1.metrics(tests["chameleon_a"], SCORE, threshold),
        "chameleon_b": v1.metrics(tests["chameleon_b"], SCORE, threshold),
        "chameleon_combined": v1.metrics(combined, SCORE, threshold),
    }
    (output / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    report = (
        "# Expanded-real predictor surrogate\n\n"
        f"Predictor gate: **PASS**. Real gate: **PASS**, heldout FPR "
        f"{heldout_fpr['overall']:.4f}, external DIV2K-valid FPR {external_fpr:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**, minimum **{gen['minimum']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{results['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
