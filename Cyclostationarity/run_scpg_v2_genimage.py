from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import (
    extract_gain_features,
    load_full_predictor,
    reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.data import image_files


V1_DIRECTION = np.asarray(
    [
        0.568125477466002,
        -0.031009573786721624,
        -0.06050135750640936,
        0.8051487419102261,
        -0.03818412988651939,
        -0.08730175472151681,
        0.11833303917291184,
        0.00042952368465664563,
        -0.0355586912683069,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class LinearScore:
    family: str
    coefficient: np.ndarray
    intercept: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return (
            feature_matrix(frame, self.family) @ self.coefficient
            + self.intercept
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "coefficient": self.coefficient.tolist(),
            "intercept": self.intercept,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Develop and evaluate frozen SCPG-v2 on GenImage-Tiny."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_v2_genimage_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_v2_genimage"),
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("references", "references_sha256"),
        ("predictor_split", "predictor_split_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    exclusions = protocol["data"]["prior_use_exclusions"]
    for path_string, expected_hash in exclusions.items():
        path = Path(path_string)
        if sha256(path).lower() != str(expected_hash).lower():
            raise RuntimeError(f"Prior-use manifest mismatch: {path}")


def walk_paths(value: object, output: set[str], names: set[str]) -> None:
    if isinstance(value, str):
        path = Path(value)
        if path.suffix:
            output.add(str(path.resolve()).lower())
            names.add(path.name.lower())
    elif isinstance(value, list):
        for item in value:
            walk_paths(item, output, names)
    elif isinstance(value, dict):
        for item in value.values():
            walk_paths(item, output, names)


def exclusions(
    protocol: dict[str, object],
) -> tuple[set[str], set[str], set[str]]:
    prior_paths: set[str] = set()
    prior_names: set[str] = set()
    for path_string in protocol["data"]["prior_use_exclusions"]:
        payload = json.loads(
            Path(path_string).read_text(encoding="utf-8")
        )
        walk_paths(payload, prior_paths, prior_names)
    predictor = json.loads(
        Path(str(protocol["parent"]["predictor_split"])).read_text(
            encoding="utf-8"
        )
    )
    predictor_names = {
        Path(path).name.lower()
        for values in predictor.values()
        for path in values
    }
    return prior_paths, prior_names, predictor_names


def eligible(paths: list[Path], resolution: int) -> list[Path]:
    output: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def choose(
    paths: list[Path], count: int, seed: int
) -> list[Path]:
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    if len(paths) < count:
        raise RuntimeError(
            f"Only {len(paths)} eligible images for requested {count}"
        )
    return paths[:count]


def build_manifest(
    protocol: dict[str, object], resolution: int
) -> dict[str, object]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    mapping = dict(data["generators"])
    canonical = str(data["canonical_real_directory"])
    prior_paths, prior_names, predictor_names = exclusions(protocol)
    seed = int(protocol["seed"])
    train_count = data["train_count"]
    val_count = data["validation_count"]

    train_real_dir = root / canonical / "train" / "nature"
    train_real_candidates = [
        path
        for path in eligible(image_files(train_real_dir), resolution)
        if path.name.lower() not in predictor_names
        and str(path.resolve()).lower() not in prior_paths
    ]
    val_real_dir = root / canonical / "val" / "nature"
    val_real_candidates = [
        path
        for path in eligible(image_files(val_real_dir), resolution)
        if path.name.lower() not in prior_names
        and str(path.resolve()).lower() not in prior_paths
    ]
    output: dict[str, object] = {
        "selection_before_scores": True,
        "resolution": resolution,
        "train": {
            "real": [
                str(path)
                for path in choose(
                    train_real_candidates,
                    int(train_count["real"]),
                    seed + 1000,
                )
            ],
            "fake": {},
        },
        "validation": {
            "real": [
                str(path)
                for path in choose(
                    val_real_candidates,
                    int(val_count["real"]),
                    seed + 2000,
                )
            ],
            "fake": {},
        },
        "eligible_counts": {
            "train_real": len(train_real_candidates),
            "validation_real": len(val_real_candidates),
            "fake": {},
        },
    }
    for generator_index, (directory, generator) in enumerate(
        mapping.items()
    ):
        output["eligible_counts"]["fake"][generator] = {}
        for split_index, split in enumerate(("train", "validation")):
            disk_split = "train" if split == "train" else "val"
            directory_path = root / directory / disk_split / "ai"
            candidates = [
                path
                for path in eligible(
                    image_files(directory_path), resolution
                )
                if str(path.resolve()).lower() not in prior_paths
            ]
            output["eligible_counts"]["fake"][generator][split] = len(
                candidates
            )
            count = (
                int(train_count["fake_per_generator"])
                if split == "train"
                else int(val_count["fake_per_generator"])
            )
            selected = choose(
                candidates,
                count,
                seed
                + 10000
                + generator_index * 100
                + split_index,
            )
            output[split]["fake"][generator] = [
                str(path) for path in selected
            ]
    return output


def extract_rows(
    real_paths: list[Path],
    fake_paths: dict[str, list[Path]],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    reference_gm: object,
    reference_gmn: object,
) -> pd.DataFrame:
    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    groups = [("real", "real", real_paths)]
    groups.extend(
        ("fake", generator, paths)
        for generator, paths in fake_paths.items()
    )
    rows: list[dict[str, object]] = []
    for label, generator, paths in groups:
        print(
            f"Extracting {label} {generator}: {len(paths)}",
            flush=True,
        )
        batch = extract_gain_features(
            paths,
            model,
            checkpoint,
            device,
            wavelet_config,
            border,
            luma_loader=q75_loader,
        )
        gm_values = batch.gains[:, :, :1]
        gm_z = (
            gm_values - reference_gm.median[None, :, :]
        ) / reference_gm.scale[None, :, :]
        gm_z -= reference_gm.location[None, :, :]
        gmn_z = (
            batch.gains - reference_gmn.median[None, :, :]
        ) / reference_gmn.scale[None, :, :]
        gmn_z -= reference_gmn.location[None, :, :]
        t_gm, _ = score_crw(batch.gains, reference_gm)
        t_gmn, _ = score_crw(batch.gains, reference_gmn)
        for index, path in enumerate(batch.paths):
            row: dict[str, object] = {
                "path": path,
                "label": label,
                "generator": generator,
                "T_GM": float(t_gm[index]),
                "T_GMN": float(t_gmn[index]),
                "SCPG_v1": float(
                    gm_z[index, :, 0] @ V1_DIRECTION
                ),
            }
            for band_index, band_name in enumerate(
                batch.subband_names
            ):
                row[f"gm_{band_name}"] = float(
                    gm_z[index, band_index, 0]
                )
                row[f"nll_{band_name}"] = float(
                    gmn_z[index, band_index, 1]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    gm = [column for column in frame if column.startswith("gm_")]
    nll = [column for column in frame if column.startswith("nll_")]
    return gm, nll


def feature_matrix(frame: pd.DataFrame, family: str) -> np.ndarray:
    gm_columns, nll_columns = feature_columns(frame)
    gm = frame[gm_columns].to_numpy(dtype=np.float64)
    if family == "gm":
        return gm
    nll = frame[nll_columns].to_numpy(dtype=np.float64)
    signed = np.concatenate((gm, nll), axis=1)
    if family == "gmn":
        return signed
    if family == "gmnq":
        return np.concatenate((signed, signed**2), axis=1)
    raise ValueError(f"Unknown feature family: {family}")


def equal_group_covariance(
    real: np.ndarray, fake: dict[str, np.ndarray]
) -> np.ndarray:
    groups = [real] + list(fake.values())
    covariance = np.zeros(
        (real.shape[1], real.shape[1]), dtype=np.float64
    )
    for group in groups:
        centered = group - np.mean(group, axis=0, keepdims=True)
        covariance += centered.T @ centered / max(len(group) - 1, 1)
    return covariance / len(groups)


def fit_lda(
    real_frame: pd.DataFrame,
    fake_frames: dict[str, pd.DataFrame],
    family: str,
    alpha: float,
) -> LinearScore:
    real = feature_matrix(real_frame, family)
    fake = {
        generator: feature_matrix(frame, family)
        for generator, frame in fake_frames.items()
    }
    fake_center = np.mean(
        np.stack(
            [np.mean(values, axis=0) for values in fake.values()]
        ),
        axis=0,
    )
    real_center = np.mean(real, axis=0)
    delta = fake_center - real_center
    covariance = equal_group_covariance(real, fake)
    isotropic = (
        np.trace(covariance) / covariance.shape[0]
    ) * np.eye(covariance.shape[0])
    shrunk = (1.0 - alpha) * covariance + alpha * isotropic
    coefficient = np.linalg.pinv(shrunk, rcond=1e-10) @ delta
    norm = float(np.linalg.norm(coefficient))
    if norm <= 1e-12:
        raise RuntimeError("Degenerate LDA direction")
    coefficient /= norm
    intercept = -0.5 * float(
        (real_center + fake_center) @ coefficient
    )
    return LinearScore(family, coefficient, intercept)


def fit_logistic(
    real_frame: pd.DataFrame,
    fake_frames: dict[str, pd.DataFrame],
    family: str,
    c_value: float,
) -> LinearScore:
    real = feature_matrix(real_frame, family)
    fake_arrays = [
        feature_matrix(frame, family)
        for frame in fake_frames.values()
    ]
    x = np.concatenate([real] + fake_arrays, axis=0)
    y = np.concatenate(
        [
            np.zeros(len(real), dtype=np.int64),
            *[
                np.ones(len(values), dtype=np.int64)
                for values in fake_arrays
            ],
        ]
    )
    weights = np.empty(len(y), dtype=np.float64)
    weights[: len(real)] = 0.5 / len(real)
    offset = len(real)
    for values in fake_arrays:
        weights[offset : offset + len(values)] = (
            0.5 / len(fake_arrays) / len(values)
        )
        offset += len(values)
    weights *= len(weights)
    classifier = LogisticRegression(
        C=c_value,
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        random_state=0,
    ).fit(x, y, sample_weight=weights)
    return LinearScore(
        family,
        classifier.coef_[0].astype(np.float64),
        float(classifier.intercept_[0]),
    )


def candidates(protocol: dict[str, object]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    specification = protocol["candidate_models"]
    for family in specification["lda_shrinkage"]["feature_families"]:
        for alpha in specification["lda_shrinkage"]["alpha"]:
            output.append(
                {
                    "name": f"lda_{family}_a{alpha}",
                    "kind": "lda",
                    "family": family,
                    "value": float(alpha),
                }
            )
    for family in specification["logistic_l2"]["feature_families"]:
        for c_value in specification["logistic_l2"]["C"]:
            output.append(
                {
                    "name": f"logistic_{family}_c{c_value}",
                    "kind": "logistic",
                    "family": family,
                    "value": float(c_value),
                }
            )
    return output


def fit_candidate(
    candidate: dict[str, object],
    real: pd.DataFrame,
    fake: dict[str, pd.DataFrame],
) -> LinearScore:
    if candidate["kind"] == "lda":
        return fit_lda(
            real,
            fake,
            str(candidate["family"]),
            float(candidate["value"]),
        )
    return fit_logistic(
        real,
        fake,
        str(candidate["family"]),
        float(candidate["value"]),
    )


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def select_candidate(
    train: pd.DataFrame,
    generator_names: list[str],
    protocol: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generator_names
    }
    results: dict[str, object] = {}
    for candidate in candidates(protocol):
        fold_auc = {}
        for held_out in generator_names:
            fitted = fit_candidate(
                candidate,
                real.iloc[:128],
                {
                    generator: frame.iloc[:128]
                    for generator, frame in fake.items()
                    if generator != held_out
                },
            )
            fold_auc[held_out] = auc(
                fitted.score(real.iloc[128:256]),
                fitted.score(fake[held_out].iloc[128:256]),
            )
        values = list(fold_auc.values())
        results[str(candidate["name"])] = {
            "candidate": candidate,
            "fold_auc": fold_auc,
            "macro_auc": float(np.mean(values)),
            "minimum_auc": float(np.min(values)),
            "eligible_all_above_0.5": all(
                value > 0.5 for value in values
            ),
        }
    eligible_rows = [
        value
        for value in results.values()
        if value["eligible_all_above_0.5"]
    ]
    pool = eligible_rows or list(results.values())
    selected = sorted(
        pool,
        key=lambda row: (
            -float(row["macro_auc"]),
            -float(row["minimum_auc"]),
            str(row["candidate"]["name"]),
        ),
    )[0]
    return dict(selected["candidate"]), {
        "candidates": results,
        "selected": selected,
        "eligibility_fallback_used": not bool(eligible_rows),
    }


def choose_threshold(
    model: LinearScore,
    real: pd.DataFrame,
    fake: dict[str, pd.DataFrame],
) -> tuple[float, float]:
    real_score = model.score(real)
    fake_score = {
        generator: model.score(frame)
        for generator, frame in fake.items()
    }
    all_values = np.unique(
        np.concatenate([real_score] + list(fake_score.values()))
    )
    candidates = np.concatenate(
        (
            [all_values[0] - 1e-9],
            (all_values[:-1] + all_values[1:]) / 2.0,
            [all_values[-1] + 1e-9],
        )
    )
    best_threshold = float(candidates[0])
    best_value = -1.0
    for threshold in candidates:
        tnr = float(np.mean(real_score < threshold))
        tpr = float(
            np.mean(
                [
                    np.mean(values >= threshold)
                    for values in fake_score.values()
                ]
            )
        )
        value = 0.5 * (tnr + tpr)
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
    return best_threshold, best_value


def evaluate_scores(
    frame: pd.DataFrame,
    generator_names: list[str],
    score_name: str,
    values: np.ndarray,
    threshold: float | None = None,
) -> dict[str, object]:
    scored = frame.copy()
    scored["_score"] = values
    real = scored[scored["label"] == "real"]["_score"].to_numpy()
    per_generator = {}
    for generator in generator_names:
        fake = scored[
            (scored["label"] == "fake")
            & (scored["generator"] == generator)
        ]["_score"].to_numpy()
        labels = np.concatenate(
            (
                np.zeros(len(real), dtype=np.int64),
                np.ones(len(fake), dtype=np.int64),
            )
        )
        combined = np.concatenate((real, fake))
        row: dict[str, float] = {
            "auroc": float(roc_auc_score(labels, combined)),
            "average_precision": float(
                average_precision_score(labels, combined)
            ),
        }
        if threshold is not None:
            predicted = combined >= threshold
            row["balanced_accuracy"] = float(
                balanced_accuracy_score(labels, predicted)
            )
        per_generator[generator] = row
    metrics = (
        "auroc",
        "average_precision",
        *(("balanced_accuracy",) if threshold is not None else ()),
    )
    return {
        "score": score_name,
        "per_generator": per_generator,
        "macro": {
            metric: float(
                np.mean(
                    [
                        per_generator[generator][metric]
                        for generator in generator_names
                    ]
                )
            )
            for metric in metrics
        },
    }


def bootstrap_macro_auc(
    frame: pd.DataFrame,
    generator_names: list[str],
    values: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    scored = frame.copy()
    scored["_score"] = values
    real = scored[scored["label"] == "real"]["_score"].to_numpy()
    fake = {
        generator: scored[
            (scored["label"] == "fake")
            & (scored["generator"] == generator)
        ]["_score"].to_numpy()
        for generator in generator_names
    }
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_sample = real[
            rng.integers(0, len(real), size=len(real))
        ]
        samples[replicate] = float(
            np.mean(
                [
                    auc(
                        real_sample,
                        values[
                            rng.integers(
                                0, len(values), size=len(values)
                            )
                        ],
                    )
                    for values in fake.values()
                ]
            )
        )
    return np.quantile(samples, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("SCPG-v2 protocol is not locked")
    verify_parent(protocol)
    resolution = int(d0["data"]["input_resolution"])
    manifest = build_manifest(protocol, resolution)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        Path(str(protocol["parent"]["checkpoint"])), device
    )
    reference_file = np.load(
        Path(str(protocol["parent"]["references"]))
    )
    reference_gm = reference_from_arrays(reference_file, "q75_GM")
    reference_gmn = reference_from_arrays(reference_file, "q75_GMN")
    generator_names = list(protocol["data"]["generators"].values())

    train = extract_rows(
        [Path(path) for path in manifest["train"]["real"]],
        {
            generator: [Path(path) for path in paths]
            for generator, paths in manifest["train"]["fake"].items()
        },
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    train_path = args.output / "train_features.csv"
    train.to_csv(train_path, index=False)

    selected_spec, selection = select_candidate(
        train, generator_names, protocol
    )
    real_train = train[train["label"] == "real"].reset_index(
        drop=True
    )
    fake_train = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generator_names
    }
    final_model = fit_candidate(
        selected_spec,
        real_train.iloc[:192],
        {
            generator: frame.iloc[:192]
            for generator, frame in fake_train.items()
        },
    )
    threshold, calibration_balanced_accuracy = choose_threshold(
        final_model,
        real_train.iloc[192:256],
        {
            generator: frame.iloc[192:256]
            for generator, frame in fake_train.items()
        },
    )
    frozen_model = {
        "selected_candidate": selected_spec,
        "model": final_model.as_dict(),
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_balanced_accuracy
        ),
        "selection": selection,
        "protocol_sha256": sha256(args.protocol),
        "train_features_sha256": sha256(train_path),
        "validation_scores_read": 0,
    }
    frozen_model_path = args.output / "frozen_model.json"
    frozen_model_path.write_text(
        json.dumps(frozen_model, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        "Candidate and threshold frozen. Reading validation features now.",
        flush=True,
    )
    validation = extract_rows(
        [Path(path) for path in manifest["validation"]["real"]],
        {
            generator: [Path(path) for path in paths]
            for generator, paths in manifest["validation"]["fake"].items()
        },
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    validation["SCPG_v2"] = final_model.score(validation)
    validation_path = args.output / "validation_scores.csv"
    validation.to_csv(validation_path, index=False)

    evaluations = {
        "SCPG_v2": evaluate_scores(
            validation,
            generator_names,
            "SCPG_v2",
            validation["SCPG_v2"].to_numpy(),
            threshold,
        ),
        "SCPG_v1": evaluate_scores(
            validation,
            generator_names,
            "SCPG_v1",
            validation["SCPG_v1"].to_numpy(),
        ),
        "T_GM": evaluate_scores(
            validation,
            generator_names,
            "T_GM",
            validation["T_GM"].to_numpy(),
        ),
        "T_GMN": evaluate_scores(
            validation,
            generator_names,
            "T_GMN",
            validation["T_GMN"].to_numpy(),
        ),
    }
    ci = bootstrap_macro_auc(
        validation,
        generator_names,
        validation["SCPG_v2"].to_numpy(),
        int(protocol["primary_endpoint"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    gain_vs_v1 = (
        evaluations["SCPG_v2"]["macro"]["auroc"]
        - evaluations["SCPG_v1"]["macro"]["auroc"]
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "validation_first_read_after_model_freeze": True,
        "selected_candidate": selected_spec,
        "selection_summary": selection["selected"],
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_balanced_accuracy
        ),
        "validation": evaluations,
        "SCPG_v2_macro_auc_ci95": ci,
        "SCPG_v2_minus_v1_macro_auc": gain_vs_v1,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "frozen_model_sha256": sha256(frozen_model_path),
        "validation_scores_sha256": sha256(validation_path),
        "claim_boundary": protocol["claim_boundary"],
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    macro = evaluations["SCPG_v2"]["macro"]
    report = [
        "# SCPG-v2 GenImage train-to-val result",
        "",
        f"- Selected candidate: {selected_spec['name']}",
        f"- Macro AUROC: {macro['auroc']:.4f} "
        f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
        f"- Macro AP: {macro['average_precision']:.4f}",
        f"- Macro balanced accuracy: "
        f"{macro['balanced_accuracy']:.4f}",
        f"- Macro AUROC gain over frozen SCPG-v1: "
        f"{gain_vs_v1:+.4f}",
        "",
    ]
    report.extend(
        f"- {generator}: "
        f"AUC={evaluations['SCPG_v2']['per_generator'][generator]['auroc']:.4f}, "
        f"AP={evaluations['SCPG_v2']['per_generator'][generator]['average_precision']:.4f}, "
        f"bAcc={evaluations['SCPG_v2']['per_generator'][generator]['balanced_accuracy']:.4f}"
        for generator in generator_names
    )
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
