from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.detailed_pivot import (
    DetailedPivotBatch,
    extract_detailed_pivot_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory D2 grouped-CV audit of unpooled conditional "
            "residual geometry on the frozen D1 DDA development sample."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/crpt_d1_dda/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2_detailed_dev"),
    )
    return parser.parse_args()


def verify_manifest(
    protocol_path: Path, manifest_path: Path
) -> dict[str, object]:
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    if manifest["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("D1 DDA manifest and protocol differ")
    if not manifest["score_blind"]:
        raise RuntimeError("D1 DDA manifest is not score-blind")
    return manifest


def record_paths(
    manifest: dict[str, object],
) -> tuple[list[str], list[Path], dict[str, list[Path]]]:
    generators = [str(value) for value in manifest["generators"]]
    names: list[str] = []
    real: list[Path] = []
    fake = {generator: [] for generator in generators}
    for pair in manifest["pairs"]:
        names.append(str(pair["name"]))
        real.append(Path(str(pair["real"]["path"])))
        for generator in generators:
            fake[generator].append(
                Path(str(pair["fake"][generator]["path"]))
            )
    return names, real, fake


def extract_group(
    label: str,
    paths: list[Path],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    protocol: dict[str, object],
) -> DetailedPivotBatch:
    pivot = protocol["pivot"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting detailed {label}: {len(paths)}", flush=True)
    batch = extract_detailed_pivot_features(
        paths=paths,
        model=model,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(protocol["preprocessing"]["excluded_border_pixels"]),
        residual_clip=float(pivot["residual_clip"]),
        spatial_stride=int(pivot["covariance_spatial_stride"]),
        lags=tuple(
            (int(lag[0]), int(lag[1]))
            for lag in pivot["spatial_lags"]
        ),
        epsilon=float(pivot["epsilon"]),
        luma_loader=q75_loader,
    )
    if len(batch.paths) != len(paths):
        raise RuntimeError(
            f"{label} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def macro_metrics(
    frame: pd.DataFrame, score_column: str
) -> tuple[dict[str, float], float]:
    real = frame[frame["label"] == "real"][score_column].to_numpy()
    by_generator: dict[str, float] = {}
    for generator, fake in frame[
        frame["label"] == "fake"
    ].groupby("generator"):
        by_generator[str(generator)] = global_v2.auc(
            real, fake[score_column].to_numpy()
        )
    return by_generator, float(np.mean(list(by_generator.values())))


def grouped_bootstrap(
    frame: pd.DataFrame,
    score_column: str,
    replicates: int,
    seed: int,
) -> list[float]:
    real = frame[frame["label"] == "real"].set_index("pair_name")
    fake = {
        generator: values.set_index("pair_name").loc[real.index]
        for generator, values in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    count = len(real)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    real_score = real[score_column].to_numpy()
    fake_score = {
        generator: rows[score_column].to_numpy()
        for generator, rows in fake.items()
    }
    for replicate in range(replicates):
        indices = rng.integers(0, count, size=count)
        values[replicate] = np.mean(
            [
                global_v2.auc(
                    real_score[indices], score[indices]
                )
                for score in fake_score.values()
            ]
        )
    return np.quantile(values, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    manifest = verify_manifest(args.protocol, args.manifest)
    pair_names, real_paths, fake_paths = record_paths(manifest)

    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(protocol["preprocessing"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    real_batch = extract_group(
        "real",
        real_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        protocol,
    )
    batches = {"real": real_batch}
    for generator, paths in fake_paths.items():
        batches[generator] = extract_group(
            generator,
            paths,
            model,
            checkpoint,
            device,
            wavelet_config,
            protocol,
        )
    feature_names = real_batch.feature_names
    rows: list[pd.DataFrame] = []
    for generator, batch in batches.items():
        label = "real" if generator == "real" else "fake"
        values = pd.DataFrame(batch.features, columns=feature_names)
        values.insert(0, "generator", generator)
        values.insert(0, "label", label)
        values.insert(0, "path", batch.paths)
        values.insert(0, "pair_name", pair_names)
        rows.append(values)
    frame = pd.concat(rows, ignore_index=True)
    feature_matrix = frame.loc[:, feature_names].to_numpy(
        dtype=np.float64
    )
    labels = (frame["label"] == "fake").to_numpy(dtype=np.int64)
    groups = frame["pair_name"].to_numpy()

    predictions = np.empty(len(frame), dtype=np.float64)
    fold_ids = np.empty(len(frame), dtype=np.int64)
    splitter = GroupKFold(n_splits=5)
    for fold, (train, validation) in enumerate(
        splitter.split(feature_matrix, labels, groups)
    ):
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                random_state=0,
            ),
        )
        estimator.fit(feature_matrix[train], labels[train])
        predictions[validation] = estimator.predict_proba(
            feature_matrix[validation]
        )[:, 1]
        fold_ids[validation] = fold
    frame["fold"] = fold_ids
    frame["detailed_logistic_oof"] = predictions
    by_generator, macro_auc = macro_metrics(
        frame, "detailed_logistic_oof"
    )
    pooled_auc = float(roc_auc_score(labels, predictions))
    ci = grouped_bootstrap(
        frame,
        "detailed_logistic_oof",
        replicates=2000,
        seed=int(protocol["seed"]) + 12000,
    )

    final_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
        ),
    )
    final_estimator.fit(feature_matrix, labels)
    scaler = final_estimator.named_steps["standardscaler"]
    classifier = final_estimator.named_steps["logisticregression"]
    family_slices = {
        "mean": (0, 9),
        "log_energy": (9, 18),
        "skewness": (18, 27),
        "excess_kurtosis": (27, 36),
        "spatial_whiteness": (36, 45),
        "low_frequency_dependence": (45, 54),
        "normalized_covariance": (54, len(feature_names)),
    }
    coefficient = classifier.coef_[0]
    family_norms = {
        name: float(np.linalg.norm(coefficient[start:end]))
        for name, (start, end) in family_slices.items()
    }
    passed = bool(
        macro_auc > 0.60
        and ci[0] > 0.55
        and sum(value > 0.55 for value in by_generator.values()) >= 4
    )

    args.output.mkdir(parents=True, exist_ok=True)
    score_path = args.output / "development_scores.csv"
    frame.to_csv(score_path, index=False)
    model_path = args.output / "detailed_linear_model.npz"
    np.savez_compressed(
        model_path,
        feature_names=np.asarray(feature_names),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coefficient=classifier.coef_,
        intercept=classifier.intercept_,
    )
    metrics = {
        "role": "exploratory D2 candidate screening",
        "confirmatory": False,
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "pair_count": len(pair_names),
        "generator_count": len(fake_paths),
        "feature_count": len(feature_names),
        "model": {
            "family": "L2 logistic",
            "C": 1.0,
            "class_weight": "balanced",
            "hyperparameter_search": False,
            "cross_validation": "5-fold GroupKFold by COCO pair_name",
        },
        "oof": {
            "pooled_auroc": pooled_auc,
            "macro_auroc": macro_auc,
            "macro_auroc_ci95": ci,
            "by_generator": by_generator,
        },
        "coefficient_family_l2_norm": family_norms,
        "candidate_gate": {
            "macro_above_0.60": macro_auc > 0.60,
            "macro_ci_lower_above_0.55": ci[0] > 0.55,
            "at_least_four_generators_above_0.55": (
                sum(
                    value > 0.55
                    for value in by_generator.values()
                )
                >= 4
            ),
            "passed": passed,
        },
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(score_path),
        "model_sha256": sha256(model_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CRPT D2 detailed residual development audit",
        "",
        f"- Candidate gate: **{'PASS' if passed else 'FAIL'}**",
        (
            f"- Grouped OOF Macro-AUROC: {macro_auc:.4f} "
            f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        f"- Pooled OOF AUROC: {pooled_auc:.4f}",
        f"- Detailed feature count: {len(feature_names)}",
        "- Hyperparameter search: no",
        "",
        "## Per generator",
        "",
    ]
    report.extend(
        f"- {generator}: {value:.4f}"
        for generator, value in by_generator.items()
    )
    report.extend(
        [
            "",
            (
                "This is exploratory grouped cross-validation on the "
                "D1 DDA sample, not an independent confirmation."
            ),
        ]
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CRPT D2 detailed candidate: {'PASS' if passed else 'FAIL'}; "
        f"Macro-AUC={macro_auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
