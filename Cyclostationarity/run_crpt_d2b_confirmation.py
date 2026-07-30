from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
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
            "Train fixed CRPT D2b on 512 paired identities and evaluate "
            "the untouched 256-pair confirmation split."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d2b_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/crpt_d2b/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2b"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("d1_protocol", "d1_protocol_sha256"),
        ("d1_dda_manifest", "d1_dda_manifest_sha256"),
        ("d2_development_metrics", "d2_development_metrics_sha256"),
        ("d2_development_scores", "d2_development_scores_sha256"),
        ("d2_development_model", "d2_development_model_sha256"),
        ("d2_genimage_metrics", "d2_genimage_metrics_sha256"),
        ("detailed_feature_code", "detailed_feature_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def split_paths(
    rows: list[dict[str, object]],
    generators: list[str],
) -> tuple[list[str], list[Path], dict[str, list[Path]]]:
    names: list[str] = []
    real: list[Path] = []
    fake = {generator: [] for generator in generators}
    for pair in rows:
        names.append(str(pair["name"]))
        real.append(Path(str(pair["real"]["path"])))
        for generator in generators:
            fake[generator].append(
                Path(str(pair["fake"][generator]["path"]))
            )
    return names, real, fake


def extract_group(
    name: str,
    paths: list[Path],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    d1_protocol: dict[str, object],
) -> DetailedPivotBatch:
    pivot = d1_protocol["pivot"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting D2b {name}: {len(paths)}", flush=True)
    batch = extract_detailed_pivot_features(
        paths=paths,
        model=model,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(
            d1_protocol["preprocessing"]["excluded_border_pixels"]
        ),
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
            f"{name} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def make_frame(
    pair_names: list[str],
    batches: dict[str, DetailedPivotBatch],
    feature_names: tuple[str, ...],
    split: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for generator, batch in batches.items():
        if batch.feature_names != feature_names:
            raise RuntimeError("Detailed feature order changed")
        frame = pd.DataFrame(batch.features, columns=feature_names)
        frame.insert(0, "generator", generator)
        frame.insert(
            0, "label", "real" if generator == "real" else "fake"
        )
        frame.insert(0, "path", batch.paths)
        frame.insert(0, "pair_name", pair_names)
        frame.insert(0, "split", split)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def evaluate(
    frame: pd.DataFrame, score_column: str
) -> tuple[dict[str, float], float]:
    real = frame[frame["label"] == "real"][
        score_column
    ].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake[score_column].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    return by_generator, float(np.mean(list(by_generator.values())))


def paired_bootstrap(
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
    real_scores = real[score_column].to_numpy()
    fake_scores = {
        generator: values[score_column].to_numpy()
        for generator, values in fake.items()
    }
    count = len(real)
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        index = rng.integers(0, count, size=count)
        output[replicate] = np.mean(
            [
                global_v2.auc(
                    real_scores[index], values[index]
                )
                for values in fake_scores.values()
            ]
        )
    return np.quantile(output, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRPT D2b protocol is not locked")
    verify_parents(protocol)
    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("D2b manifest and protocol differ")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("D2b manifest is not score-blind")
    generators = [str(value) for value in manifest["generators"]]
    aug_names, aug_real, aug_fake = split_paths(
        manifest["augmentation_train"], generators
    )
    test_names, test_real, test_fake = split_paths(
        manifest["confirmation_test"], generators
    )
    if set(aug_names) & set(test_names):
        raise RuntimeError("D2b train/test pair-name overlap")

    parent = protocol["parent"]
    d1_protocol = protocol_from_json(
        Path(str(parent["d1_protocol"]))
    )
    d0 = protocol_from_json(
        Path(str(d1_protocol["parent"]["d0_protocol"]))
    )
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(
            d1_protocol["preprocessing"]["input_resolution"]
        ),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(d1_protocol["parent"]["checkpoint"])), device
    )
    with np.load(Path(str(parent["d2_development_model"]))) as saved:
        feature_names = tuple(
            str(value) for value in saved["feature_names"].tolist()
        )

    augmentation_batches = {
        "real": extract_group(
            "augmentation/real",
            aug_real,
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
        )
    }
    for generator in generators:
        augmentation_batches[generator] = extract_group(
            f"augmentation/{generator}",
            aug_fake[generator],
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
        )
    confirmation_batches = {
        "real": extract_group(
            "confirmation/real",
            test_real,
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
        )
    }
    for generator in generators:
        confirmation_batches[generator] = extract_group(
            f"confirmation/{generator}",
            test_fake[generator],
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
        )
    augmentation = make_frame(
        aug_names,
        augmentation_batches,
        feature_names,
        "augmentation_train",
    )
    confirmation = make_frame(
        test_names,
        confirmation_batches,
        feature_names,
        "confirmation_test",
    )
    old = pd.read_csv(Path(str(parent["d2_development_scores"])))
    old_features = old.loc[:, feature_names].to_numpy(dtype=np.float64)
    old_labels = (old["label"] == "fake").to_numpy(dtype=np.int64)
    augmentation_features = augmentation.loc[
        :, feature_names
    ].to_numpy(dtype=np.float64)
    augmentation_labels = (
        augmentation["label"] == "fake"
    ).to_numpy(dtype=np.int64)
    train_features = np.concatenate(
        (old_features, augmentation_features), axis=0
    )
    train_labels = np.concatenate(
        (old_labels, augmentation_labels), axis=0
    )
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(protocol["model"]["C"]),
            class_weight=str(protocol["model"]["class_weight"]),
            max_iter=int(protocol["model"]["maximum_iterations"]),
            random_state=0,
        ),
    )
    estimator.fit(train_features, train_labels)
    confirmation_features = confirmation.loc[
        :, feature_names
    ].to_numpy(dtype=np.float64)
    confirmation["D2b_logit"] = estimator.decision_function(
        confirmation_features
    )
    by_generator, macro_auc = evaluate(
        confirmation, "D2b_logit"
    )
    ci = paired_bootstrap(
        confirmation,
        "D2b_logit",
        replicates=int(
            protocol["confirmation"]["paired_bootstrap_replicates"]
        ),
        seed=int(protocol["seed"]) + 9000,
    )
    gates_config = protocol["confirmation"]["gates"]
    generators_above = sum(
        value > 0.55 for value in by_generator.values()
    )
    gates = {
        "macro_auc": (
            macro_auc > float(gates_config["macro_auc_above"])
        ),
        "macro_auc_ci": (
            ci[0]
            > float(gates_config["macro_auc_lower_ci_above"])
        ),
        "generator_count": (
            generators_above
            >= int(
                gates_config[
                    "at_least_generators_above_0.55"
                ]
            )
        ),
        "minimum_generator": (
            min(by_generator.values())
            > float(
                gates_config["minimum_generator_auc_above"]
            )
        ),
    }
    passed = all(gates.values())

    args.output.mkdir(parents=True, exist_ok=True)
    augmentation_path = args.output / "augmentation_features.csv"
    confirmation_path = args.output / "confirmation_scores.csv"
    augmentation.to_csv(augmentation_path, index=False)
    confirmation.to_csv(confirmation_path, index=False)
    scaler = estimator.named_steps["standardscaler"]
    classifier = estimator.named_steps["logisticregression"]
    model_path = args.output / "d2b_model.npz"
    np.savez_compressed(
        model_path,
        feature_names=np.asarray(feature_names),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coefficient=classifier.coef_,
        intercept=classifier.intercept_,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "method_changed_from_d2": False,
        "hyperparameter_search": False,
        "old_training_pair_count": 256,
        "augmentation_training_pair_count": 256,
        "confirmation_pair_count": 256,
        "confirmation": {
            "macro_auroc": macro_auc,
            "macro_auroc_ci95": ci,
            "by_generator": by_generator,
            "minimum_generator_auroc": min(
                by_generator.values()
            ),
            "generators_above_0.55": generators_above,
            "gates": gates,
            "all_gates_passed": passed,
            "verdict": "PASS" if passed else "FAIL",
        },
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "augmentation_features_sha256": sha256(augmentation_path),
        "confirmation_scores_sha256": sha256(confirmation_path),
        "model_sha256": sha256(model_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CRPT D2b independent content confirmation",
        "",
        f"- Verdict: **{metrics['confirmation']['verdict']}**",
        (
            f"- Macro-AUROC: {macro_auc:.4f} "
            f"(95% paired CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        (
            "- Minimum generator AUROC: "
            f"{min(by_generator.values()):.4f}"
        ),
        "- Feature or hyperparameter change from D2: no",
        "",
    ]
    report.extend(
        f"- {generator}: {value:.4f}"
        for generator, value in by_generator.items()
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CRPT D2b confirmation: "
        f"{metrics['confirmation']['verdict']}; "
        f"Macro-AUC={macro_auc:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
