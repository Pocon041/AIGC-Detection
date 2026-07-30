from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.local_gain import extract_local_gain_features


@dataclass(frozen=True)
class ScaledLinearScore:
    family: str
    columns: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    intercept: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame.loc[:, self.columns].to_numpy(dtype=np.float64)
        standardized = (values - self.center) / self.scale
        return standardized @ self.coefficient + self.intercept

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "columns": list(self.columns),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficient": self.coefficient.tolist(),
            "intercept": self.intercept,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local conditional-gain distribution pilot."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_local_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_local_v1"),
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("manifest", "manifest_sha256"),
        ("global_train_features", "global_train_features_sha256"),
        (
            "global_validation_features",
            "global_validation_features_sha256",
        ),
        ("global_frozen_model", "global_frozen_model_sha256"),
        ("checkpoint", "checkpoint_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def extract_local_frame(
    manifest_split: dict[str, object],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    patch_sizes: tuple[int, ...],
) -> pd.DataFrame:
    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    groups: list[tuple[str, str, list[Path]]] = [
        (
            "real",
            "real",
            [Path(path) for path in manifest_split["real"]],
        )
    ]
    groups.extend(
        (
            "fake",
            generator,
            [Path(path) for path in paths],
        )
        for generator, paths in manifest_split["fake"].items()
    )
    frames = []
    for label, generator, paths in groups:
        print(
            f"Extracting local {label} {generator}: {len(paths)}",
            flush=True,
        )
        batch = extract_local_gain_features(
            paths,
            model,
            checkpoint,
            device,
            wavelet_config,
            border,
            patch_sizes=patch_sizes,
            luma_loader=q75_loader,
        )
        frame = pd.DataFrame(
            batch.features, columns=batch.feature_names
        )
        frame.insert(0, "path", batch.paths)
        frame.insert(1, "label", label)
        frame.insert(2, "generator", generator)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def columns_for(frame: pd.DataFrame, family: str) -> tuple[str, ...]:
    global_columns = tuple(
        column for column in frame if column.startswith("gm_")
    )
    local16 = tuple(
        column for column in frame if column.startswith("p16_")
    )
    local32 = tuple(
        column for column in frame if column.startswith("p32_")
    )
    mapping = {
        "local16": local16,
        "local32": local32,
        "local_both": local16 + local32,
        "global_local16": global_columns + local16,
        "global_local32": global_columns + local32,
        "global_local_both": global_columns + local16 + local32,
    }
    return mapping[family]


def fit_model(
    real: pd.DataFrame,
    fake: dict[str, pd.DataFrame],
    family: str,
    c_value: float,
) -> ScaledLinearScore:
    columns = columns_for(real, family)
    real_values = real.loc[:, columns].to_numpy(dtype=np.float64)
    center = np.median(real_values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(real_values - center), axis=0
    )
    scale = np.maximum(scale, 1e-3)
    real_standardized = (real_values - center) / scale
    fake_standardized = [
        (frame.loc[:, columns].to_numpy(dtype=np.float64) - center)
        / scale
        for frame in fake.values()
    ]
    x = np.concatenate(
        [real_standardized] + fake_standardized, axis=0
    )
    y = np.concatenate(
        [
            np.zeros(len(real), dtype=np.int64),
            *[
                np.ones(len(values), dtype=np.int64)
                for values in fake_standardized
            ],
        ]
    )
    weights = np.empty(len(y), dtype=np.float64)
    weights[: len(real)] = 0.5 / len(real)
    offset = len(real)
    for values in fake_standardized:
        weights[offset : offset + len(values)] = (
            0.5 / len(fake_standardized) / len(values)
        )
        offset += len(values)
    weights *= len(weights)
    classifier = LogisticRegression(
        C=c_value,
        penalty="l2",
        solver="liblinear",
        max_iter=5000,
        random_state=0,
    ).fit(x, y, sample_weight=weights)
    return ScaledLinearScore(
        family=family,
        columns=columns,
        center=center,
        scale=scale,
        coefficient=classifier.coef_[0].astype(np.float64),
        intercept=float(classifier.intercept_[0]),
    )


def candidate_specs(
    protocol: dict[str, object],
) -> list[dict[str, object]]:
    output = []
    for family in protocol["candidate_families"]:
        for c_value in protocol["classifier"]["C"]:
            output.append(
                {
                    "name": f"{family}_c{c_value}",
                    "family": family,
                    "C": float(c_value),
                }
            )
    return output


def select_candidate(
    train: pd.DataFrame,
    generators: list[str],
    protocol: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    results = {}
    for candidate in candidate_specs(protocol):
        fold_auc = {}
        for held_out in generators:
            model = fit_model(
                real.iloc[:128],
                {
                    generator: frame.iloc[:128]
                    for generator, frame in fake.items()
                    if generator != held_out
                },
                str(candidate["family"]),
                float(candidate["C"]),
            )
            fold_auc[held_out] = global_v2.auc(
                model.score(real.iloc[128:256]),
                model.score(fake[held_out].iloc[128:256]),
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
    eligible = [
        row
        for row in results.values()
        if row["eligible_all_above_0.5"]
    ]
    pool = eligible or list(results.values())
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
        "eligibility_fallback_used": not bool(eligible),
    }


def global_fusion_scores(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> np.ndarray:
    fit_real = train[train["label"] == "real"].reset_index(
        drop=True
    ).iloc[:192]
    signed_center = float(np.mean(fit_real["SCPG_v2"]))
    signed_scale = max(
        float(np.std(fit_real["SCPG_v2"], ddof=1)), 1e-8
    )
    radial_fit = np.log1p(fit_real["T_GM"].to_numpy())
    radial_center = float(np.mean(radial_fit))
    radial_scale = max(float(np.std(radial_fit, ddof=1)), 1e-8)
    signed = (
        validation["SCPG_v2"].to_numpy() - signed_center
    ) / signed_scale
    radial = (
        np.log1p(validation["T_GM"].to_numpy()) - radial_center
    ) / radial_scale
    return 0.5 * signed + 0.5 * radial


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Local-gain protocol is not locked")
    verify_parent(protocol)
    parent = protocol["parent"]
    manifest = json.loads(
        Path(str(parent["manifest"])).read_text(encoding="utf-8")
    )
    global_train = pd.read_csv(
        Path(str(parent["global_train_features"]))
    )
    global_validation = pd.read_csv(
        Path(str(parent["global_validation_features"]))
    )
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(d0["data"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    patch_sizes = tuple(
        int(value) for value in protocol["local_features"]["patch_sizes"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    args.output.mkdir(parents=True, exist_ok=True)

    local_train = extract_local_frame(
        manifest["train"],
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        patch_sizes,
    )
    train = global_train.merge(
        local_train.drop(columns=["label", "generator"]),
        on="path",
        validate="one_to_one",
    )
    parent_global_model = json.loads(
        Path(str(parent["global_frozen_model"])).read_text(
            encoding="utf-8"
        )
    )["model"]
    global_model = global_v2.LinearScore(
        str(parent_global_model["family"]),
        np.asarray(
            parent_global_model["coefficient"], dtype=np.float64
        ),
        float(parent_global_model["intercept"]),
    )
    train["SCPG_v2"] = global_model.score(train)
    train_path = args.output / "train_local_features.csv"
    train.to_csv(train_path, index=False)
    generators = list(
        protocol_from_json(Path(str(parent["protocol"])))[
            "data"
        ]["generators"].values()
    )
    selected, selection = select_candidate(
        train, generators, protocol
    )
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    final_model = fit_model(
        real.iloc[:192],
        {
            generator: frame.iloc[:192]
            for generator, frame in fake.items()
        },
        str(selected["family"]),
        float(selected["C"]),
    )
    threshold, calibration_bacc = global_v2.choose_threshold(
        final_model,
        real.iloc[192:256],
        {
            generator: frame.iloc[192:256]
            for generator, frame in fake.items()
        },
    )
    frozen = {
        "selected_candidate": selected,
        "model": final_model.as_dict(),
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_bacc
        ),
        "selection": selection,
        "protocol_sha256": sha256(args.protocol),
        "train_features_sha256": sha256(train_path),
        "validation_local_features_read": 0,
    }
    frozen_path = args.output / "frozen_model.json"
    frozen_path.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "Local candidate frozen. Reading local validation features now.",
        flush=True,
    )

    local_validation = extract_local_frame(
        manifest["validation"],
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        patch_sizes,
    )
    validation = global_validation.merge(
        local_validation.drop(columns=["label", "generator"]),
        on="path",
        validate="one_to_one",
    )
    validation["SCPG_local"] = final_model.score(validation)
    validation["SCPG_fusion"] = global_fusion_scores(
        train, validation
    )
    validation_path = args.output / "validation_scores.csv"
    validation.to_csv(validation_path, index=False)
    local_metrics = global_v2.evaluate_scores(
        validation,
        generators,
        "SCPG_local",
        validation["SCPG_local"].to_numpy(),
        threshold,
    )
    fusion_metrics = global_v2.evaluate_scores(
        validation,
        generators,
        "SCPG_fusion",
        validation["SCPG_fusion"].to_numpy(),
    )
    local_ci = global_v2.bootstrap_macro_auc(
        validation,
        generators,
        validation["SCPG_local"].to_numpy(),
        5000,
        int(protocol["seed"]) + 90000,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "status": protocol["status"],
        "selected_candidate": selected,
        "selection_summary": selection["selected"],
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_bacc
        ),
        "local_validation": local_metrics,
        "local_macro_auc_ci95": local_ci,
        "global_fusion_validation": fusion_metrics,
        "local_minus_global_v2_macro_auc": (
            local_metrics["macro"]["auroc"]
            - float(
                json.loads(
                    Path(
                        "outputs/scpg_v2_genimage/metrics.json"
                    ).read_text(encoding="utf-8")
                )["validation"]["SCPG_v2"]["macro"]["auroc"]
            )
        ),
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "frozen_model_sha256": sha256(frozen_path),
        "validation_scores_sha256": sha256(validation_path),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    macro = local_metrics["macro"]
    report = [
        "# Local Conditional Prediction Gain pilot",
        "",
        f"- Selected candidate: {selected['name']}",
        f"- Local Macro AUROC: {macro['auroc']:.4f} "
        f"(95% CI {local_ci[0]:.4f}–{local_ci[1]:.4f})",
        f"- Local Macro AP: {macro['average_precision']:.4f}",
        f"- Local Macro balanced accuracy: "
        f"{macro['balanced_accuracy']:.4f}",
        f"- Frozen global signed+radial fusion Macro AUROC: "
        f"{fusion_metrics['macro']['auroc']:.4f}",
        "",
        "The same validation sources were already read by global SCPG-v2; "
        "this is a second-stage exploratory feature test.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
