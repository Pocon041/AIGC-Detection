from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.innovation_spectrum import (
    InnovationSpectrumBatch,
    extract_innovation_spectrum_features,
)
from cyclo_pilot.pivot import worst_source_quantile


FAMILY_PREFIXES = {
    "local_energy_statistics": ("local_energy_median_", "local_energy_iqr_",
                                "local_energy_upper_tail_",
                                "local_energy_standard_deviation_",
                                "local_energy_cvar90_"),
    "cross_subband_envelope": ("local_energy_correlation_",),
    "envelope_spatial": ("local_energy_autocorrelation_",),
    "residual_spatial": ("residual_autocorrelation_",),
    "conditional_alignment": (
        "local_energy_context_gradient_correlation_",
        "local_energy_predicted_scale_correlation_",
    ),
    "controlled_spectrum": ("spectrum_",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen CISE-P0 operator screen."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p0_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p0")
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    keys = (
        ("crpt_d1_protocol", "crpt_d1_protocol_sha256"),
        ("real_path_source", "real_path_source_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
        ("dda_train_paths", "dda_train_paths_sha256"),
        (
            "dda_development_test_paths",
            "dda_development_test_paths_sha256",
        ),
        (
            "genimage_development_test_paths",
            "genimage_development_test_paths_sha256",
        ),
        (
            "chameleon_development_paths",
            "chameleon_development_paths_sha256",
        ),
        ("operator_code", "operator_code_sha256"),
    )
    for path_key, hash_key in keys:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def input_frames(protocol: dict[str, object]) -> dict[str, pd.DataFrame]:
    parent = protocol["parent"]
    real = pd.read_csv(Path(str(parent["real_path_source"])))
    real = real[["path", "source", "role"]].copy()
    real["label"] = "real"
    real["generator"] = real["source"]
    real["content_id"] = real["path"]

    manifest = json.loads(
        Path(str(parent["genimage_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    train_rows = [
        {
            "path": path,
            "source": "genimage",
            "role": "train",
            "label": "real",
            "generator": "real",
            "content_id": path,
        }
        for path in manifest["train"]["real"][:128]
    ]
    for generator, paths in manifest["train"]["fake"].items():
        train_rows.extend(
            {
                "path": path,
                "source": "genimage",
                "role": "train",
                "label": "fake",
                "generator": generator,
                "content_id": path,
            }
            for path in paths[:128]
        )
    gen_train = pd.DataFrame(train_rows)

    def load_existing(path_key: str, source: str, role: str) -> pd.DataFrame:
        frame = pd.read_csv(Path(str(parent[path_key])))
        keep = ["path", "label"]
        if "generator" in frame:
            keep.append("generator")
        if "pair_name" in frame:
            keep.append("pair_name")
        frame = frame[keep].copy()
        if "generator" not in frame:
            frame["generator"] = frame["label"]
        frame["source"] = source
        frame["role"] = role
        frame["content_id"] = (
            frame["pair_name"]
            if "pair_name" in frame
            else frame["path"]
        )
        return frame.drop(columns=["pair_name"], errors="ignore")

    return {
        "real_only": real,
        "genimage_train": gen_train,
        "genimage_development": load_existing(
            "genimage_development_test_paths",
            "genimage",
            "development_test",
        ),
        "dda_train": load_existing(
            "dda_train_paths", "dda", "train"
        ),
        "dda_development": load_existing(
            "dda_development_test_paths",
            "dda",
            "development_test",
        ),
        "chameleon_development": load_existing(
            "chameleon_development_paths",
            "chameleon",
            "development_test",
        ),
    }


def extract_group(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    predictor: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    d1_protocol: dict[str, object],
    protocol: dict[str, object],
) -> pd.DataFrame:
    cache = output / f"{name}_features.csv"
    if cache.exists():
        print(f"Loading cached CISE {name}: {cache}", flush=True)
        return pd.read_csv(cache)

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    operator = protocol["operator"]
    batch: InnovationSpectrumBatch = (
        extract_innovation_spectrum_features(
            paths=[Path(str(path)) for path in metadata["path"]],
            model=predictor,
            checkpoint=checkpoint,
            device=device,
            wavelet_config=wavelet_config,
            border=int(
                d1_protocol["preprocessing"]["excluded_border_pixels"]
            ),
            residual_clip=float(operator["residual_clip"]),
            patch_size=int(operator["patch_size"]),
            epsilon=1e-8,
            luma_loader=q75_loader,
        )
    )
    if len(batch.paths) != len(metadata):
        raise RuntimeError(
            f"{name} accepted {len(batch.paths)}/{len(metadata)}"
        )
    frame = metadata.reset_index(drop=True).copy()
    expected_paths = frame["path"].astype(str).tolist()
    if batch.paths != expected_paths:
        raise RuntimeError(f"{name} extraction order changed")
    features = pd.DataFrame(
        batch.features, columns=batch.feature_names
    )
    frame = pd.concat([frame, features], axis=1)
    frame.to_csv(cache, index=False)
    print(f"Saved CISE {name}: {cache}", flush=True)
    return frame


def robust_fit(
    values: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, floor)


def family_indices(feature_names: list[str]) -> dict[str, list[int]]:
    output = {}
    for family, prefixes in FAMILY_PREFIXES.items():
        output[family] = [
            index
            for index, name in enumerate(feature_names)
            if name.startswith(prefixes)
        ]
        if not output[family]:
            raise RuntimeError(f"Empty CISE family: {family}")
    return output


def open_score(
    values: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    families: dict[str, list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    z = np.clip((values - center[None, :]) / scale[None, :], -8, 8)
    components = np.stack(
        [
            np.mean(np.minimum(z[:, indices] ** 2, 25.0), axis=1)
            for indices in families.values()
        ],
        axis=1,
    )
    return np.mean(components, axis=1), components


def train_group_dro(
    train: pd.DataFrame,
    feature_names: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    protocol: dict[str, object],
) -> tuple[np.ndarray, float, dict[str, float]]:
    rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    environments: list[str] = []
    for source in ("genimage", "dda"):
        subset = train[train["source"] == source]
        real = subset[subset["label"] == "real"]
        for generator, fake in subset[
            subset["label"] == "fake"
        ].groupby("generator"):
            environment = pd.concat([real, fake], ignore_index=True)
            rows.append(environment[feature_names].to_numpy(np.float64))
            labels.append(
                (environment["label"] == "fake")
                .astype(np.float32)
                .to_numpy()
            )
            environments.append(f"{source}:{generator}")

    x_groups = [
        np.clip((values - center[None, :]) / scale[None, :], -8, 8)
        for values in rows
    ]
    x = torch.tensor(np.concatenate(x_groups), dtype=torch.float32)
    y = torch.tensor(np.concatenate(labels), dtype=torch.float32)
    boundaries = np.cumsum([0, *[len(values) for values in x_groups]])
    indices = [
        torch.arange(boundaries[index], boundaries[index + 1])
        for index in range(len(x_groups))
    ]
    config = protocol["direction_model"]
    torch.manual_seed(int(protocol["seed"]))
    weight = torch.zeros(x.shape[1], requires_grad=True)
    intercept = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.AdamW(
        [weight, intercept],
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    group_weight = torch.ones(len(indices)) / len(indices)
    for _ in range(int(config["epochs"])):
        losses = torch.stack(
            [
                torch.nn.functional.binary_cross_entropy_with_logits(
                    x[index] @ weight + intercept, y[index]
                )
                for index in indices
            ]
        )
        with torch.no_grad():
            group_weight *= torch.exp(
                float(config["group_step_size"]) * losses.detach()
            )
            group_weight /= torch.sum(group_weight)
        loss = torch.sum(group_weight * losses)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (
        weight.detach().numpy(),
        float(intercept.detach()),
        dict(
            zip(
                environments,
                group_weight.detach().numpy().astype(float),
                strict=True,
            )
        ),
    )


def auc_by_generator(
    frame: pd.DataFrame, score: str
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"][score].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake[score].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    values = list(by_generator.values())
    return by_generator, float(np.mean(values)), float(np.min(values))


def score_frame(
    frame: pd.DataFrame,
    feature_names: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    families: dict[str, list[int]],
    coefficient: np.ndarray,
    intercept: float,
    branch_reference: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    output = frame.copy()
    values = output[feature_names].to_numpy(np.float64)
    output["T_open"], _ = open_score(
        values, center, scale, families
    )
    tail_name = "spectrum_tail_minus_mid"
    tail_index = feature_names.index(tail_name)
    output["S_tail_raw"] = -values[:, tail_index]
    standardized = np.clip(
        (values - center[None, :]) / scale[None, :], -8, 8
    )
    output["S_direction_raw"] = (
        standardized @ coefficient + intercept
    )

    for target, source in (
        ("Z_open", "T_open"),
        ("S_tail", "S_tail_raw"),
        ("S_direction", "S_direction_raw"),
    ):
        branch_center, branch_scale = branch_reference[source]
        output[target] = (
            output[source] - branch_center
        ) / branch_scale
    output["T_hybrid"] = np.mean(
        np.maximum(
            output[["Z_open", "S_tail", "S_direction"]].to_numpy(),
            0.0,
        ),
        axis=1,
    )
    return output


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P0 protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    d1_protocol = protocol_from_json(
        Path(str(protocol["parent"]["crpt_d1_protocol"]))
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
    inputs = input_frames(protocol)
    frames = {
        name: extract_group(
            name,
            metadata,
            args.output,
            predictor,
            checkpoint,
            device,
            wavelet_config,
            d1_protocol,
            protocol,
        )
        for name, metadata in inputs.items()
    }

    metadata_columns = {
        "path", "source", "role", "label", "generator", "content_id"
    }
    feature_names = [
        name
        for name in frames["real_only"].columns
        if name not in metadata_columns
    ]
    if len(feature_names) != int(protocol["operator"]["feature_count"]):
        raise RuntimeError(
            f"CISE feature count {len(feature_names)} != protocol"
        )
    for name, frame in frames.items():
        present = [
            column
            for column in frame.columns
            if column not in metadata_columns
        ]
        if present != feature_names:
            raise RuntimeError(f"CISE feature order changed in {name}")

    real = frames["real_only"]
    reference = real[real["role"] == "reference_fit"]
    center, scale = robust_fit(
        reference[feature_names].to_numpy(np.float64)
    )
    families = family_indices(feature_names)
    training = pd.concat(
        [frames["genimage_train"], frames["dda_train"]],
        ignore_index=True,
    )
    coefficient, intercept, group_weights = train_group_dro(
        training, feature_names, center, scale, protocol
    )

    reference_open, _ = open_score(
        reference[feature_names].to_numpy(np.float64),
        center,
        scale,
        families,
    )
    tail_index = feature_names.index("spectrum_tail_minus_mid")
    reference_tail = -reference[feature_names].to_numpy(
        np.float64
    )[:, tail_index]
    reference_direction = (
        np.clip(
            (
                reference[feature_names].to_numpy(np.float64)
                - center[None, :]
            )
            / scale[None, :],
            -8,
            8,
        )
        @ coefficient
        + intercept
    )
    branch_reference = {}
    for name, values in (
        ("T_open", reference_open),
        ("S_tail_raw", reference_tail),
        ("S_direction_raw", reference_direction),
    ):
        branch_center, branch_scale = robust_fit(values[:, None])
        branch_reference[name] = (
            float(branch_center[0]),
            float(branch_scale[0]),
        )

    scored = {
        name: score_frame(
            frame,
            feature_names,
            center,
            scale,
            families,
            coefficient,
            intercept,
            branch_reference,
        )
        for name, frame in frames.items()
    }
    score_names = ("T_open", "S_tail", "S_direction", "T_hybrid")
    calibration = scored["real_only"][
        scored["real_only"]["role"] == "threshold_calibration"
    ]
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    thresholds = {}
    real_gate = {}
    for score in score_names:
        threshold, source_thresholds = worst_source_quantile(
            {
                str(source): group[score].to_numpy()
                for source, group in calibration.groupby("source")
            },
            0.95,
        )
        fpr_by_source = {
            str(source): float(
                np.mean(group[score].to_numpy() > threshold)
            )
            for source, group in heldout.groupby("source")
        }
        overall_fpr = float(
            np.mean(heldout[score].to_numpy() > threshold)
        )
        gate = protocol["real_only_gate"]
        passed = (
            overall_fpr
            <= float(gate["heldout_overall_fpr_at_most"])
            and max(fpr_by_source.values())
            <= float(gate["heldout_each_source_fpr_at_most"])
        )
        thresholds[score] = {
            "threshold": threshold,
            "source_thresholds": source_thresholds,
        }
        real_gate[score] = {
            "overall_fpr": overall_fpr,
            "fpr_by_source": fpr_by_source,
            "passed": passed,
        }

    evaluation = {}
    for dataset in (
        "genimage_development",
        "dda_development",
        "chameleon_development",
    ):
        evaluation[dataset] = {}
        frame = scored[dataset]
        for score in score_names:
            if dataset == "chameleon_development":
                real_scores = frame[frame["label"] == "real"][
                    score
                ].to_numpy()
                fake_scores = frame[frame["label"] == "fake"][
                    score
                ].to_numpy()
                by_generator = {
                    "aggregate": global_v2.auc(
                        real_scores, fake_scores
                    )
                }
                macro = by_generator["aggregate"]
                minimum = macro
            else:
                by_generator, macro, minimum = auc_by_generator(
                    frame, score
                )
            threshold = thresholds[score]["threshold"]
            real_mask = frame["label"] == "real"
            fake_mask = ~real_mask
            evaluation[dataset][score] = {
                "by_generator_auroc": by_generator,
                "macro_auroc": macro,
                "minimum_generator_auroc": minimum,
                "fixed_threshold_real_fpr": float(
                    np.mean(
                        frame.loc[real_mask, score].to_numpy()
                        > threshold
                    )
                ),
                "fixed_threshold_fake_tpr": float(
                    np.mean(
                        frame.loc[fake_mask, score].to_numpy()
                        > threshold
                    )
                ),
            }

    eligible = [
        score for score in score_names if real_gate[score]["passed"]
    ]
    if not eligible:
        selected = None
    else:
        selected = max(
            eligible,
            key=lambda score: (
                min(
                    evaluation["genimage_development"][score][
                        "macro_auroc"
                    ],
                    evaluation["chameleon_development"][score][
                        "macro_auroc"
                    ],
                ),
                np.mean(
                    (
                        evaluation["genimage_development"][score][
                            "macro_auroc"
                        ],
                        evaluation["chameleon_development"][score][
                            "macro_auroc"
                        ],
                    )
                ),
            ),
        )

    for name, frame in scored.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
    model_path = args.output / "model.npz"
    np.savez_compressed(
        model_path,
        feature_names=np.asarray(feature_names),
        robust_center=center,
        robust_scale=scale,
        coefficient=coefficient,
        intercept=np.asarray(intercept),
        branch_reference_names=np.asarray(list(branch_reference)),
        branch_reference=np.asarray(list(branch_reference.values())),
    )
    metrics = {
        "role": protocol["status"],
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "feature_count": len(feature_names),
        "feature_selection": False,
        "hyperparameter_search": False,
        "group_weights": group_weights,
        "real_gate": real_gate,
        "thresholds": thresholds,
        "evaluation": evaluation,
        "eligible_scores": eligible,
        "selected_score": selected,
        "selection_rule": protocol["selection"]["rule"],
        "protocol_sha256": sha256(args.protocol),
        "model_sha256": sha256(model_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CISE-P0 operator screen",
        "",
        f"- Selected score: **{selected or 'none'}**",
        f"- Feature count: {len(feature_names)}",
        "- Feature/hyperparameter search: no",
        "- New Chameleon images read: 0",
        "",
        "| Score | Real gate | GenImage Macro | GenImage Min | "
        "DDA Macro | Chameleon |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for score in score_names:
        report.append(
            f"| {score} | "
            f"{'PASS' if real_gate[score]['passed'] else 'FAIL'} | "
            f"{evaluation['genimage_development'][score]['macro_auroc']:.4f} | "
            f"{evaluation['genimage_development'][score]['minimum_generator_auroc']:.4f} | "
            f"{evaluation['dda_development'][score]['macro_auroc']:.4f} | "
            f"{evaluation['chameleon_development'][score]['macro_auroc']:.4f} |"
        )
    report.extend(
        [
            "",
            "P0 reuses previously read development images. It can select a "
            "frozen P1 candidate but is not independent confirmation.",
        ]
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P0 complete: selected={selected}; "
        f"runtime={metrics['runtime_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
