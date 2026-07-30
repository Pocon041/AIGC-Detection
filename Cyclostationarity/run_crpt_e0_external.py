from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import (
    load_full_predictor,
    reference_from_arrays as crw_reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.pivot import (
    PIVOT_FEATURE_NAMES,
    PivotFeatureBatch,
    extract_pivot_features,
    reference_from_arrays as pivot_reference_from_arrays,
    score_pivot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the frozen CRPT E0 pivot on the untouched "
            "Chameleon holdout and the diagnostic GenImage validation."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_e0_protocol.json"),
    )
    parser.add_argument(
        "--real-gate",
        type=Path,
        default=Path("outputs/crpt_e0_real_gate"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/crpt_e0_chameleon/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_e0_chameleon"),
    )
    parser.add_argument(
        "--skip-genimage",
        action="store_true",
        help="Skip the secondary, previously used GenImage diagnostic.",
    )
    return parser.parse_args()


def verify_frozen_inputs(
    protocol: dict[str, object],
    protocol_path: Path,
    real_gate: Path,
    manifest_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    parent = protocol["parent"]
    pairs = (
        ("checkpoint", "checkpoint_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
        ("imagenet_split", "imagenet_split_sha256"),
        ("lsun_split", "lsun_split_sha256"),
        ("baseline_references", "baseline_references_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
        ("prior_chameleon_manifest", "prior_chameleon_manifest_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")

    metrics_path = real_gate / "metrics.json"
    reference_path = real_gate / "reference.npz"
    frozen_path = real_gate / "frozen_reference.json"
    gate = json.loads(metrics_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if gate["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("Real gate and protocol differ")
    if gate["reference_sha256"] != sha256(reference_path):
        raise RuntimeError("Pivot reference hash mismatch")
    if gate["frozen_reference_sha256"] != sha256(frozen_path):
        raise RuntimeError("Frozen-reference hash mismatch")
    if not gate["gate"]["real_pivot_established"]:
        raise RuntimeError("Real-only pivot gate did not pass")
    if not frozen["real_pivot_established"]:
        raise RuntimeError("Frozen pivot is not established")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("Manifest and protocol differ")
    expected_gate_hashes = {
        "metrics": sha256(metrics_path),
        "reference": sha256(reference_path),
        "frozen_reference": sha256(frozen_path),
    }
    if manifest["real_gate_hashes"] != expected_gate_hashes:
        raise RuntimeError("Manifest was not frozen from this real gate")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("Holdout selection was not score-blind")
    return manifest, frozen


def record_paths(rows: list[dict[str, object]]) -> list[Path]:
    output: list[Path] = []
    for row in rows:
        path = Path(str(row["path"]))
        if sha256(path).lower() != str(row["sha256"]).lower():
            raise RuntimeError(f"Selected image changed: {path}")
        output.append(path)
    return output


def extract_group(
    name: str,
    paths: list[Path],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    protocol: dict[str, object],
) -> PivotFeatureBatch:
    preprocessing = protocol["preprocessing"]
    geometry = protocol["residual_geometry"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting {name}: {len(paths)} images...", flush=True)
    batch = extract_pivot_features(
        paths=paths,
        model=model,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(preprocessing["excluded_border_pixels"]),
        residual_clip=float(geometry["residual_clip"]),
        spatial_stride=int(geometry["covariance_spatial_stride"]),
        lags=tuple(
            (int(lag[0]), int(lag[1]))
            for lag in geometry["spatial_lags"]
        ),
        epsilon=float(geometry["epsilon"]),
        luma_loader=q75_loader,
    )
    if len(batch.paths) != len(paths):
        raise RuntimeError(
            f"{name} accepted {len(batch.paths)}/{len(paths)} paths"
        )
    return batch


def score_frame(
    batch: PivotFeatureBatch,
    label: str,
    generator: str,
    pivot_reference: object,
    gm_reference: object,
    gmn_reference: object,
) -> pd.DataFrame:
    pivot_scores, components = score_pivot(
        batch.features, pivot_reference
    )
    gm_scores, _ = score_crw(batch.gains, gm_reference)
    gmn_scores, _ = score_crw(batch.gains, gmn_reference)
    frame = pd.DataFrame(
        {
            "path": batch.paths,
            "label": label,
            "generator": generator,
            "T_CRPT": pivot_scores,
            "T_GM": gm_scores,
            "T_GMN": gmn_scores,
        }
    )
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        frame[f"feature_{name}"] = batch.features[:, index]
        frame[f"component_{name}"] = components[:, index]
    return frame


def binary_metrics(
    real: np.ndarray,
    fake: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    scores = np.concatenate((real, fake))
    output = {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
    }
    if threshold is not None:
        real_positive = real > threshold
        fake_positive = fake > threshold
        output.update(
            {
                "threshold": float(threshold),
                "comparison": ">",
                "real_fpr": float(np.mean(real_positive)),
                "fake_tpr": float(np.mean(fake_positive)),
                "balanced_accuracy": float(
                    0.5
                    * (
                        np.mean(~real_positive)
                        + np.mean(fake_positive)
                    )
                ),
            }
        )
    return output


def paired_bootstrap(
    real_scores: dict[str, np.ndarray],
    fake_scores: dict[str, np.ndarray],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    names = tuple(real_scores)
    real_count = len(next(iter(real_scores.values())))
    fake_count = len(next(iter(fake_scores.values())))
    rng = np.random.default_rng(seed)
    aucs = {
        name: np.empty(replicates, dtype=np.float64)
        for name in names
    }
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_index = rng.integers(0, real_count, size=real_count)
        fake_index = rng.integers(0, fake_count, size=fake_count)
        for name in names:
            aucs[name][replicate] = global_v2.auc(
                real_scores[name][real_index],
                fake_scores[name][fake_index],
            )
        deltas[replicate] = (
            aucs["T_CRPT"][replicate]
            - aucs["T_GM"][replicate]
        )
    point_delta = global_v2.auc(
        real_scores["T_CRPT"], fake_scores["T_CRPT"]
    ) - global_v2.auc(
        real_scores["T_GM"], fake_scores["T_GM"]
    )
    return {
        "replicates": replicates,
        "auc_ci95": {
            name: np.quantile(values, (0.025, 0.975)).tolist()
            for name, values in aucs.items()
        },
        "T_CRPT_minus_T_GM": {
            "point": float(point_delta),
            "ci95": np.quantile(
                deltas, (0.025, 0.975)
            ).tolist(),
        },
    }


def quantiles(values: np.ndarray) -> dict[str, float]:
    points = np.quantile(values, (0.05, 0.25, 0.5, 0.75, 0.95))
    return {
        name: float(value)
        for name, value in zip(
            ("q05", "q25", "q50", "q75", "q95"),
            points,
            strict=True,
        )
    }


def component_summary(
    frame: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for name in PIVOT_FEATURE_NAMES:
        values = frame[f"component_{name}"].to_numpy(
            dtype=np.float64
        )
        output[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "q90": float(np.quantile(values, 0.90)),
        }
    return output


def genimage_diagnostic(
    protocol: dict[str, object],
    manifest: dict[str, object],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    pivot_reference: object,
    gm_reference: object,
    gmn_reference: object,
    threshold: float,
    output: Path,
) -> dict[str, object]:
    real_batch = extract_group(
        "GenImage diagnostic real",
        [Path(str(path)) for path in manifest["validation"]["real"]],
        model,
        checkpoint,
        device,
        wavelet_config,
        protocol,
    )
    real = score_frame(
        real_batch,
        "real",
        "real",
        pivot_reference,
        gm_reference,
        gmn_reference,
    )
    frames = [real]
    by_generator: dict[str, dict[str, float]] = {}
    for generator in protocol["genimage_secondary"]["macro_generators"]:
        fake_batch = extract_group(
            f"GenImage diagnostic fake/{generator}",
            [
                Path(str(path))
                for path in manifest["validation"]["fake"][generator]
            ],
            model,
            checkpoint,
            device,
            wavelet_config,
            protocol,
        )
        fake = score_frame(
            fake_batch,
            "fake",
            str(generator),
            pivot_reference,
            gm_reference,
            gmn_reference,
        )
        frames.append(fake)
        by_generator[str(generator)] = binary_metrics(
            real["T_CRPT"].to_numpy(dtype=np.float64),
            fake["T_CRPT"].to_numpy(dtype=np.float64),
            threshold,
        )
    combined = pd.concat(frames, ignore_index=True)
    score_path = output / "genimage_diagnostic_scores.csv"
    combined.to_csv(score_path, index=False)
    aucs = [values["auroc"] for values in by_generator.values()]
    baccs = [
        values["balanced_accuracy"]
        for values in by_generator.values()
    ]
    return {
        "development_data_reused": True,
        "role": "secondary diagnostic only",
        "real_count": len(real),
        "fake_count": len(combined) - len(real),
        "by_generator": by_generator,
        "macro_auroc": float(np.mean(aucs)),
        "minimum_generator_auroc": float(np.min(aucs)),
        "macro_fixed_threshold_balanced_accuracy": float(
            np.mean(baccs)
        ),
        "scores_sha256": sha256(score_path),
    }


def write_report(metrics: dict[str, object], output: Path) -> None:
    primary = metrics["chameleon_zero_shot"]
    evaluation = primary["evaluation"]
    bootstrap = primary["bootstrap"]
    crpt = evaluation["T_CRPT"]
    ci = bootstrap["auc_ci95"]["T_CRPT"]
    delta = bootstrap["T_CRPT_minus_T_GM"]
    lines = [
        "# CRPT E0 Chameleon zero-shot",
        "",
        f"- Verdict: **{primary['verdict']}**",
        (
            f"- T_CRPT AUROC: **{crpt['auroc']:.4f}** "
            f"(95% paired-bootstrap CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        f"- Average precision: {crpt['average_precision']:.4f}",
        (
            "- Fixed-threshold real FPR / fake TPR / balanced accuracy: "
            f"{crpt['real_fpr']:.4f} / {crpt['fake_tpr']:.4f} / "
            f"{crpt['balanced_accuracy']:.4f}"
        ),
        (
            "- T_GM / T_GMN AUROC: "
            f"{evaluation['T_GM']['auroc']:.4f} / "
            f"{evaluation['T_GMN']['auroc']:.4f}"
        ),
        (
            "- T_CRPT minus T_GM: "
            f"{delta['point']:+.4f} "
            f"(95% CI {delta['ci95'][0]:+.4f}–"
            f"{delta['ci95'][1]:+.4f})"
        ),
        "",
        "## Frozen decisions",
        "",
        "- No model, feature, score weight, direction, or threshold was changed.",
        (
            "- The Chameleon manifest was selected before scores and "
            "excludes exact parent-image overlap."
        ),
        "- Chameleon labels were used only to request equal stratum counts.",
        "",
        "## Gate results",
        "",
    ]
    lines.extend(
        f"- {name}: `{value}`"
        for name, value in primary["gates"].items()
    )
    if metrics.get("genimage_secondary") is not None:
        secondary = metrics["genimage_secondary"]
        lines.extend(
            [
                "",
                "## GenImage development diagnostic",
                "",
                (
                    f"- Macro AUROC: {secondary['macro_auroc']:.4f}; "
                    "minimum generator AUROC: "
                    f"{secondary['minimum_generator_auroc']:.4f}"
                ),
                (
                    "- This reuses development data and is not an "
                    "independent confirmation."
                ),
            ]
        )
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRPT E0 protocol is not locked")
    manifest, frozen = verify_frozen_inputs(
        protocol,
        args.protocol,
        args.real_gate,
        args.manifest,
    )
    real_paths = record_paths(manifest["real_test"])
    fake_paths = record_paths(manifest["fake_test"])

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
    with np.load(args.real_gate / "reference.npz") as source:
        pivot_reference = pivot_reference_from_arrays(source)
    with np.load(Path(str(parent["baseline_references"]))) as source:
        gm_reference = crw_reference_from_arrays(source, "q75_GM")
        gmn_reference = crw_reference_from_arrays(source, "q75_GMN")
    threshold = float(frozen["fixed_threshold"])

    real_batch = extract_group(
        "untouched Chameleon real",
        real_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        protocol,
    )
    fake_batch = extract_group(
        "untouched Chameleon fake",
        fake_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        protocol,
    )
    real = score_frame(
        real_batch,
        "real",
        "chameleon",
        pivot_reference,
        gm_reference,
        gmn_reference,
    )
    fake = score_frame(
        fake_batch,
        "fake",
        "chameleon",
        pivot_reference,
        gm_reference,
        gmn_reference,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    scores = pd.concat((real, fake), ignore_index=True)
    scores_path = args.output / "zero_shot_scores.csv"
    scores.to_csv(scores_path, index=False)

    score_names = ("T_CRPT", "T_GM", "T_GMN")
    evaluation = {
        name: binary_metrics(
            real[name].to_numpy(dtype=np.float64),
            fake[name].to_numpy(dtype=np.float64),
            threshold if name == "T_CRPT" else None,
        )
        for name in score_names
    }
    bootstrap = paired_bootstrap(
        {
            name: real[name].to_numpy(dtype=np.float64)
            for name in score_names
        },
        {
            name: fake[name].to_numpy(dtype=np.float64)
            for name in score_names
        },
        replicates=int(
            protocol["external_test"]["bootstrap_replicates"]
        ),
        seed=int(protocol["seed"]) + 9100,
    )
    gates_config = protocol["external_test"]["gates"]
    auc_ci = bootstrap["auc_ci95"]["T_CRPT"]
    delta_ci = bootstrap["T_CRPT_minus_T_GM"]["ci95"]
    gates = {
        "external_signal": (
            auc_ci[0]
            > float(gates_config["external_signal_lower_ci_above"])
        ),
        "useful_signal": (
            auc_ci[0]
            > float(gates_config["useful_signal_lower_ci_above"])
        ),
        "fixed_threshold_operational": (
            evaluation["T_CRPT"]["balanced_accuracy"]
            > float(
                gates_config[
                    "fixed_threshold_balanced_accuracy_above"
                ]
            )
        ),
        "increment_over_T_GM": (
            delta_ci[0]
            > float(
                gates_config[
                    "paired_T_CRPT_minus_T_GM_lower_ci_above"
                ]
            )
        ),
    }
    all_gates = all(gates.values())

    genimage = None
    if not args.skip_genimage:
        genimage_manifest = json.loads(
            Path(str(parent["genimage_manifest"])).read_text(
                encoding="utf-8"
            )
        )
        genimage = genimage_diagnostic(
            protocol=protocol,
            manifest=genimage_manifest,
            model=model,
            checkpoint=checkpoint,
            device=device,
            wavelet_config=wavelet_config,
            pivot_reference=pivot_reference,
            gm_reference=gm_reference,
            gmn_reference=gmn_reference,
            threshold=threshold,
            output=args.output,
        )

    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "model_refit": False,
        "feature_selection_after_fake": False,
        "score_weight_tuning": False,
        "direction_flip": False,
        "threshold_changed": False,
        "chameleon_zero_shot": {
            "real_count": len(real),
            "fake_count": len(fake),
            "evaluation": evaluation,
            "bootstrap": bootstrap,
            "score_distributions": {
                "real": {
                    name: quantiles(
                        real[name].to_numpy(dtype=np.float64)
                    )
                    for name in score_names
                },
                "fake": {
                    name: quantiles(
                        fake[name].to_numpy(dtype=np.float64)
                    )
                    for name in score_names
                },
            },
            "component_summary": {
                "real": component_summary(real),
                "fake": component_summary(fake),
            },
            "gates": gates,
            "all_gates_passed": all_gates,
            "verdict": "GO" if all_gates else "NO-GO",
        },
        "genimage_secondary": genimage,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "real_gate_metrics_sha256": sha256(
            args.real_gate / "metrics.json"
        ),
        "reference_sha256": sha256(
            args.real_gate / "reference.npz"
        ),
        "frozen_reference_sha256": sha256(
            args.real_gate / "frozen_reference.json"
        ),
        "manifest_sha256": sha256(args.manifest),
        "zero_shot_scores_sha256": sha256(scores_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    crpt = evaluation["T_CRPT"]
    print(
        f"CRPT E0 Chameleon: {metrics['chameleon_zero_shot']['verdict']}; "
        f"AUC={crpt['auroc']:.4f} "
        f"[{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]; "
        f"FPR={crpt['real_fpr']:.3%}; "
        f"TPR={crpt['fake_tpr']:.3%}; "
        f"BAcc={crpt['balanced_accuracy']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
