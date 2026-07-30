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


SCORE_NAMES = ("T_CRPT_D1", "T_CRPT_E0", "T_GM", "T_GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen CRPT D1 on paired DDA-COCO and report "
            "GenImage per-generator development results."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--real-gate",
        type=Path,
        default=Path("outputs/crpt_d1_real_gate"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/crpt_d1_dda/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d1_dda"),
    )
    return parser.parse_args()


def verify_frozen_inputs(
    protocol: dict[str, object],
    protocol_path: Path,
    real_gate: Path,
    manifest_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("e0_protocol", "e0_protocol_sha256"),
        ("e0_real_metrics", "e0_real_metrics_sha256"),
        ("e0_reference", "e0_reference_sha256"),
        ("e0_frozen_reference", "e0_frozen_reference_sha256"),
        ("e0_chameleon_manifest", "e0_chameleon_manifest_sha256"),
        ("e0_chameleon_metrics", "e0_chameleon_metrics_sha256"),
        ("checkpoint", "checkpoint_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
        ("imagenet_split", "imagenet_split_sha256"),
        ("lsun_split", "lsun_split_sha256"),
        ("baseline_references", "baseline_references_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")

    metrics_path = real_gate / "metrics.json"
    reference_path = real_gate / "reference.npz"
    frozen_path = real_gate / "frozen_reference.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if metrics["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("D1 real gate and protocol differ")
    if metrics["reference_sha256"] != sha256(reference_path):
        raise RuntimeError("D1 reference hash mismatch")
    if metrics["frozen_reference_sha256"] != sha256(frozen_path):
        raise RuntimeError("D1 frozen-reference hash mismatch")
    if not metrics["gate"]["real_pivot_established"]:
        raise RuntimeError("D1 real-only gate failed")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(protocol_path):
        raise RuntimeError("DDA manifest and protocol differ")
    expected_gate_hashes = {
        "real_manifest": metrics["real_manifest_sha256"],
        "metrics": sha256(metrics_path),
        "reference": sha256(reference_path),
        "frozen_reference": sha256(frozen_path),
    }
    if manifest["real_gate_hashes"] != expected_gate_hashes:
        raise RuntimeError("DDA manifest was not frozen from this gate")
    if not manifest["score_blind"]:
        raise RuntimeError("DDA manifest is not score-blind")
    return manifest, frozen


def verified_group_paths(
    manifest: dict[str, object],
) -> tuple[list[Path], dict[str, list[Path]], list[str]]:
    generators = [str(value) for value in manifest["generators"]]
    names: list[str] = []
    real: list[Path] = []
    fake: dict[str, list[Path]] = {
        generator: [] for generator in generators
    }
    for pair in manifest["pairs"]:
        names.append(str(pair["name"]))
        real_row = pair["real"]
        real_path = Path(str(real_row["path"]))
        if sha256(real_path).lower() != str(
            real_row["sha256"]
        ).lower():
            raise RuntimeError(f"DDA real image changed: {real_path}")
        real.append(real_path)
        for generator in generators:
            row = pair["fake"][generator]
            path = Path(str(row["path"]))
            if sha256(path).lower() != str(row["sha256"]).lower():
                raise RuntimeError(f"DDA fake image changed: {path}")
            fake[generator].append(path)
    return real, fake, names


def extract_group(
    name: str,
    paths: list[Path],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    protocol: dict[str, object],
) -> PivotFeatureBatch:
    pivot = protocol["pivot"]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(f"Extracting {name}: {len(paths)} images...", flush=True)
    batch = extract_pivot_features(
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
            f"{name} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def score_batch(
    batch: PivotFeatureBatch,
    label: str,
    generator: str,
    pair_names: list[str],
    d1_reference: object,
    e0_reference: object,
    gm_reference: object,
    gmn_reference: object,
) -> pd.DataFrame:
    d1_score, d1_components = score_pivot(
        batch.features, d1_reference
    )
    e0_score, _ = score_pivot(batch.features, e0_reference)
    gm_score, _ = score_crw(batch.gains, gm_reference)
    gmn_score, _ = score_crw(batch.gains, gmn_reference)
    frame = pd.DataFrame(
        {
            "pair_name": pair_names,
            "path": batch.paths,
            "label": label,
            "generator": generator,
            "T_CRPT_D1": d1_score,
            "T_CRPT_E0": e0_score,
            "T_GM": gm_score,
            "T_GMN": gmn_score,
        }
    )
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        frame[f"feature_{name}"] = batch.features[:, index]
        frame[f"component_D1_{name}"] = d1_components[:, index]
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


def evaluate_generators(
    real: pd.DataFrame,
    fake: dict[str, pd.DataFrame],
    d1_threshold: float,
    e0_threshold: float,
) -> dict[str, object]:
    by_generator: dict[str, dict[str, object]] = {}
    for generator, fake_frame in fake.items():
        by_generator[generator] = {
            name: binary_metrics(
                real[name].to_numpy(dtype=np.float64),
                fake_frame[name].to_numpy(dtype=np.float64),
                (
                    d1_threshold
                    if name == "T_CRPT_D1"
                    else (
                        e0_threshold
                        if name == "T_CRPT_E0"
                        else None
                    )
                ),
            )
            for name in SCORE_NAMES
        }
    macro = {
        name: float(
            np.mean(
                [
                    result[name]["auroc"]
                    for result in by_generator.values()
                ]
            )
        )
        for name in SCORE_NAMES
    }
    minimum = {
        name: float(
            np.min(
                [
                    result[name]["auroc"]
                    for result in by_generator.values()
                ]
            )
        )
        for name in SCORE_NAMES
    }
    macro_bacc = {
        name: float(
            np.mean(
                [
                    result[name]["balanced_accuracy"]
                    for result in by_generator.values()
                ]
            )
        )
        for name in ("T_CRPT_D1", "T_CRPT_E0")
    }
    return {
        "by_generator": by_generator,
        "macro_auroc": macro,
        "minimum_generator_auroc": minimum,
        "macro_fixed_threshold_balanced_accuracy": macro_bacc,
    }


def paired_macro_bootstrap(
    real: pd.DataFrame,
    fake: dict[str, pd.DataFrame],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    real_scores = {
        name: real[name].to_numpy(dtype=np.float64)
        for name in SCORE_NAMES
    }
    fake_scores = {
        generator: {
            name: frame[name].to_numpy(dtype=np.float64)
            for name in SCORE_NAMES
        }
        for generator, frame in fake.items()
    }
    count = len(real)
    rng = np.random.default_rng(seed)
    macro_values = {
        name: np.empty(replicates, dtype=np.float64)
        for name in SCORE_NAMES
    }
    delta_d1_e0 = np.empty(replicates, dtype=np.float64)
    delta_d1_gm = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        indices = rng.integers(0, count, size=count)
        replicate_macro: dict[str, float] = {}
        for name in SCORE_NAMES:
            generator_aucs = [
                global_v2.auc(
                    real_scores[name][indices],
                    fake_scores[generator][name][indices],
                )
                for generator in fake
            ]
            replicate_macro[name] = float(np.mean(generator_aucs))
            macro_values[name][replicate] = replicate_macro[name]
        delta_d1_e0[replicate] = (
            replicate_macro["T_CRPT_D1"]
            - replicate_macro["T_CRPT_E0"]
        )
        delta_d1_gm[replicate] = (
            replicate_macro["T_CRPT_D1"]
            - replicate_macro["T_GM"]
        )
    point = {
        name: float(
            np.mean(
                [
                    global_v2.auc(
                        real_scores[name],
                        fake_scores[generator][name],
                    )
                    for generator in fake
                ]
            )
        )
        for name in SCORE_NAMES
    }
    return {
        "replicates": replicates,
        "macro_auc_ci95": {
            name: np.quantile(values, (0.025, 0.975)).tolist()
            for name, values in macro_values.items()
        },
        "D1_minus_E0": {
            "point": point["T_CRPT_D1"] - point["T_CRPT_E0"],
            "ci95": np.quantile(
                delta_d1_e0, (0.025, 0.975)
            ).tolist(),
        },
        "D1_minus_T_GM": {
            "point": point["T_CRPT_D1"] - point["T_GM"],
            "ci95": np.quantile(
                delta_d1_gm, (0.025, 0.975)
            ).tolist(),
        },
    }


def genimage_report(
    protocol: dict[str, object],
    d1_reference: object,
    d1_threshold: float,
    e0_threshold: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    parent = protocol["parent"]
    e0_metrics = json.loads(
        Path(str(parent["e0_chameleon_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    score_path = Path(
        "outputs/crpt_e0_chameleon/genimage_diagnostic_scores.csv"
    )
    expected_hash = e0_metrics["genimage_secondary"]["scores_sha256"]
    if sha256(score_path) != expected_hash:
        raise RuntimeError("Frozen GenImage diagnostic scores changed")
    frame = pd.read_csv(score_path)
    features = frame[
        [f"feature_{name}" for name in PIVOT_FEATURE_NAMES]
    ].to_numpy(dtype=np.float64)
    d1_scores, components = score_pivot(features, d1_reference)
    frame["T_CRPT_D1"] = d1_scores
    frame = frame.rename(columns={"T_CRPT": "T_CRPT_E0"})
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        frame[f"component_D1_{name}"] = components[:, index]

    real = frame[frame["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ].reset_index(drop=True)
        for generator in protocol["genimage_mandatory_report"][
            "generators"
        ]
    }
    evaluation = evaluate_generators(
        real, fake, d1_threshold, e0_threshold
    )
    evaluation.update(
        {
            "role": "development diagnostic",
            "independent_confirmation": False,
            "real_count": len(real),
            "fake_count_per_generator": {
                generator: len(values)
                for generator, values in fake.items()
            },
            "D1_minus_E0_macro_point": (
                evaluation["macro_auroc"]["T_CRPT_D1"]
                - evaluation["macro_auroc"]["T_CRPT_E0"]
            ),
        }
    )
    return evaluation, frame


def write_report(metrics: dict[str, object], output: Path) -> None:
    dda = metrics["dda_coco"]
    genimage = metrics["genimage"]
    ci = dda["bootstrap"]["macro_auc_ci95"]["T_CRPT_D1"]
    lines = [
        "# CRPT D1 paired DDA-COCO and GenImage report",
        "",
        f"- D1 verdict: **{dda['verdict']}**",
        (
            "- DDA-COCO D1 Macro-AUROC: "
            f"**{dda['evaluation']['macro_auroc']['T_CRPT_D1']:.4f}** "
            f"(95% paired CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        (
            "- DDA-COCO E0 / T_GM Macro-AUROC: "
            f"{dda['evaluation']['macro_auroc']['T_CRPT_E0']:.4f} / "
            f"{dda['evaluation']['macro_auroc']['T_GM']:.4f}"
        ),
        (
            "- COCO-val fixed-threshold real FPR: "
            f"{dda['coco_real_fpr']:.3%}"
        ),
        (
            "- D1 macro fixed-threshold balanced accuracy: "
            f"{dda['evaluation']['macro_fixed_threshold_balanced_accuracy']['T_CRPT_D1']:.4f}"
        ),
        "",
        "## DDA-COCO per generator",
        "",
        "| Generator | D1 AUROC | E0 AUROC | T_GM AUROC | D1 TPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for generator, result in dda["evaluation"][
        "by_generator"
    ].items():
        lines.append(
            f"| {generator} | {result['T_CRPT_D1']['auroc']:.4f} "
            f"| {result['T_CRPT_E0']['auroc']:.4f} "
            f"| {result['T_GM']['auroc']:.4f} "
            f"| {result['T_CRPT_D1']['fake_tpr']:.3%} |"
        )
    lines.extend(
        [
            "",
            "## GenImage mandatory development report",
            "",
            (
                "- D1 / E0 Macro-AUROC: "
                f"{genimage['macro_auroc']['T_CRPT_D1']:.4f} / "
                f"{genimage['macro_auroc']['T_CRPT_E0']:.4f}"
            ),
            (
                "- D1 minimum generator AUROC: "
                f"{genimage['minimum_generator_auroc']['T_CRPT_D1']:.4f}"
            ),
            "",
            "| Generator | D1 AUROC | E0 AUROC | D1 TPR |",
            "|---|---:|---:|---:|",
        ]
    )
    for generator, result in genimage["by_generator"].items():
        lines.append(
            f"| {generator} | {result['T_CRPT_D1']['auroc']:.4f} "
            f"| {result['T_CRPT_E0']['auroc']:.4f} "
            f"| {result['T_CRPT_D1']['fake_tpr']:.3%} |"
        )
    lines.extend(
        [
            "",
            "GenImage is a required development diagnostic and is not "
            "counted as an independent confirmation.",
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
        raise RuntimeError("CRPT D1 protocol is not locked")
    manifest, frozen = verify_frozen_inputs(
        protocol, args.protocol, args.real_gate, args.manifest
    )
    real_paths, fake_paths, pair_names = verified_group_paths(manifest)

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
        d1_reference = pivot_reference_from_arrays(source)
    with np.load(Path(str(parent["e0_reference"]))) as source:
        e0_reference = pivot_reference_from_arrays(source)
    with np.load(Path(str(parent["baseline_references"]))) as source:
        gm_reference = crw_reference_from_arrays(source, "q75_GM")
        gmn_reference = crw_reference_from_arrays(source, "q75_GMN")
    d1_threshold = float(frozen["fixed_threshold"])
    e0_frozen = json.loads(
        Path(str(parent["e0_frozen_reference"])).read_text(
            encoding="utf-8"
        )
    )
    e0_threshold = float(e0_frozen["fixed_threshold"])

    real_batch = extract_group(
        "paired COCO-val real",
        real_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        protocol,
    )
    real = score_batch(
        real_batch,
        "real",
        "real",
        pair_names,
        d1_reference,
        e0_reference,
        gm_reference,
        gmn_reference,
    )
    fake: dict[str, pd.DataFrame] = {}
    for generator in manifest["generators"]:
        batch = extract_group(
            f"paired DDA fake/{generator}",
            fake_paths[generator],
            model,
            checkpoint,
            device,
            wavelet_config,
            protocol,
        )
        fake[generator] = score_batch(
            batch,
            "fake",
            generator,
            pair_names,
            d1_reference,
            e0_reference,
            gm_reference,
            gmn_reference,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    score_frame = pd.concat(
        [real, *fake.values()], ignore_index=True
    )
    scores_path = args.output / "dda_scores.csv"
    score_frame.to_csv(scores_path, index=False)

    evaluation = evaluate_generators(
        real, fake, d1_threshold, e0_threshold
    )
    bootstrap = paired_macro_bootstrap(
        real,
        fake,
        replicates=int(
            protocol["dda_coco_primary"][
                "paired_bootstrap_replicates"
            ]
        ),
        seed=int(protocol["seed"]) + 9000,
    )
    d1_real_fpr = float(
        np.mean(
            real["T_CRPT_D1"].to_numpy(dtype=np.float64)
            > d1_threshold
        )
    )
    gate_config = protocol["dda_coco_primary"]["gates"]
    gates = {
        "macro_signal": (
            bootstrap["macro_auc_ci95"]["T_CRPT_D1"][0]
            > float(gate_config["macro_auc_lower_ci_above"])
        ),
        "fixed_coco_real_fpr": (
            d1_real_fpr
            <= float(gate_config["fixed_coco_real_fpr_at_most"])
        ),
        "fixed_threshold_operational": (
            evaluation[
                "macro_fixed_threshold_balanced_accuracy"
            ]["T_CRPT_D1"]
            > float(
                gate_config[
                    "macro_fixed_threshold_balanced_accuracy_above"
                ]
            )
        ),
        "D1_vs_E0_noninferiority": (
            bootstrap["D1_minus_E0"]["ci95"][0]
            > float(
                gate_config[
                    "D1_minus_E0_noninferiority_lower_ci_above"
                ]
            )
        ),
        "D1_increment_over_T_GM": (
            bootstrap["D1_minus_T_GM"]["ci95"][0]
            > float(
                gate_config[
                    "D1_minus_T_GM_lower_ci_above"
                ]
            )
        ),
    }
    passed = all(gates.values())

    genimage, genimage_frame = genimage_report(
        protocol, d1_reference, d1_threshold, e0_threshold
    )
    genimage_path = args.output / "genimage_scores.csv"
    genimage_frame.to_csv(genimage_path, index=False)
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "model_refit": False,
        "feature_or_weight_change_from_e0": False,
        "chameleon_reused_for_d1_selection": False,
        "dda_score_based_selection": False,
        "threshold_changed_after_fake": False,
        "dda_coco": {
            "paired_count": len(real),
            "generator_count": len(fake),
            "evaluation": evaluation,
            "bootstrap": bootstrap,
            "coco_real_fpr": d1_real_fpr,
            "gates": gates,
            "all_gates_passed": passed,
            "verdict": "GO" if passed else "NO-GO",
        },
        "genimage": genimage,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "real_gate_metrics_sha256": sha256(
            args.real_gate / "metrics.json"
        ),
        "reference_sha256": sha256(
            args.real_gate / "reference.npz"
        ),
        "manifest_sha256": sha256(args.manifest),
        "dda_scores_sha256": sha256(scores_path),
        "genimage_scores_sha256": sha256(genimage_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    macro = evaluation["macro_auroc"]["T_CRPT_D1"]
    ci = bootstrap["macro_auc_ci95"]["T_CRPT_D1"]
    print(
        f"CRPT D1 DDA-COCO: {metrics['dda_coco']['verdict']}; "
        f"Macro-AUC={macro:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; "
        f"COCO FPR={d1_real_fpr:.3%}; "
        "GenImage Macro-AUC="
        f"{genimage['macro_auroc']['T_CRPT_D1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
