from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_gain_features,
    fit_crw_reference,
    load_full_predictor,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.data import image_files


SCORE_COLUMNS = ("T_GM", "T_GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen conditional-predictability-gap baseline on a "
            "disjoint GenImage-Tiny confirmation block."
        )
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cpg_v1_protocol.json")
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cpg_v1_holdout")
    )
    return parser.parse_args()


def eligible(paths: list[Path], resolution: int) -> list[Path]:
    result: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                result.append(path)
        except OSError:
            continue
    return result


def excluded_paths(manifest_path: Path) -> set[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        str(Path(path).resolve()).lower()
        for rows in manifest.values()
        for path in rows
    }


def select_disjoint(
    paths: list[Path],
    excluded: set[str],
    count: int,
    seed: int,
    resolution: int,
) -> list[str]:
    candidates = [
        path
        for path in eligible(paths, resolution)
        if str(path.resolve()).lower() not in excluded
    ]
    random.Random(seed).shuffle(candidates)
    if len(candidates) < count:
        raise ValueError(
            f"Need {count} disjoint eligible images, found {len(candidates)}"
        )
    return [str(path) for path in candidates[:count]]


def confirmation_manifest(
    protocol: dict[str, object],
    resolution: int,
) -> dict[str, list[str]]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    excluded = excluded_paths(Path(str(data["exclude_manifest"])))
    count_real = int(data["confirmation_count"])
    count_fake = int(data["fake_per_generator"])
    seed = int(protocol["seed"])
    output = {
        "real": select_disjoint(
            image_files(root / str(data["confirmation_real_directory"])),
            excluded,
            count_real,
            seed + 100,
            resolution,
        )
    }
    for index, (dataset, generator) in enumerate(
        protocol["dataset_to_generator"].items()
    ):
        output[str(generator)] = select_disjoint(
            image_files(root / str(dataset) / "val" / "ai"),
            excluded,
            count_fake,
            seed + 1000 + index,
            resolution,
        )
    flattened = [path for rows in output.values() for path in rows]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("CPG confirmation manifest has duplicate paths")
    if {
        str(Path(path).resolve()).lower() for path in flattened
    } & excluded:
        raise RuntimeError("CPG confirmation overlaps excluded CRW paths")
    return output


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def generator_auc(
    scores: pd.DataFrame, generators: list[str]
) -> dict[str, dict[str, float]]:
    real = scores[scores["label"] == "real"]
    output: dict[str, dict[str, float]] = {}
    for generator in generators:
        fake = scores[
            (scores["label"] == "fake")
            & (scores["generator"] == generator)
        ]
        output[generator] = {
            score: auc(
                real[score].to_numpy(), fake[score].to_numpy()
            )
            for score in SCORE_COLUMNS
        }
    return output


def macro_auc(
    metrics: dict[str, dict[str, float]], generators: list[str]
) -> dict[str, float]:
    return {
        score: float(
            np.mean([metrics[generator][score] for generator in generators])
        )
        for score in SCORE_COLUMNS
    }


def bootstrap_macro(
    scores: pd.DataFrame,
    generators: list[str],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    real = scores[scores["label"] == "real"]
    fake = {
        generator: scores[
            (scores["label"] == "fake")
            & (scores["generator"] == generator)
        ]
        for generator in generators
    }
    samples = {
        score: np.empty(replicates, dtype=np.float64)
        for score in SCORE_COLUMNS
    }
    for replicate in range(replicates):
        sampled_real = real.iloc[
            rng.integers(0, len(real), size=len(real))
        ]
        rows = {score: [] for score in SCORE_COLUMNS}
        for generator in generators:
            source = fake[generator]
            sampled_fake = source.iloc[
                rng.integers(0, len(source), size=len(source))
            ]
            for score in SCORE_COLUMNS:
                rows[score].append(
                    auc(
                        sampled_real[score].to_numpy(),
                        sampled_fake[score].to_numpy(),
                    )
                )
        for score in SCORE_COLUMNS:
            samples[score][replicate] = float(np.mean(rows[score]))
    return {
        "replicates": replicates,
        **{
            f"{score}_macro_auc_ci95": np.quantile(
                values, (0.025, 0.975)
            ).tolist()
            for score, values in samples.items()
        },
    }


def subband_audit(
    details: pd.DataFrame,
    generators: list[str],
    subband_names: list[str],
) -> tuple[dict[str, object], dict[str, object]]:
    keys = ["path", "label", "generator"]
    columns = ["GM_subscore", "GMN_subscore"]
    leave_one_out: dict[str, object] = {}
    single: dict[str, object] = {}
    for subband in subband_names:
        omitted = (
            details[details["subband"] != subband]
            .groupby(keys, as_index=False)[columns]
            .mean()
            .rename(
                columns={
                    "GM_subscore": "T_GM",
                    "GMN_subscore": "T_GMN",
                }
            )
        )
        selected = details[details["subband"] == subband].rename(
            columns={
                "GM_subscore": "T_GM",
                "GMN_subscore": "T_GMN",
            }
        )
        leave_one_out[subband] = macro_auc(
            generator_auc(omitted, generators), generators
        )
        single[subband] = macro_auc(
            generator_auc(selected, generators), generators
        )
    return leave_one_out, single


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CPG protocol is not locked")
    checkpoint_path = Path(
        str(protocol["parent_predictor"]["checkpoint"])
    )
    expected = str(
        protocol["parent_predictor"]["checkpoint_sha256"]
    ).lower()
    if sha256(checkpoint_path).lower() != expected:
        raise RuntimeError("V3 predictor checkpoint hash mismatch")

    split_manifest_path = Path(str(protocol["data"]["split_manifest"]))
    split_manifest = json.loads(
        split_manifest_path.read_text(encoding="utf-8")
    )
    resolution = int(d0["data"]["input_resolution"])
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(d0["wavelet"]["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(checkpoint_path, device)
    reference_paths = [Path(path) for path in split_manifest["white"]]
    calibration_paths = [
        Path(path) for path in split_manifest["calibration"]
    ]
    if set(reference_paths) & set(calibration_paths):
        raise RuntimeError("White and calibration real splits overlap")

    print("Fitting CPG references on white real images...", flush=True)
    white = extract_gain_features(
        reference_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    print("Scoring CPG conformal-calibration real images...", flush=True)
    calibration = extract_gain_features(
        calibration_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    mad_floor = float(protocol["features"]["mad_floor"])
    references = {}
    audits = {}
    calibration_scores = {}
    for name, feature_count in (("GM", 1), ("GMN", 2)):
        reference, audit = fit_crw_reference(
            white.gains, feature_count, mad_floor
        )
        references[name] = reference
        audits[name] = audit
        score, _ = score_crw(calibration.gains, reference)
        calibration_scores[name] = np.sort(score)

    manifest = confirmation_manifest(protocol, resolution)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "confirmation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    score_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for generator, paths in manifest.items():
        print(f"Scoring CPG {generator}: {len(paths)} images", flush=True)
        batch = extract_gain_features(
            [Path(path) for path in paths],
            model,
            checkpoint,
            device,
            wavelet_config,
            border,
        )
        scores = {}
        subscores = {}
        for name in ("GM", "GMN"):
            scores[name], subscores[name] = score_crw(
                batch.gains, references[name]
            )
        label = "real" if generator == "real" else "fake"
        for image, path in enumerate(batch.paths):
            row: dict[str, object] = {
                "path": path,
                "label": label,
                "generator": generator,
            }
            for name in ("GM", "GMN"):
                value = float(scores[name][image])
                row[f"T_{name}"] = value
                row[f"p_{name}"] = conformal_pvalue(
                    value, calibration_scores[name]
                )
            score_rows.append(row)
            for subband, subband_name in enumerate(batch.subband_names):
                detail_rows.append(
                    {
                        "path": path,
                        "label": label,
                        "generator": generator,
                        "subband": subband_name,
                        "GM_subscore": float(
                            subscores["GM"][image, subband]
                        ),
                        "GMN_subscore": float(
                            subscores["GMN"][image, subband]
                        ),
                    }
                )

    scores_frame = pd.DataFrame(score_rows)
    details_frame = pd.DataFrame(detail_rows)
    all_generators = list(protocol["primary_generators"]) + list(
        protocol["secondary_generators"]
    )
    primary = list(protocol["primary_generators"])
    per_generator = generator_auc(scores_frame, all_generators)
    primary_macro = macro_auc(per_generator, primary)
    bootstrap = bootstrap_macro(
        scores_frame,
        primary,
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    leave_one_out, single = subband_audit(
        details_frame, primary, list(white.subband_names)
    )
    primary_above = [
        generator
        for generator in primary
        if per_generator[generator]["T_GMN"] > 0.6
    ]
    loo_above = sum(
        values["T_GMN"] > 0.5 for values in leave_one_out.values()
    )
    gate = {
        "T_GMN_macro_auc_lower_ci_above_0.5": (
            bootstrap["T_GMN_macro_auc_ci95"][0] > 0.5
        ),
        "at_least_two_primary_generator_auc_above_0.6": (
            len(primary_above) >= 2
        ),
        "at_least_seven_leave_one_subband_out_macro_auc_above_0.5": (
            loo_above >= 7
        ),
    }
    gate["statistical_go"] = all(gate.values())
    real = scores_frame[scores_frame["label"] == "real"]
    empirical_fpr = {
        name: float(np.mean(real[f"p_{name}"] <= 0.05))
        for name in ("GM", "GMN")
    }
    scores_frame.to_csv(args.output / "scores.csv", index=False)
    details_frame.to_csv(args.output / "subband_scores.csv", index=False)
    np.savez_compressed(
        args.output / "cpg_references.npz",
        GM_median=references["GM"].median,
        GM_scale=references["GM"].scale,
        GM_location=references["GM"].location,
        GM_precision=references["GM"].precision,
        GMN_median=references["GMN"].median,
        GMN_scale=references["GMN"].scale,
        GMN_location=references["GMN"].location,
        GMN_precision=references["GMN"].precision,
        calibration_GM=calibration_scores["GM"],
        calibration_GMN=calibration_scores["GMN"],
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "direction_flips_used": False,
        "reference_real_count": len(white.paths),
        "calibration_real_count": len(calibration.paths),
        "confirmation_real_count": int(
            np.sum(scores_frame["label"] == "real")
        ),
        "confirmation_fake_count": int(
            np.sum(scores_frame["label"] == "fake")
        ),
        "reference_audits": audits,
        "generator_metrics": per_generator,
        "primary_macro": primary_macro,
        "bootstrap": bootstrap,
        "test_real_empirical_fpr_at_0.05": empirical_fpr,
        "primary_generators_above_0.6": primary_above,
        "leave_one_subband_out": leave_one_out,
        "single_subband": single,
        "leave_one_out_T_GMN_above_0.5_count": loo_above,
        "gate": gate,
        "d1_authorized": False,
        "d1_reason": (
            "GenImage-Tiny is source/codec confounded and cannot alone "
            "authorize D1."
        ),
        "protocol_sha256": sha256(args.protocol),
        "confirmation_manifest_sha256": sha256(manifest_path),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Conditional Predictability Gap v1",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        "- Direction flips: **none**",
        (
            "- Statistical gate: "
            f"**{'PASS' if gate['statistical_go'] else 'FAIL'}**"
        ),
        "- D1 authorized: **NO** (GenImage-Tiny source/codec confounding)",
        "",
        "## Primary macro results",
        "",
        f"- T_GM AUROC: {primary_macro['T_GM']:.4f}",
        f"- T_GMN AUROC: {primary_macro['T_GMN']:.4f}",
        (
            "- T_GMN 95% CI: "
            f"[{bootstrap['T_GMN_macro_auc_ci95'][0]:.4f}, "
            f"{bootstrap['T_GMN_macro_auc_ci95'][1]:.4f}]"
        ),
        "",
        "## Generator AUROC",
        "",
        "| Generator | T_GM | T_GMN |",
        "|---|---:|---:|",
    ]
    for generator in all_generators:
        row = per_generator[generator]
        report.append(
            f"| {generator} | {row['T_GM']:.4f} | "
            f"{row['T_GMN']:.4f} |"
        )
    report.extend(
        [
            "",
            "## Audits",
            "",
            f"- LOO subbands with T_GMN macro AUROC > 0.5: {loo_above}/9",
            (
                "- Confirmation-real empirical FPR at alpha=0.05: "
                f"GM={empirical_fpr['GM']:.4%}, "
                f"GMN={empirical_fpr['GMN']:.4%}"
            ),
        ]
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
