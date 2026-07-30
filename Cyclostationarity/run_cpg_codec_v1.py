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

from cyclo_pilot.codec_match import (
    JPEGHistory,
    common_jpeg_luma,
    jpeg_history,
    matched_history_jpeg_luma,
)
from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_gain_features,
    fit_crw_reference,
    load_full_predictor,
    reference_to_arrays,
    score_crw,
)
from cyclo_pilot.csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    protocol_from_json,
    sha256,
)
from cyclo_pilot.data import image_files


CONDITIONS = ("native", "symmetric_q75", "history_matched_q75")
SCORES = ("T_GM", "T_GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CPG JPEG-history matching confirmation."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cpg_codec_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cpg_codec_v1")
    )
    return parser.parse_args()


def excluded_paths(paths: list[str]) -> set[str]:
    excluded: set[str] = set()
    for manifest_path in paths:
        manifest = json.loads(
            Path(manifest_path).read_text(encoding="utf-8")
        )
        excluded.update(
            str(Path(path).resolve()).lower()
            for rows in manifest.values()
            for path in rows
        )
    return excluded


def fake_eligible(
    paths: list[Path], excluded: set[str], resolution: int
) -> list[Path]:
    output: list[Path] = []
    for path in paths:
        if str(path.resolve()).lower() in excluded:
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def real_eligible(
    paths: list[Path], excluded: set[str], resolution: int
) -> list[tuple[Path, JPEGHistory]]:
    output: list[tuple[Path, JPEGHistory]] = []
    for path in paths:
        if str(path.resolve()).lower() in excluded:
            continue
        try:
            with Image.open(path) as image:
                if image.mode != "RGB":
                    continue
            output.append((path, jpeg_history(path, resolution)))
        except (OSError, ValueError):
            continue
    return output


def build_manifest(
    protocol: dict[str, object],
    protocol_path: Path,
    resolution: int,
) -> dict[str, object]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    excluded = excluded_paths(
        [str(path) for path in data["exclude_manifests"]]
    )
    count = int(data["per_label_per_generator"])
    seed = int(protocol["seed"])
    generators: dict[str, object] = {}
    for index, (dataset, generator) in enumerate(
        protocol["dataset_to_generator"].items()
    ):
        real = real_eligible(
            image_files(root / str(dataset) / "val" / "nature"),
            excluded,
            resolution,
        )
        fake = fake_eligible(
            image_files(root / str(dataset) / "val" / "ai"),
            excluded,
            resolution,
        )
        random.Random(seed + 1000 + index).shuffle(real)
        random.Random(seed + 2000 + index).shuffle(fake)
        if len(real) < count or len(fake) < count:
            raise ValueError(
                f"{generator}: need {count}/{count} eligible real/fake, "
                f"found {len(real)}/{len(fake)}"
            )
        selected_real = real[:count]
        selected_fake = fake[:count]
        generators[str(generator)] = {
            "dataset": str(dataset),
            "real": [str(path) for path, _ in selected_real],
            "fake": [str(path) for path in selected_fake],
            "paired_real_history": [
                {
                    "digest": history.digest,
                    "subsampling": history.subsampling,
                    "qtable_count": len(history.qtables),
                    "crop_phase_y": history.crop_phase_y,
                    "crop_phase_x": history.crop_phase_x,
                }
                for _, history in selected_real
            ],
        }
    flattened = []
    for rows in generators.values():
        flattened.extend(rows["real"])
        flattened.extend(rows["fake"])
    normalized = [str(Path(path).resolve()).lower() for path in flattened]
    if len(normalized) != len(set(normalized)):
        raise RuntimeError("Codec confirmation manifest has duplicates")
    if set(normalized) & excluded:
        raise RuntimeError("Codec confirmation overlaps prior test paths")
    return {
        "protocol_sha256": sha256(protocol_path),
        "generators": generators,
    }


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def generator_metrics(
    scores: pd.DataFrame, generators: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    output: dict[str, dict[str, dict[str, float]]] = {}
    for condition in CONDITIONS:
        output[condition] = {}
        condition_rows = scores[scores["condition"] == condition]
        for generator in generators:
            rows = condition_rows[
                condition_rows["generator"] == generator
            ]
            real = rows[rows["label"] == "real"]
            fake = rows[rows["label"] == "fake"]
            output[condition][generator] = {
                score: auc(
                    real[score].to_numpy(), fake[score].to_numpy()
                )
                for score in SCORES
            }
    return output


def macro_metrics(
    metrics: dict[str, dict[str, dict[str, float]]],
    generators: list[str],
) -> dict[str, dict[str, float]]:
    return {
        condition: {
            score: float(
                np.mean(
                    [
                        metrics[condition][generator][score]
                        for generator in generators
                    ]
                )
            )
            for score in SCORES
        }
        for condition in CONDITIONS
    }


def paired_bootstrap(
    scores: pd.DataFrame,
    generators: list[str],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    indexed: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    for generator in generators:
        indexed[generator] = {}
        for label in ("real", "fake"):
            indexed[generator][label] = {}
            paths = scores[
                (scores["generator"] == generator)
                & (scores["label"] == label)
                & (scores["condition"] == "native")
            ]["path"].tolist()
            for condition in CONDITIONS:
                rows = scores[
                    (scores["generator"] == generator)
                    & (scores["label"] == label)
                    & (scores["condition"] == condition)
                ].set_index("path")
                indexed[generator][label][condition] = rows.loc[paths]
    bootstrap = {
        condition: {
            score: np.empty(replicates, dtype=np.float64)
            for score in SCORES
        }
        for condition in CONDITIONS
    }
    delta = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        macro_rows = {
            condition: {score: [] for score in SCORES}
            for condition in CONDITIONS
        }
        for generator in generators:
            count_real = len(
                indexed[generator]["real"]["native"]
            )
            count_fake = len(
                indexed[generator]["fake"]["native"]
            )
            real_indices = rng.integers(
                0, count_real, size=count_real
            )
            fake_indices = rng.integers(
                0, count_fake, size=count_fake
            )
            for condition in CONDITIONS:
                real = indexed[generator]["real"][condition]
                fake = indexed[generator]["fake"][condition]
                for score in SCORES:
                    macro_rows[condition][score].append(
                        auc(
                            real[score].to_numpy()[real_indices],
                            fake[score].to_numpy()[fake_indices],
                        )
                    )
        for condition in CONDITIONS:
            for score in SCORES:
                bootstrap[condition][score][replicate] = float(
                    np.mean(macro_rows[condition][score])
                )
        delta[replicate] = (
            bootstrap["history_matched_q75"]["T_GM"][replicate]
            - bootstrap["native"]["T_GM"][replicate]
        )
    return {
        "replicates": replicates,
        "macro_auc_ci95": {
            condition: {
                score: np.quantile(
                    bootstrap[condition][score], (0.025, 0.975)
                ).tolist()
                for score in SCORES
            }
            for condition in CONDITIONS
        },
        "history_minus_native_T_GM_ci95": np.quantile(
            delta, (0.025, 0.975)
        ).tolist(),
    }


def leave_one_subband_out(
    details: pd.DataFrame,
    generators: list[str],
    subband_names: list[str],
) -> dict[str, float]:
    selected = details[
        details["condition"] == "history_matched_q75"
    ]
    keys = ["path", "label", "generator"]
    output: dict[str, float] = {}
    for subband in subband_names:
        pooled = (
            selected[selected["subband"] != subband]
            .groupby(keys, as_index=False)["GM_subscore"]
            .mean()
            .rename(columns={"GM_subscore": "T_GM"})
        )
        generator_aucs = []
        for generator in generators:
            rows = pooled[pooled["generator"] == generator]
            generator_aucs.append(
                auc(
                    rows[rows["label"] == "real"][
                        "T_GM"
                    ].to_numpy(),
                    rows[rows["label"] == "fake"][
                        "T_GM"
                    ].to_numpy(),
                )
            )
        output[subband] = float(np.mean(generator_aucs))
    return output


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CPG codec protocol is not locked")
    checkpoint_path = Path(
        str(protocol["parent_predictor"]["checkpoint"])
    )
    if sha256(checkpoint_path).lower() != str(
        protocol["parent_predictor"]["checkpoint_sha256"]
    ).lower():
        raise RuntimeError("V3 predictor checkpoint hash mismatch")
    resolution = int(d0["data"]["input_resolution"])
    manifest = build_manifest(protocol, args.protocol, resolution)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    split_path = Path(str(protocol["data"]["split_manifest"]))
    split_manifest = json.loads(
        split_path.read_text(encoding="utf-8")
    )
    reference_paths = [
        Path(path)
        for path in split_manifest[
            str(protocol["data"]["reference_split"])
        ][: int(protocol["data"]["reference_count"])]
    ]
    calibration_paths = [
        Path(path)
        for path in split_manifest[
            str(protocol["data"]["calibration_split"])
        ][: int(protocol["data"]["calibration_count"])]
    ]
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(checkpoint_path, device)

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print("Fitting native CPG reference...", flush=True)
    white_native = extract_gain_features(
        reference_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    calibration_native = extract_gain_features(
        calibration_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    print("Fitting common-Q75 CPG reference...", flush=True)
    white_q75 = extract_gain_features(
        reference_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        luma_loader=q75_loader,
    )
    calibration_q75 = extract_gain_features(
        calibration_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        luma_loader=q75_loader,
    )
    mad_floor = float(protocol["features"]["mad_floor"])
    references = {}
    reference_audits = {}
    calibration_scores = {}
    arrays: dict[str, np.ndarray] = {}
    for geometry, white, calibration in (
        ("native", white_native, calibration_native),
        ("q75", white_q75, calibration_q75),
    ):
        for name, count in (("GM", 1), ("GMN", 2)):
            prefix = f"{geometry}_{name}"
            reference, audit = fit_crw_reference(
                white.gains, count, mad_floor
            )
            references[prefix] = reference
            reference_audits[prefix] = audit
            arrays.update(reference_to_arrays(prefix, reference))
            calibration_score, _ = score_crw(
                calibration.gains, reference
            )
            calibration_scores[prefix] = np.sort(calibration_score)
            arrays[f"{prefix}_calibration"] = np.sort(
                calibration_score
            )
    np.savez_compressed(args.output / "references.npz", **arrays)

    history_by_fake: dict[str, JPEGHistory] = {}
    for generator_rows in manifest["generators"].values():
        for real_path, fake_path in zip(
            generator_rows["real"], generator_rows["fake"], strict=True
        ):
            history_by_fake[str(Path(fake_path).resolve()).lower()] = (
                jpeg_history(Path(real_path), resolution)
            )

    def matched_loader(path: Path, size: int) -> np.ndarray:
        history = history_by_fake.get(
            str(path.resolve()).lower()
        )
        return matched_history_jpeg_luma(
            path, size, history, 75, 2
        )

    loaders = {
        "native": None,
        "symmetric_q75": q75_loader,
        "history_matched_q75": matched_loader,
    }
    score_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        geometry = "native" if condition == "native" else "q75"
        for generator, generator_rows in manifest[
            "generators"
        ].items():
            for label in ("real", "fake"):
                paths = [
                    Path(path) for path in generator_rows[label]
                ]
                print(
                    f"Scoring {condition} {generator} {label}: "
                    f"{len(paths)}",
                    flush=True,
                )
                batch = extract_gain_features(
                    paths,
                    model,
                    checkpoint,
                    device,
                    wavelet_config,
                    border,
                    luma_loader=loaders[condition],
                )
                image_scores = {}
                subband_scores = {}
                for name in ("GM", "GMN"):
                    prefix = f"{geometry}_{name}"
                    image_scores[name], subband_scores[name] = (
                        score_crw(batch.gains, references[prefix])
                    )
                for image, path in enumerate(batch.paths):
                    row: dict[str, object] = {
                        "path": path,
                        "label": label,
                        "generator": generator,
                        "condition": condition,
                    }
                    for name in ("GM", "GMN"):
                        value = float(image_scores[name][image])
                        prefix = f"{geometry}_{name}"
                        row[f"T_{name}"] = value
                        row[f"p_{name}"] = conformal_pvalue(
                            value, calibration_scores[prefix]
                        )
                    score_rows.append(row)
                    for subband, subband_name in enumerate(
                        batch.subband_names
                    ):
                        detail_rows.append(
                            {
                                "path": path,
                                "label": label,
                                "generator": generator,
                                "condition": condition,
                                "subband": subband_name,
                                "GM_subscore": float(
                                    subband_scores["GM"][
                                        image, subband
                                    ]
                                ),
                                "GMN_subscore": float(
                                    subband_scores["GMN"][
                                        image, subband
                                    ]
                                ),
                            }
                        )

    scores = pd.DataFrame(score_rows)
    details = pd.DataFrame(detail_rows)
    all_generators = list(protocol["primary_generators"]) + list(
        protocol["secondary_generators"]
    )
    primary = list(protocol["primary_generators"])
    metrics_by_generator = generator_metrics(scores, all_generators)
    primary_macro = macro_metrics(metrics_by_generator, primary)
    bootstrap = paired_bootstrap(
        scores,
        primary,
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    loo = leave_one_subband_out(
        details, primary, list(white_native.subband_names)
    )
    loo_positive = sum(value > 0.5 for value in loo.values())
    primary_above = [
        generator
        for generator in primary
        if metrics_by_generator["history_matched_q75"][generator][
            "T_GM"
        ]
        > 0.6
    ]
    noninferiority_margin = float(
        protocol["statistics"]["noninferiority_margin_auc"]
    )
    history_ci = bootstrap["macro_auc_ci95"][
        "history_matched_q75"
    ]["T_GM"]
    delta_ci = bootstrap["history_minus_native_T_GM_ci95"]
    gate = {
        "history_matched_T_GM_macro_auc_lower_ci_above_0.5": (
            history_ci[0] > 0.5
        ),
        "at_least_two_primary_generator_T_GM_auc_above_0.6": (
            len(primary_above) >= 2
        ),
        "at_least_seven_leave_one_subband_out_macro_auc_above_0.5": (
            loo_positive >= 7
        ),
        "history_minus_native_noninferiority_lower_ci_above_minus_0.05": (
            delta_ci[0] > -noninferiority_margin
        ),
    }
    gate["codec_robustness_go"] = all(gate.values())
    empirical_fpr: dict[str, dict[str, float]] = {}
    for condition in CONDITIONS:
        empirical_fpr[condition] = {}
        for generator in all_generators:
            real = scores[
                (scores["condition"] == condition)
                & (scores["generator"] == generator)
                & (scores["label"] == "real")
            ]
            empirical_fpr[condition][generator] = float(
                np.mean(real["p_GM"] <= 0.05)
            )
    scores.to_csv(args.output / "scores.csv", index=False)
    details.to_csv(args.output / "subband_scores.csv", index=False)
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "direction_flips_used": False,
        "per_label_per_generator": int(
            protocol["data"]["per_label_per_generator"]
        ),
        "generator_metrics": metrics_by_generator,
        "primary_macro": primary_macro,
        "bootstrap": bootstrap,
        "leave_one_subband_out_history_T_GM": loo,
        "leave_one_out_above_0.5_count": loo_positive,
        "primary_generators_above_0.6": primary_above,
        "companion_real_empirical_fpr_at_0.05": empirical_fpr,
        "reference_audits": reference_audits,
        "gate": gate,
        "d1_authorized": False,
        "d1_reason": (
            "The intervention approximately matches JPEG history but "
            "does not eliminate semantic, resolution, or source confounds."
        ),
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "references_sha256": sha256(args.output / "references.npz"),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# CPG codec-history matched confirmation",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        "- Direction flips: **none**",
        (
            "- Codec robustness gate: "
            f"**{'PASS' if gate['codec_robustness_go'] else 'FAIL'}**"
        ),
        "- D1 authorized: **NO** (remaining source/semantic confounding)",
        "",
        "## Primary macro AUROC",
        "",
        "| Condition | T_GM | T_GM 95% CI | T_GMN |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        ci = bootstrap["macro_auc_ci95"][condition]["T_GM"]
        report.append(
            f"| {condition} | "
            f"{primary_macro[condition]['T_GM']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | "
            f"{primary_macro[condition]['T_GMN']:.4f} |"
        )
    report.extend(
        [
            "",
            (
                "- History-matched minus native T_GM 95% CI: "
                f"[{delta_ci[0]:.4f}, {delta_ci[1]:.4f}]"
            ),
            "",
            "## Generator T_GM AUROC",
            "",
            "| Generator | Native | Symmetric Q75 | History matched Q75 |",
            "|---|---:|---:|---:|",
        ]
    )
    for generator in all_generators:
        report.append(
            f"| {generator} | "
            f"{metrics_by_generator['native'][generator]['T_GM']:.4f} | "
            f"{metrics_by_generator['symmetric_q75'][generator]['T_GM']:.4f} | "
            f"{metrics_by_generator['history_matched_q75'][generator]['T_GM']:.4f} |"
        )
    report.extend(
        [
            "",
            "## Audits",
            "",
            (
                "- Leave-one-subband-out history-matched T_GM above "
                f"0.5: {loo_positive}/9"
            ),
            (
                "- Primary generators above 0.6 under history matching: "
                + (", ".join(primary_above) if primary_above else "none")
            ),
            "",
            "## Claim boundary",
            "",
            (
                "A pass supports robustness to this approximate JPEG-history "
                "matching intervention. It does not prove that all codec, "
                "source, resolution, or semantic confounding is removed."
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
