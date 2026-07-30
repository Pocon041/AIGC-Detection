from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_gain_features,
    fit_crw_reference,
    load_full_predictor,
    reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    protocol_from_json,
    sha256,
)
from cyclo_pilot.data import image_files


CONDITIONS = ("jpgpng", "jpgjpg")
SCORES = ("T_GM", "T_GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen external LSUN-bedroom/ADM CPG validation."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cpg_external_lsun_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cpg_external_lsun_v1"),
    )
    return parser.parse_args()


def by_stem(directory: Path) -> dict[str, Path]:
    paths = image_files(directory)
    output = {path.stem: path for path in paths}
    if len(output) != len(paths):
        raise RuntimeError(f"Duplicate filename stems in {directory}")
    return output


def frozen_manifest(
    protocol: dict[str, object],
) -> dict[str, object]:
    data = protocol["data"]
    count = int(data["count_per_label"])
    maps = {
        "jpgpng_real": by_stem(Path(str(data["jpgpng_real"]))),
        "jpgpng_fake": by_stem(Path(str(data["jpgpng_fake"]))),
        "jpgjpg_real": by_stem(Path(str(data["jpgjpg_real"]))),
        "jpgjpg_fake": by_stem(Path(str(data["jpgjpg_fake"]))),
    }
    real_stems = sorted(
        set(maps["jpgpng_real"]) & set(maps["jpgjpg_real"])
    )
    fake_stems = sorted(
        set(maps["jpgpng_fake"]) & set(maps["jpgjpg_fake"])
    )
    if len(real_stems) != count or len(fake_stems) != count:
        raise RuntimeError(
            f"Expected {count}/{count} paired identities, found "
            f"{len(real_stems)}/{len(fake_stems)}"
        )
    real_mae = []
    resolution = int(data["resolution"])
    for stem in real_stems:
        left = load_luma_center_crop(
            maps["jpgpng_real"][stem], resolution
        )
        right = load_luma_center_crop(
            maps["jpgjpg_real"][stem], resolution
        )
        real_mae.append(float(np.mean(np.abs(left - right))))
    maximum_real_mae = max(real_mae)
    if maximum_real_mae != float(
        data["required_real_pixel_mae_across_conditions"]
    ):
        raise RuntimeError(
            "Real codec-condition copies are not pixel-identical"
        )
    output: dict[str, object] = {
        "real_stems": real_stems,
        "fake_stems": fake_stems,
        "maximum_real_luma_mae": maximum_real_mae,
        "conditions": {},
    }
    for condition in CONDITIONS:
        output["conditions"][condition] = {
            "real": [
                str(maps[f"{condition}_real"][stem])
                for stem in real_stems
            ],
            "fake": [
                str(maps[f"{condition}_fake"][stem])
                for stem in fake_stems
            ],
        }
    shuffled = list(range(count))
    random.Random(int(protocol["seed"]) + 50000).shuffle(shuffled)
    calibration_count = int(
        protocol["external_recalibration"]["real_calibration_count"]
    )
    output["external_real_calibration_indices"] = shuffled[
        :calibration_count
    ]
    output["external_real_test_indices"] = shuffled[
        calibration_count:
    ]
    return output


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def bootstrap_auc(
    real: np.ndarray,
    fake: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sampled_real = real[
            rng.integers(0, len(real), size=len(real))
        ]
        sampled_fake = fake[
            rng.integers(0, len(fake), size=len(fake))
        ]
        values[replicate] = auc(sampled_real, sampled_fake)
    return np.quantile(values, (0.025, 0.975)).tolist()


def paired_codec_bootstrap(
    real: np.ndarray,
    fake_png: np.ndarray,
    fake_jpg: np.ndarray,
    replicates: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    delta = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_indices = rng.integers(
            0, len(real), size=len(real)
        )
        fake_indices = rng.integers(
            0, len(fake_png), size=len(fake_png)
        )
        sampled_real = real[real_indices]
        delta[replicate] = auc(
            sampled_real, fake_jpg[fake_indices]
        ) - auc(sampled_real, fake_png[fake_indices])
    return np.quantile(delta, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("External CPG protocol is not locked")
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("metrics", "metrics_sha256"),
        ("references", "references_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    parent_protocol = protocol_from_json(Path(str(parent["protocol"])))
    checkpoint_path = Path(
        str(parent_protocol["parent_predictor"]["checkpoint"])
    )
    expected_checkpoint_hash = str(
        parent_protocol["parent_predictor"]["checkpoint_sha256"]
    )
    if sha256(checkpoint_path).lower() != expected_checkpoint_hash.lower():
        raise RuntimeError("V3 predictor checkpoint hash mismatch")

    manifest = frozen_manifest(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    resolution = int(protocol["data"]["resolution"])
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

    reference_file = np.load(Path(str(parent["references"])))
    internal_references = {
        name: reference_from_arrays(
            reference_file, f"native_{name}"
        )
        for name in ("GM", "GMN")
    }
    internal_calibration = {
        name: np.sort(
            reference_file[f"native_{name}_calibration"]
        )
        for name in ("GM", "GMN")
    }

    real_paths = [
        Path(path)
        for path in manifest["conditions"]["jpgpng"]["real"]
    ]
    fake_paths = {
        condition: [
            Path(path)
            for path in manifest["conditions"][condition]["fake"]
        ]
        for condition in CONDITIONS
    }
    print("Extracting external LSUN real features...", flush=True)
    real_features = extract_gain_features(
        real_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    fake_features = {}
    for condition in CONDITIONS:
        print(f"Extracting external ADM {condition} features...", flush=True)
        fake_features[condition] = extract_gain_features(
            fake_paths[condition],
            model,
            checkpoint,
            device,
            wavelet_config,
            border,
        )

    zero_shot_scores: dict[str, dict[str, np.ndarray]] = {}
    for name in ("GM", "GMN"):
        real_score, _ = score_crw(
            real_features.gains, internal_references[name]
        )
        zero_shot_scores.setdefault("real", {})[name] = real_score
        for condition in CONDITIONS:
            fake_score, _ = score_crw(
                fake_features[condition].gains,
                internal_references[name],
            )
            zero_shot_scores.setdefault(condition, {})[
                name
            ] = fake_score

    calibration_indices = np.asarray(
        manifest["external_real_calibration_indices"],
        dtype=np.int64,
    )
    test_indices = np.asarray(
        manifest["external_real_test_indices"], dtype=np.int64
    )
    adapted_references = {}
    adapted_scores: dict[str, dict[str, np.ndarray]] = {}
    adaptation_audits = {}
    for name, count in (("GM", 1), ("GMN", 2)):
        adapted_reference, audit = fit_crw_reference(
            real_features.gains[calibration_indices],
            count,
            float(parent_protocol["features"]["mad_floor"]),
        )
        adapted_references[name] = adapted_reference
        adaptation_audits[name] = audit
        real_adapted, _ = score_crw(
            real_features.gains[test_indices], adapted_reference
        )
        adapted_scores.setdefault("real", {})[name] = real_adapted
        for condition in CONDITIONS:
            fake_adapted, _ = score_crw(
                fake_features[condition].gains,
                adapted_reference,
            )
            adapted_scores.setdefault(condition, {})[
                name
            ] = fake_adapted

    replicates = int(protocol["statistics"]["bootstrap_replicates"])
    zero_shot_metrics: dict[str, dict[str, object]] = {}
    adapted_metrics: dict[str, dict[str, object]] = {}
    for condition in CONDITIONS:
        zero_shot_metrics[condition] = {}
        adapted_metrics[condition] = {}
        for name in ("GM", "GMN"):
            real_zero = zero_shot_scores["real"][name]
            fake_zero = zero_shot_scores[condition][name]
            real_adapted = adapted_scores["real"][name]
            fake_adapted = adapted_scores[condition][name]
            zero_shot_metrics[condition][f"T_{name}"] = {
                "auc": auc(real_zero, fake_zero),
                "ci95": bootstrap_auc(
                    real_zero,
                    fake_zero,
                    replicates,
                    int(protocol["seed"])
                    + (1000 if name == "GM" else 2000)
                    + (0 if condition == "jpgpng" else 100),
                ),
            }
            adapted_metrics[condition][f"T_{name}"] = {
                "auc": auc(real_adapted, fake_adapted),
                "ci95": bootstrap_auc(
                    real_adapted,
                    fake_adapted,
                    replicates,
                    int(protocol["seed"])
                    + (3000 if name == "GM" else 4000)
                    + (0 if condition == "jpgpng" else 100),
                ),
            }
    codec_delta_ci = paired_codec_bootstrap(
        zero_shot_scores["real"]["GM"],
        zero_shot_scores["jpgpng"]["GM"],
        zero_shot_scores["jpgjpg"]["GM"],
        replicates,
        int(protocol["seed"]) + 90000,
    )
    codec_delta = (
        zero_shot_metrics["jpgjpg"]["T_GM"]["auc"]
        - zero_shot_metrics["jpgpng"]["T_GM"]["auc"]
    )

    internal_conformal = {
        "external_real_fpr": {},
        "fake_tpr": {},
    }
    external_recalibration = {
        "external_test_real_fpr": {},
        "fake_tpr": {},
    }
    for name in ("GM", "GMN"):
        real_score = zero_shot_scores["real"][name]
        internal_conformal["external_real_fpr"][name] = float(
            np.mean(
                [
                    conformal_pvalue(
                        value, internal_calibration[name]
                    )
                    <= 0.05
                    for value in real_score
                ]
            )
        )
        external_calibration_scores = np.sort(
            real_score[calibration_indices]
        )
        external_recalibration["external_test_real_fpr"][
            name
        ] = float(
            np.mean(
                [
                    conformal_pvalue(
                        value, external_calibration_scores
                    )
                    <= 0.05
                    for value in real_score[test_indices]
                ]
            )
        )
        internal_conformal["fake_tpr"][name] = {}
        external_recalibration["fake_tpr"][name] = {}
        for condition in CONDITIONS:
            fake_score = zero_shot_scores[condition][name]
            internal_conformal["fake_tpr"][name][condition] = float(
                np.mean(
                    [
                        conformal_pvalue(
                            value, internal_calibration[name]
                        )
                        <= 0.05
                        for value in fake_score
                    ]
                )
            )
            external_recalibration["fake_tpr"][name][
                condition
            ] = float(
                np.mean(
                    [
                        conformal_pvalue(
                            value, external_calibration_scores
                        )
                        <= 0.05
                        for value in fake_score
                    ]
                )
            )

    margin = float(protocol["statistics"]["noninferiority_margin_auc"])
    primary_zero = zero_shot_metrics["jpgjpg"]["T_GM"]
    primary_adapted = adapted_metrics["jpgjpg"]["T_GM"]
    gate = {
        "zero_shot_jpgjpg_T_GM_auc_lower_ci_above_0.5": (
            primary_zero["ci95"][0] > 0.5
        ),
        "zero_shot_jpgjpg_T_GM_auc_point_above_0.6": (
            primary_zero["auc"] > 0.6
        ),
        "jpgjpg_minus_jpgpng_noninferiority_lower_ci_above_minus_0.05": (
            codec_delta_ci[0] > -margin
        ),
        "target_normal_jpgjpg_T_GM_auc_lower_ci_above_0.5": (
            primary_adapted["ci95"][0] > 0.5
        ),
    }
    gate["external_validation_go"] = all(gate.values())

    score_rows = []
    for index, path in enumerate(real_features.paths):
        for condition in CONDITIONS:
            score_rows.append(
                {
                    "path": path,
                    "stem": Path(path).stem,
                    "label": "real",
                    "condition": condition,
                    "T_GM": float(
                        zero_shot_scores["real"]["GM"][index]
                    ),
                    "T_GMN": float(
                        zero_shot_scores["real"]["GMN"][index]
                    ),
                    "external_role": (
                        "calibration"
                        if index in set(calibration_indices.tolist())
                        else "test"
                    ),
                }
            )
    for condition in CONDITIONS:
        for index, path in enumerate(fake_features[condition].paths):
            score_rows.append(
                {
                    "path": path,
                    "stem": Path(path).stem,
                    "label": "fake",
                    "condition": condition,
                    "T_GM": float(
                        zero_shot_scores[condition]["GM"][index]
                    ),
                    "T_GMN": float(
                        zero_shot_scores[condition]["GMN"][index]
                    ),
                    "external_role": "test",
                }
            )
    pd.DataFrame(score_rows).to_csv(
        args.output / "zero_shot_scores.csv", index=False
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "external_domain": "LSUN-bedroom",
        "external_generator": "ADM",
        "real_count": len(real_features.paths),
        "fake_count_per_condition": len(
            fake_features["jpgpng"].paths
        ),
        "direction_flips_used": False,
        "maximum_real_luma_mae_across_conditions": manifest[
            "maximum_real_luma_mae"
        ],
        "zero_shot": zero_shot_metrics,
        "target_normal_geometry": adapted_metrics,
        "paired_codec_delta": {
            "jpgjpg_minus_jpgpng_T_GM_auc": codec_delta,
            "ci95": codec_delta_ci,
        },
        "internal_conformal_on_external": internal_conformal,
        "external_threshold_recalibration": external_recalibration,
        "adaptation_reference_audits": adaptation_audits,
        "gate": gate,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# External LSUN-bedroom / ADM CPG validation",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        "- Direction flips: **none**",
        (
            "- External validation gate: "
            f"**{'PASS' if gate['external_validation_go'] else 'FAIL'}**"
        ),
        "",
        "## Zero-shot internal geometry",
        "",
        "| Condition | T_GM AUROC | 95% CI | T_GMN AUROC |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        gm = zero_shot_metrics[condition]["T_GM"]
        gmn = zero_shot_metrics[condition]["T_GMN"]
        report.append(
            f"| {condition} | {gm['auc']:.4f} | "
            f"[{gm['ci95'][0]:.4f}, {gm['ci95'][1]:.4f}] | "
            f"{gmn['auc']:.4f} |"
        )
    report.extend(
        [
            "",
            (
                "- Paired jpgjpg-minus-jpgpng T_GM AUROC: "
                f"{codec_delta:.4f}, 95% CI "
                f"[{codec_delta_ci[0]:.4f}, {codec_delta_ci[1]:.4f}]"
            ),
            "",
            "## Target-normal geometry adaptation",
            "",
            "| Condition | T_GM AUROC | 95% CI |",
            "|---|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        gm = adapted_metrics[condition]["T_GM"]
        report.append(
            f"| {condition} | {gm['auc']:.4f} | "
            f"[{gm['ci95'][0]:.4f}, {gm['ci95'][1]:.4f}] |"
        )
    report.extend(
        [
            "",
            "## Threshold audit",
            "",
            (
                "- Internal calibration external-real FPR at 0.05 "
                f"(T_GM): "
                f"{internal_conformal['external_real_fpr']['GM']:.2%}"
            ),
            (
                "- External recalibration test-real FPR at 0.05 "
                f"(T_GM): "
                f"{external_recalibration['external_test_real_fpr']['GM']:.2%}"
            ),
            (
                "- External recalibration fake TPR, jpgjpg "
                f"(T_GM): "
                f"{external_recalibration['fake_tpr']['GM']['jpgjpg']:.2%}"
            ),
            "",
            "## Claim boundary",
            "",
            (
                "A pass supports transfer to this external "
                "LSUN-bedroom/ADM subset and robustness to its paired "
                "PNG-to-JPEG fake intervention. It does not establish "
                "universal real-world generalization."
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
