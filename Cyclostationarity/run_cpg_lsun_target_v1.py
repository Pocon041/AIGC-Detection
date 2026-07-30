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
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.data import image_files


CONDITIONS = ("native", "history_matched_q75")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen LSUN-target-normal CPG independent test."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cpg_lsun_target_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cpg_lsun_target_v1"),
    )
    return parser.parse_args()


def eligible_real(
    paths: list[Path], resolution: int
) -> list[tuple[Path, JPEGHistory]]:
    output = []
    for path in paths:
        try:
            with Image.open(path) as image:
                if image.mode != "RGB":
                    continue
            output.append((path, jpeg_history(path, resolution)))
        except (OSError, ValueError):
            continue
    return output


def eligible_fake(paths: list[Path], resolution: int) -> list[Path]:
    output = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def build_manifest(
    protocol: dict[str, object], resolution: int
) -> dict[str, object]:
    data = protocol["data"]
    real = eligible_real(
        image_files(Path(str(data["test_real"]))), resolution
    )
    fake = eligible_fake(
        image_files(Path(str(data["test_fake"]))), resolution
    )
    seed = int(protocol["seed"])
    random.Random(seed + 1000).shuffle(real)
    random.Random(seed + 2000).shuffle(fake)
    count = int(data["test_count_per_label"])
    if len(real) < count or len(fake) < count:
        raise ValueError("Insufficient eligible LSUN test images")
    real = real[:count]
    fake = fake[:count]
    return {
        "real": [str(path) for path, _ in real],
        "fake": [str(path) for path in fake],
        "paired_real_history": [
            {
                "digest": history.digest,
                "subsampling": history.subsampling,
                "qtable_count": len(history.qtables),
                "crop_phase_y": history.crop_phase_y,
                "crop_phase_x": history.crop_phase_x,
            }
            for _, history in real
        ],
    }


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def paired_bootstrap(
    scores: pd.DataFrame,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    indexed = {
        condition: {
            label: scores[
                (scores["condition"] == condition)
                & (scores["label"] == label)
            ]
            .sort_values("pair_index")
            .reset_index(drop=True)
            for label in ("real", "fake")
        }
        for condition in CONDITIONS
    }
    rng = np.random.default_rng(seed)
    values = {
        condition: {
            score: np.empty(replicates, dtype=np.float64)
            for score in ("T_GM", "T_GMN")
        }
        for condition in CONDITIONS
    }
    delta = np.empty(replicates, dtype=np.float64)
    count = len(indexed["native"]["real"])
    for replicate in range(replicates):
        real_indices = rng.integers(0, count, size=count)
        fake_indices = rng.integers(0, count, size=count)
        for condition in CONDITIONS:
            real = indexed[condition]["real"]
            fake = indexed[condition]["fake"]
            for score in ("T_GM", "T_GMN"):
                values[condition][score][replicate] = auc(
                    real[score].to_numpy()[real_indices],
                    fake[score].to_numpy()[fake_indices],
                )
        delta[replicate] = (
            values["history_matched_q75"]["T_GM"][replicate]
            - values["native"]["T_GM"][replicate]
        )
    return {
        "replicates": replicates,
        "auc_ci95": {
            condition: {
                score: np.quantile(
                    values[condition][score], (0.025, 0.975)
                ).tolist()
                for score in ("T_GM", "T_GMN")
            }
            for condition in CONDITIONS
        },
        "history_minus_native_T_GM_ci95": np.quantile(
            delta, (0.025, 0.975)
        ).tolist(),
    }


def leave_one_subband_out(
    details: pd.DataFrame, subband_names: list[str]
) -> dict[str, float]:
    selected = details[
        details["condition"] == "history_matched_q75"
    ]
    output = {}
    for subband in subband_names:
        pooled = (
            selected[selected["subband"] != subband]
            .groupby(["pair_index", "label"], as_index=False)[
                "GM_subscore"
            ]
            .mean()
        )
        output[subband] = auc(
            pooled[pooled["label"] == "real"][
                "GM_subscore"
            ].to_numpy(),
            pooled[pooled["label"] == "fake"][
                "GM_subscore"
            ].to_numpy(),
        )
    return output


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("LSUN CPG protocol is not locked")
    parent = protocol["parent_predictor"]
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("metrics", "metrics_sha256"),
        ("split_manifest", "split_manifest_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent mismatch: {path}")
    parent_metrics = json.loads(
        Path(str(parent["metrics"])).read_text(encoding="utf-8")
    )
    if not all(parent_metrics["scale_stage"]["gate"].values()):
        raise RuntimeError("LSUN real-only V3 gate did not pass")

    split_manifest = json.loads(
        Path(str(parent["split_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    data = protocol["data"]
    reference_paths = [
        Path(path)
        for path in split_manifest[str(data["reference_split"])][
            : int(data["reference_count"])
        ]
    ]
    calibration_paths = [
        Path(path)
        for path in split_manifest[str(data["calibration_split"])][
            : int(data["calibration_count"])
        ]
    ]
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
        Path(str(parent["checkpoint"])), device
    )

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print("Fitting LSUN native white/calibration geometry...", flush=True)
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
    print("Fitting LSUN common-Q75 white/calibration geometry...", flush=True)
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
    references = {}
    calibration_scores = {}
    reference_audits = {}
    arrays: dict[str, np.ndarray] = {}
    for geometry, white, calibration in (
        ("native", white_native, calibration_native),
        ("q75", white_q75, calibration_q75),
    ):
        for name, count in (("GM", 1), ("GMN", 2)):
            prefix = f"{geometry}_{name}"
            reference, audit = fit_crw_reference(
                white.gains,
                count,
                float(protocol["features"]["mad_floor"]),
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

    histories = {
        str(Path(fake_path).resolve()).lower(): jpeg_history(
            Path(real_path), resolution
        )
        for real_path, fake_path in zip(
            manifest["real"], manifest["fake"], strict=True
        )
    }

    def matched_loader(path: Path, size: int) -> np.ndarray:
        history = histories.get(str(path.resolve()).lower())
        return matched_history_jpeg_luma(
            path, size, history, 75, 2
        )

    loaders = {
        "native": None,
        "history_matched_q75": matched_loader,
    }
    score_rows = []
    detail_rows = []
    for condition in CONDITIONS:
        geometry = "native" if condition == "native" else "q75"
        for label in ("real", "fake"):
            paths = [Path(path) for path in manifest[label]]
            print(
                f"Scoring LSUN test {condition} {label}: {len(paths)}",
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
            scores = {}
            subscores = {}
            for name in ("GM", "GMN"):
                prefix = f"{geometry}_{name}"
                scores[name], subscores[name] = score_crw(
                    batch.gains, references[prefix]
                )
            for index, path in enumerate(batch.paths):
                row = {
                    "path": path,
                    "pair_index": index,
                    "label": label,
                    "condition": condition,
                }
                for name in ("GM", "GMN"):
                    value = float(scores[name][index])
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
                            "pair_index": index,
                            "label": label,
                            "condition": condition,
                            "subband": subband_name,
                            "GM_subscore": float(
                                subscores["GM"][index, subband]
                            ),
                            "GMN_subscore": float(
                                subscores["GMN"][index, subband]
                            ),
                        }
                    )
    score_frame = pd.DataFrame(score_rows)
    detail_frame = pd.DataFrame(detail_rows)
    condition_metrics = {}
    for condition in CONDITIONS:
        rows = score_frame[score_frame["condition"] == condition]
        real = rows[rows["label"] == "real"]
        fake = rows[rows["label"] == "fake"]
        condition_metrics[condition] = {
            score: auc(
                real[score].to_numpy(), fake[score].to_numpy()
            )
            for score in ("T_GM", "T_GMN")
        }
    bootstrap = paired_bootstrap(
        score_frame,
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    loo = leave_one_subband_out(
        detail_frame, list(white_native.subband_names)
    )
    loo_positive = sum(value > 0.5 for value in loo.values())
    delta = (
        condition_metrics["history_matched_q75"]["T_GM"]
        - condition_metrics["native"]["T_GM"]
    )
    delta_ci = bootstrap["history_minus_native_T_GM_ci95"]
    history_ci = bootstrap["auc_ci95"]["history_matched_q75"][
        "T_GM"
    ]
    margin = float(protocol["statistics"]["noninferiority_margin_auc"])
    gate = {
        "history_matched_T_GM_auc_lower_ci_above_0.5": (
            history_ci[0] > 0.5
        ),
        "history_matched_T_GM_auc_point_above_0.6": (
            condition_metrics["history_matched_q75"]["T_GM"] > 0.6
        ),
        "at_least_seven_leave_one_subband_out_T_GM_auc_above_0.5": (
            loo_positive
            >= int(
                protocol["go"][
                    "leave_one_subband_out_T_GM_auc_above_0.5_required"
                ]
            )
        ),
        "history_minus_native_noninferiority_lower_ci_above_minus_0.05": (
            delta_ci[0] > -margin
        ),
    }
    gate["target_normal_cpg_go"] = all(gate.values())
    fpr_tpr = {}
    for condition in CONDITIONS:
        rows = score_frame[score_frame["condition"] == condition]
        fpr_tpr[condition] = {
            "real_fpr_at_0.05": float(
                np.mean(
                    rows[rows["label"] == "real"]["p_GM"] <= 0.05
                )
            ),
            "fake_tpr_at_0.05": float(
                np.mean(
                    rows[rows["label"] == "fake"]["p_GM"] <= 0.05
                )
            ),
        }
    score_frame.to_csv(args.output / "scores.csv", index=False)
    detail_frame.to_csv(args.output / "subband_scores.csv", index=False)
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "fake_training_images_read": 0,
        "test_real_count": len(manifest["real"]),
        "test_fake_count": len(manifest["fake"]),
        "direction_flips_used": False,
        "condition_metrics": condition_metrics,
        "bootstrap": bootstrap,
        "history_minus_native_T_GM_auc": delta,
        "leave_one_subband_out_history_T_GM": loo,
        "leave_one_out_above_0.5_count": loo_positive,
        "test_conformal": fpr_tpr,
        "reference_audits": reference_audits,
        "gate": gate,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "references_sha256": sha256(args.output / "references.npz"),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# LSUN-target-normal CPG independent test",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        "- Fake training images read: **0**",
        "- Direction flips: **none**",
        (
            "- Target-normal CPG gate: "
            f"**{'PASS' if gate['target_normal_cpg_go'] else 'FAIL'}**"
        ),
        "",
        "## Independent test AUROC",
        "",
        "| Condition | T_GM | T_GM 95% CI | T_GMN |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        ci = bootstrap["auc_ci95"][condition]["T_GM"]
        report.append(
            f"| {condition} | "
            f"{condition_metrics[condition]['T_GM']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | "
            f"{condition_metrics[condition]['T_GMN']:.4f} |"
        )
    report.extend(
        [
            "",
            (
                "- History-matched minus native T_GM: "
                f"{delta:.4f}, 95% CI "
                f"[{delta_ci[0]:.4f}, {delta_ci[1]:.4f}]"
            ),
            (
                "- Leave-one-subband-out history T_GM above 0.5: "
                f"{loo_positive}/9"
            ),
            "",
            "## Claim boundary",
            "",
            (
                "A pass supports the CPG principle after target-normal "
                "LSUN adaptation. It remains distinct from zero-shot "
                "universal detection, which failed in the preceding "
                "external experiment."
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
