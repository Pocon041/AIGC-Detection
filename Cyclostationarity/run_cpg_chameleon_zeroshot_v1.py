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

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_gain_features,
    load_full_predictor,
    reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import (
    CSDPatchConfig,
    protocol_from_json,
    sha256,
)
from cyclo_pilot.data import image_files


CONDITIONS = ("native", "common_q75")
SCORES = ("GM", "GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen pooled Chameleon CPG zero-shot audit."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cpg_chameleon_zeroshot_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cpg_chameleon_zeroshot_v1"),
    )
    return parser.parse_args()


def eligible_paths(directory: Path, resolution: int) -> list[Path]:
    output: list[Path] = []
    for path in image_files(directory):
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            if width >= resolution and height >= resolution:
                output.append(path)
        except (OSError, ValueError):
            continue
    return sorted(output)


def build_manifest(
    protocol: dict[str, object], resolution: int
) -> dict[str, object]:
    data = protocol["data"]
    count = int(data["count_per_label"])
    seed = int(protocol["seed"])
    output: dict[str, object] = {
        "selection_fixed_before_scores": True,
        "resolution": resolution,
        "labels": {},
    }
    for label_index, label in enumerate(("real", "fake")):
        candidates = eligible_paths(
            Path(str(data[label])), resolution
        )
        random.Random(seed + (label_index + 1) * 1000).shuffle(
            candidates
        )
        if len(candidates) < count:
            raise RuntimeError(
                f"Only {len(candidates)} eligible {label} images"
            )
        selected = candidates[:count]
        sizes = []
        formats: dict[str, int] = {}
        for path in selected:
            with Image.open(path) as image:
                sizes.append([int(image.width), int(image.height)])
                key = str(image.format)
                formats[key] = formats.get(key, 0) + 1
        output["labels"][label] = {
            "eligible_count": len(candidates),
            "selected": [str(path) for path in selected],
            "source_sizes": sizes,
            "decoded_formats": formats,
        }
    return output


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    values = np.concatenate((real, fake))
    return float(roc_auc_score(labels, values))


def paired_bootstrap(
    scores: pd.DataFrame, replicates: int, seed: int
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
    count_real = len(indexed["native"]["real"])
    count_fake = len(indexed["native"]["fake"])
    rng = np.random.default_rng(seed)
    values = {
        condition: {
            name: np.empty(replicates, dtype=np.float64)
            for name in SCORES
        }
        for condition in CONDITIONS
    }
    delta = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_indices = rng.integers(
            0, count_real, size=count_real
        )
        fake_indices = rng.integers(
            0, count_fake, size=count_fake
        )
        for condition in CONDITIONS:
            real = indexed[condition]["real"]
            fake = indexed[condition]["fake"]
            for name in SCORES:
                values[condition][name][replicate] = auc(
                    real[f"T_{name}"].to_numpy()[real_indices],
                    fake[f"T_{name}"].to_numpy()[fake_indices],
                )
        delta[replicate] = (
            values["common_q75"]["GM"][replicate]
            - values["native"]["GM"][replicate]
        )
    return {
        "replicates": replicates,
        "auc_ci95": {
            condition: {
                f"T_{name}": np.quantile(
                    values[condition][name], (0.025, 0.975)
                ).tolist()
                for name in SCORES
            }
            for condition in CONDITIONS
        },
        "common_q75_minus_native_T_GM_ci95": np.quantile(
            delta, (0.025, 0.975)
        ).tolist(),
    }


def leave_one_subband_out(
    details: pd.DataFrame, subband_names: list[str]
) -> dict[str, float]:
    selected = details[details["condition"] == "common_q75"]
    output: dict[str, float] = {}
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
        raise RuntimeError("Chameleon zero-shot protocol is not locked")
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("metrics", "metrics_sha256"),
        ("references", "references_sha256"),
        ("checkpoint", "checkpoint_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")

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
    reference_file = np.load(Path(str(parent["references"])))
    references = {
        "native": {
            name: reference_from_arrays(
                reference_file, f"native_{name}"
            )
            for name in SCORES
        },
        "common_q75": {
            name: reference_from_arrays(
                reference_file, f"q75_{name}"
            )
            for name in SCORES
        },
    }
    calibrations = {
        "native": {
            name: np.sort(
                reference_file[f"native_{name}_calibration"]
            )
            for name in SCORES
        },
        "common_q75": {
            name: np.sort(
                reference_file[f"q75_{name}_calibration"]
            )
            for name in SCORES
        },
    }

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    loaders = {"native": None, "common_q75": q75_loader}
    score_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    subband_names: list[str] | None = None
    for condition in CONDITIONS:
        for label in ("real", "fake"):
            paths = [
                Path(path)
                for path in manifest["labels"][label]["selected"]
            ]
            print(
                f"Scoring {condition} {label}: {len(paths)}",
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
            subband_names = list(batch.subband_names)
            image_scores = {}
            subband_scores = {}
            for name in SCORES:
                image_scores[name], subband_scores[name] = score_crw(
                    batch.gains, references[condition][name]
                )
            for pair_index, path in enumerate(batch.paths):
                row: dict[str, object] = {
                    "path": path,
                    "label": label,
                    "condition": condition,
                    "pair_index": pair_index,
                }
                for name in SCORES:
                    value = float(image_scores[name][pair_index])
                    row[f"T_{name}"] = value
                    row[f"p_{name}"] = conformal_pvalue(
                        value, calibrations[condition][name]
                    )
                score_rows.append(row)
                for band_index, band_name in enumerate(
                    batch.subband_names
                ):
                    detail_rows.append(
                        {
                            "path": path,
                            "label": label,
                            "condition": condition,
                            "pair_index": pair_index,
                            "subband": band_name,
                            "GM_subscore": float(
                                subband_scores["GM"][
                                    pair_index, band_index
                                ]
                            ),
                            "GMN_subscore": float(
                                subband_scores["GMN"][
                                    pair_index, band_index
                                ]
                            ),
                        }
                    )

    scores = pd.DataFrame(score_rows)
    details = pd.DataFrame(detail_rows)
    scores.to_csv(args.output / "scores.csv", index=False)
    details.to_csv(args.output / "subband_scores.csv", index=False)
    point = {}
    empirical = {}
    for condition in CONDITIONS:
        point[condition] = {}
        empirical[condition] = {}
        for name in SCORES:
            real = scores[
                (scores["condition"] == condition)
                & (scores["label"] == "real")
            ]
            fake = scores[
                (scores["condition"] == condition)
                & (scores["label"] == "fake")
            ]
            point[condition][f"T_{name}"] = auc(
                real[f"T_{name}"].to_numpy(),
                fake[f"T_{name}"].to_numpy(),
            )
            empirical[condition][f"T_{name}"] = {
                "real_fpr_p_le_0.05": float(
                    np.mean(real[f"p_{name}"] <= 0.05)
                ),
                "fake_tpr_p_le_0.05": float(
                    np.mean(fake[f"p_{name}"] <= 0.05)
                ),
            }
    bootstrap = paired_bootstrap(
        scores,
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    primary_auc = point["common_q75"]["T_GM"]
    primary_ci = bootstrap["auc_ci95"]["common_q75"]["T_GM"]
    delta_ci = bootstrap[
        "common_q75_minus_native_T_GM_ci95"
    ]
    margin = float(
        protocol["statistics"]["noninferiority_margin_auc"]
    )
    gate = {
        "common_q75_T_GM_auc_lower_ci_above_0.5": (
            primary_ci[0] > 0.5
        ),
        "common_q75_T_GM_auc_point_above_0.6": (
            primary_auc > 0.6
        ),
        "common_q75_minus_native_noninferiority_lower_ci_above_minus_0.05": (
            delta_ci[0] > -margin
        ),
    }
    gate["pooled_zero_shot_go"] = all(gate.values())
    loo = leave_one_subband_out(details, subband_names or [])
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "count_per_label": int(protocol["data"]["count_per_label"]),
        "direction_flips_used": False,
        "source_strata_available": False,
        "pooled_auc": point,
        "bootstrap": bootstrap,
        "internal_conformal_empirical_rates": empirical,
        "leave_one_subband_out_common_q75_T_GM": loo,
        "gate": gate,
        "d1_authorized": False,
        "d1_reason": (
            "Chameleon lacks source/generator strata and has disjoint "
            "original codec signatures; this audit cannot establish "
            "universal or causal CPG generalization."
        ),
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "parent_references_sha256": sha256(
            Path(str(parent["references"]))
        ),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Chameleon pooled CPG zero-shot audit",
        "",
        f"- Primary common-Q75 T_GM AUROC: "
        f"{primary_auc:.4f} "
        f"(95% bootstrap CI {primary_ci[0]:.4f}–{primary_ci[1]:.4f})",
        f"- Native companion T_GM AUROC: "
        f"{point['native']['T_GM']:.4f}",
        f"- Common-Q75 minus native CI: "
        f"{delta_ci[0]:.4f}–{delta_ci[1]:.4f}",
        f"- Frozen gate passed: {gate['pooled_zero_shot_go']}",
        "",
        "This is a pooled external audit only. Generator/source strata "
        "are unavailable, and the original JPEG histories are disjoint, "
        "so the result cannot support a universal or causal claim.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
