from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.pivot import (
    PIVOT_FEATURE_NAMES,
    PivotFeatureBatch,
    extract_pivot_features,
    fit_pivot_reference,
    reference_from_arrays,
    reference_to_arrays,
    score_pivot,
    worst_source_quantile,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CRPT D1 multi-source real-only gate."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--real-manifest",
        type=Path,
        default=Path(
            "outputs/crpt_d1_real_gate/real_manifest.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d1_real_gate"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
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


def record_paths(rows: list[dict[str, object]]) -> list[Path]:
    output: list[Path] = []
    for row in rows:
        path = Path(str(row["path"]))
        if sha256(path).lower() != str(row["sha256"]).lower():
            raise RuntimeError(f"Selected COCO real changed: {path}")
        output.append(path)
    return output


def extract_group(
    source: str,
    role: str,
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

    print(
        f"Extracting {role}/{source}: {len(paths)} real images...",
        flush=True,
    )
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
            f"{role}/{source} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def scored_frame(
    batch: PivotFeatureBatch,
    source: str,
    role: str,
    d1_reference: object,
    e0_reference: object,
) -> pd.DataFrame:
    d1_score, d1_components = score_pivot(
        batch.features, d1_reference
    )
    e0_score, _ = score_pivot(batch.features, e0_reference)
    frame = pd.DataFrame(
        {
            "path": batch.paths,
            "source": source,
            "role": role,
            "T_CRPT_D1": d1_score,
            "T_CRPT_E0": e0_score,
        }
    )
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        frame[f"feature_{name}"] = batch.features[:, index]
        frame[f"component_D1_{name}"] = d1_components[:, index]
    return frame


def score_summary(
    values: np.ndarray, threshold: float
) -> dict[str, float | int]:
    scores = np.asarray(values, dtype=np.float64)
    return {
        "count": len(scores),
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "q90": float(np.quantile(scores, 0.90)),
        "q95_higher": float(
            np.quantile(scores, 0.95, method="higher")
        ),
        "maximum": float(np.max(scores)),
        "fixed_threshold_fpr": float(np.mean(scores > threshold)),
    }


def write_report(metrics: dict[str, object], output: Path) -> None:
    threshold = metrics["fixed_threshold"]
    heldout = metrics["heldout_real"]
    lines = [
        "# CRPT D1 multi-source real-only gate",
        "",
        f"- Verdict: **{metrics['gate']['verdict']}**",
        f"- Fake images read: **{metrics['fake_images_read']}**",
        f"- Fixed D1 threshold: `{threshold['value']:.8g}`",
        (
            "- Source calibration thresholds: "
            + ", ".join(
                f"{name}={value:.8g}"
                for name, value in threshold[
                    "source_thresholds"
                ].items()
            )
        ),
        "",
        "## Held-out real FPR",
        "",
    ]
    for source, values in heldout["by_source"].items():
        lines.append(
            f"- {source}: n={values['count']}, "
            f"D1 FPR={values['fixed_threshold_fpr']:.3%}, "
            f"E0 FPR={heldout['e0_by_source'][source]['fixed_threshold_fpr']:.3%}"
        )
    lines.extend(
        [
            (
                "- Overall D1 FPR: "
                f"{heldout['overall']['fixed_threshold_fpr']:.3%}"
            ),
            "",
            (
                "The D1 reference adds COCO-train real only. The "
                "predictor, five CRPT features, equal weights, clipping, "
                "and Q75 preprocessing are unchanged."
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
        raise RuntimeError("CRPT D1 protocol is not locked")
    verify_parents(protocol)
    real_manifest = json.loads(
        args.real_manifest.read_text(encoding="utf-8")
    )
    if real_manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("D1 real manifest and protocol differ")
    if not real_manifest["real_images_only"]:
        raise RuntimeError("D1 real manifest is not real-only")
    if int(real_manifest["fake_images_read"]) != 0:
        raise RuntimeError("D1 real manifest reports fake image access")
    args.output.mkdir(parents=True, exist_ok=True)

    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    imagenet = json.loads(
        Path(str(parent["imagenet_split"])).read_text(encoding="utf-8")
    )
    lsun = json.loads(
        Path(str(parent["lsun_split"])).read_text(encoding="utf-8")
    )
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

    paths = {
        "reference_fit": {
            "imagenet": [Path(path) for path in imagenet["white"][:128]],
            "lsun": [Path(path) for path in lsun["white"][:128]],
            "coco_train": record_paths(
                real_manifest["reference_fit"]
            ),
        },
        "threshold_calibration": {
            "imagenet": [
                Path(path) for path in imagenet["calibration"][:128]
            ],
            "lsun": [
                Path(path) for path in lsun["calibration"][:128]
            ],
            "coco_train": record_paths(
                real_manifest["threshold_calibration"]
            ),
        },
        "heldout_gate": {
            "imagenet": [
                Path(path) for path in imagenet["test_real"][:128]
            ],
            "lsun": [
                Path(path) for path in lsun["pred_validation"][:64]
            ],
            "coco_train": record_paths(
                real_manifest["heldout_gate"]
            ),
        },
    }
    batches: dict[str, dict[str, PivotFeatureBatch]] = {}
    for role, groups in paths.items():
        batches[role] = {
            source: extract_group(
                source,
                role,
                source_paths,
                model,
                checkpoint,
                device,
                wavelet_config,
                protocol,
            )
            for source, source_paths in groups.items()
        }

    fit_features = np.concatenate(
        [
            batches["reference_fit"][source].features
            for source in ("imagenet", "lsun", "coco_train")
        ],
        axis=0,
    )
    pivot = protocol["pivot"]
    d1_reference, reference_audit = fit_pivot_reference(
        fit_features,
        mad_floor=float(pivot["mad_floor"]),
        squared_cap=float(pivot["winsorized_squared_cap"]),
    )
    with np.load(Path(str(parent["e0_reference"]))) as source:
        e0_reference = reference_from_arrays(source)
    reference_path = args.output / "reference.npz"
    np.savez_compressed(
        reference_path, **reference_to_arrays(d1_reference)
    )

    calibration_scores: dict[str, np.ndarray] = {}
    frames: list[pd.DataFrame] = []
    for source in ("imagenet", "lsun", "coco_train"):
        batch = batches["threshold_calibration"][source]
        d1_scores, _ = score_pivot(batch.features, d1_reference)
        calibration_scores[source] = d1_scores
        frames.append(
            scored_frame(
                batch,
                source,
                "threshold_calibration",
                d1_reference,
                e0_reference,
            )
        )
    threshold, source_thresholds = worst_source_quantile(
        calibration_scores, 1.0 - float(pivot["alpha"])
    )
    e0_frozen = json.loads(
        Path(str(parent["e0_frozen_reference"])).read_text(
            encoding="utf-8"
        )
    )
    e0_threshold = float(e0_frozen["fixed_threshold"])

    heldout_frames: dict[str, pd.DataFrame] = {}
    for source in ("imagenet", "lsun", "coco_train"):
        batch = batches["heldout_gate"][source]
        frame = scored_frame(
            batch,
            source,
            "heldout_gate",
            d1_reference,
            e0_reference,
        )
        heldout_frames[source] = frame
        frames.append(frame)
    for source in ("imagenet", "lsun", "coco_train"):
        frames.append(
            scored_frame(
                batches["reference_fit"][source],
                source,
                "reference_fit",
                d1_reference,
                e0_reference,
            )
        )
    score_frame = pd.concat(frames, ignore_index=True)
    score_path = args.output / "real_features_scores.csv"
    score_frame.to_csv(score_path, index=False)

    heldout_by_source = {
        source: score_summary(
            frame["T_CRPT_D1"].to_numpy(dtype=np.float64),
            threshold,
        )
        for source, frame in heldout_frames.items()
    }
    e0_by_source = {
        source: score_summary(
            frame["T_CRPT_E0"].to_numpy(dtype=np.float64),
            e0_threshold,
        )
        for source, frame in heldout_frames.items()
    }
    heldout_all = pd.concat(
        list(heldout_frames.values()), ignore_index=True
    )
    overall = score_summary(
        heldout_all["T_CRPT_D1"].to_numpy(dtype=np.float64),
        threshold,
    )
    gate_config = protocol["real_only_gate"]
    source_gate = all(
        values["fixed_threshold_fpr"]
        <= float(gate_config["heldout_source_fpr_max"])
        for values in heldout_by_source.values()
    )
    overall_gate = (
        overall["fixed_threshold_fpr"]
        <= float(gate_config["heldout_overall_fpr_max"])
    )
    passed = bool(source_gate and overall_gate)

    frozen = {
        "name": "CRPT D1 multi-source fixed pivot",
        "locked": True,
        "protocol_sha256": sha256(args.protocol),
        "real_manifest_sha256": sha256(args.real_manifest),
        "reference_sha256": sha256(reference_path),
        "features_and_weights_changed_from_e0": False,
        "added_real_source": "COCO-train",
        "fixed_threshold": threshold,
        "source_thresholds": source_thresholds,
        "threshold_comparison": "T_CRPT_D1 > fixed_threshold",
        "real_pivot_established": passed,
        "fake_images_read": 0,
    }
    frozen_path = args.output / "frozen_reference.json"
    frozen_path.write_text(
        json.dumps(frozen, indent=2), encoding="utf-8"
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "fake_images_read": 0,
        "protocol_sha256": sha256(args.protocol),
        "real_manifest_sha256": sha256(args.real_manifest),
        "reference_sha256": sha256(reference_path),
        "frozen_reference_sha256": sha256(frozen_path),
        "scores_sha256": sha256(score_path),
        "reference_audit": reference_audit,
        "fixed_threshold": {
            "value": threshold,
            "source_thresholds": source_thresholds,
            "e0_value": e0_threshold,
        },
        "heldout_real": {
            "by_source": heldout_by_source,
            "e0_by_source": e0_by_source,
            "overall": overall,
        },
        "gate": {
            "source_fpr_gate": source_gate,
            "overall_fpr_gate": overall_gate,
            "real_pivot_established": passed,
            "verdict": (
                "PASS"
                if passed
                else str(gate_config["failure_label"])
            ),
        },
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(metrics, args.output)
    print(
        f"CRPT D1 real gate: {metrics['gate']['verdict']}; "
        f"threshold={threshold:.6g}; "
        f"heldout FPR={overall['fixed_threshold_fpr']:.3%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
