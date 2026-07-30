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
    reference_to_arrays,
    score_pivot,
    worst_source_quantile,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and audit the CRPT E0 reference using real images only."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_e0_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_e0_real_gate"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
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
        observed = sha256(path).lower()
        expected = str(parent[hash_key]).lower()
        if observed != expected:
            raise RuntimeError(
                f"Frozen parent hash mismatch for {path}: "
                f"{observed} != {expected}"
            )


def selected_paths(
    manifest: dict[str, object],
    specification: dict[str, object],
) -> list[Path]:
    key = str(specification["manifest_key"])
    count = int(specification["count"])
    available = list(manifest[key])
    if len(available) < count:
        raise RuntimeError(
            f"Manifest key {key} has {len(available)} < {count} paths"
        )
    return [Path(str(value)) for value in available[:count]]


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
    preprocessing = protocol["preprocessing"]
    geometry = protocol["residual_geometry"]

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
            f"{role}/{source} accepted {len(batch.paths)}/{len(paths)}"
        )
    return batch


def batch_frame(
    batch: PivotFeatureBatch,
    source: str,
    role: str,
    scores: np.ndarray | None = None,
    components: np.ndarray | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        batch.features,
        columns=[f"feature_{name}" for name in PIVOT_FEATURE_NAMES],
    )
    frame.insert(0, "role", role)
    frame.insert(0, "source", source)
    frame.insert(0, "path", batch.paths)
    if scores is not None:
        frame["T_CRPT"] = scores
    if components is not None:
        for index, name in enumerate(PIVOT_FEATURE_NAMES):
            frame[f"component_{name}"] = components[:, index]
    return frame


def source_summary(
    frame: pd.DataFrame, threshold: float
) -> dict[str, object]:
    scores = frame["T_CRPT"].to_numpy(dtype=np.float64)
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


def feature_shift_summary(
    fit_features: np.ndarray,
    heldout_features: np.ndarray,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for index, name in enumerate(PIVOT_FEATURE_NAMES):
        fit = fit_features[:, index]
        heldout = heldout_features[:, index]
        output[name] = {
            "fit_median": float(np.median(fit)),
            "heldout_median": float(np.median(heldout)),
            "absolute_median_shift": float(
                abs(np.median(heldout) - np.median(fit))
            ),
        }
    return output


def write_report(metrics: dict[str, object], output: Path) -> None:
    gate = metrics["gate"]
    threshold = metrics["fixed_threshold"]
    heldout = metrics["heldout_real"]
    lines = [
        "# CRPT E0 real-only gate",
        "",
        f"- Verdict: **{gate['verdict']}**",
        f"- Gate passed: `{gate['real_pivot_established']}`",
        f"- Fake images read: **{metrics['fake_images_read']}**",
        f"- Device: `{metrics['device']}`",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        "",
        "## Frozen pivot",
        "",
        (
            "- Score: equal mean of five clipped, squared robust "
            "standardized residual-geometry features."
        ),
        (
            f"- Fixed threshold: `{threshold['value']:.8g}` "
            "(maximum source-specific 95th percentile)."
        ),
        (
            "- Calibration source thresholds: "
            + ", ".join(
                f"{source}={value:.8g}"
                for source, value in threshold[
                    "source_thresholds"
                ].items()
            )
        ),
        "",
        "## Independent held-out real audit",
        "",
    ]
    for source, values in heldout["by_source"].items():
        lines.append(
            f"- {source}: n={values['count']}, "
            f"FPR={values['fixed_threshold_fpr']:.3%}, "
            f"median={values['median']:.6g}"
        )
    lines.extend(
        [
            (
                f"- Overall: n={heldout['overall']['count']}, "
                "FPR="
                f"{heldout['overall']['fixed_threshold_fpr']:.3%}"
            ),
            "",
            "## Decision boundary",
            "",
            (
                "- No fake image or fake label was read while fitting the "
                "reference, setting the threshold, or applying this gate."
            ),
            (
                "- A pass authorizes a frozen, score-blind Chameleon "
                "holdout; it does not establish universal FPR control."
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
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)

    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    imagenet = json.loads(
        Path(str(parent["imagenet_split"])).read_text(encoding="utf-8")
    )
    lsun = json.loads(
        Path(str(parent["lsun_split"])).read_text(encoding="utf-8")
    )
    manifests = {"imagenet": imagenet, "lsun": lsun}
    source_config = protocol["real_sources"]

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

    batches: dict[str, dict[str, PivotFeatureBatch]] = {}
    for role in (
        "reference_fit",
        "threshold_calibration",
        "heldout_real_gate",
    ):
        batches[role] = {}
        for source in ("imagenet", "lsun"):
            paths = selected_paths(
                manifests[source], source_config[role][source]
            )
            batches[role][source] = extract_group(
                source=source,
                role=role,
                paths=paths,
                model=model,
                checkpoint=checkpoint,
                device=device,
                wavelet_config=wavelet_config,
                protocol=protocol,
            )

    fit_features = np.concatenate(
        [
            batches["reference_fit"][source].features
            for source in ("imagenet", "lsun")
        ],
        axis=0,
    )
    reference_config = protocol["pivot_reference"]
    reference, reference_audit = fit_pivot_reference(
        fit_features,
        mad_floor=float(reference_config["mad_floor"]),
        squared_cap=float(
            reference_config["winsorized_squared_cap"]
        ),
    )
    reference_path = args.output / "reference.npz"
    np.savez_compressed(
        reference_path, **reference_to_arrays(reference)
    )

    all_frames: list[pd.DataFrame] = []
    scores_by_source: dict[str, np.ndarray] = {}
    for source in ("imagenet", "lsun"):
        batch = batches["threshold_calibration"][source]
        scores, components = score_pivot(batch.features, reference)
        scores_by_source[source] = scores
        all_frames.append(
            batch_frame(
                batch,
                source,
                "threshold_calibration",
                scores,
                components,
            )
        )
    threshold, source_thresholds = worst_source_quantile(
        scores_by_source,
        1.0 - float(protocol["fixed_threshold"]["alpha"]),
    )

    heldout_frames: dict[str, pd.DataFrame] = {}
    for source in ("imagenet", "lsun"):
        batch = batches["heldout_real_gate"][source]
        scores, components = score_pivot(batch.features, reference)
        heldout_frames[source] = batch_frame(
            batch,
            source,
            "heldout_real_gate",
            scores,
            components,
        )
        all_frames.append(heldout_frames[source])
    for source in ("imagenet", "lsun"):
        all_frames.append(
            batch_frame(
                batches["reference_fit"][source],
                source,
                "reference_fit",
            )
        )

    score_frame = pd.concat(all_frames, ignore_index=True)
    score_path = args.output / "real_features_scores.csv"
    score_frame.to_csv(score_path, index=False)

    heldout_by_source = {
        source: source_summary(frame, threshold)
        for source, frame in heldout_frames.items()
    }
    heldout_all = pd.concat(
        list(heldout_frames.values()), ignore_index=True
    )
    heldout_overall = source_summary(heldout_all, threshold)
    gate_config = protocol["real_only_gate"]
    source_gate = all(
        result["fixed_threshold_fpr"]
        <= float(gate_config["heldout_source_fpr_max"])
        for result in heldout_by_source.values()
    )
    overall_gate = (
        heldout_overall["fixed_threshold_fpr"]
        <= float(gate_config["heldout_overall_fpr_max"])
    )
    gate_passed = bool(source_gate and overall_gate)

    frozen = {
        "name": "CRPT E0 real pivot and fixed threshold",
        "locked": True,
        "protocol_sha256": sha256(args.protocol),
        "reference_sha256": sha256(reference_path),
        "score_rule": (
            "mean(min(((feature-center)/scale)^2, squared_cap))"
        ),
        "feature_names": list(reference.feature_names),
        "fixed_threshold": threshold,
        "source_thresholds": source_thresholds,
        "threshold_comparison": "T_CRPT > fixed_threshold",
        "reference_audit": reference_audit,
        "real_pivot_established": gate_passed,
        "fake_images_read": 0,
    }
    frozen_path = args.output / "frozen_reference.json"
    frozen_path.write_text(
        json.dumps(frozen, indent=2), encoding="utf-8"
    )

    metrics = {
        "protocol_sha256": sha256(args.protocol),
        "reference_sha256": sha256(reference_path),
        "frozen_reference_sha256": sha256(frozen_path),
        "real_features_scores_sha256": sha256(score_path),
        "device": str(device),
        "runtime_seconds": time.perf_counter() - started,
        "fake_images_read": 0,
        "counts": {
            role: {
                source: len(batches[role][source].paths)
                for source in ("imagenet", "lsun")
            }
            for role in batches
        },
        "reference_audit": reference_audit,
        "fixed_threshold": {
            "value": threshold,
            "source_thresholds": source_thresholds,
            "alpha": float(protocol["fixed_threshold"]["alpha"]),
            "quantile_method": "higher",
        },
        "heldout_real": {
            "by_source": heldout_by_source,
            "overall": heldout_overall,
        },
        "feature_shift": {
            source: feature_shift_summary(
                batches["reference_fit"][source].features,
                batches["heldout_real_gate"][source].features,
            )
            for source in ("imagenet", "lsun")
        },
        "gate": {
            "source_fpr_gate": source_gate,
            "overall_fpr_gate": overall_gate,
            "real_pivot_established": gate_passed,
            "verdict": (
                "PASS"
                if gate_passed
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
        f"CRPT E0 real gate: {metrics['gate']['verdict']}; "
        f"threshold={threshold:.6g}; "
        f"heldout FPR={heldout_overall['fixed_threshold_fpr']:.3%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
