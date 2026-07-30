from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cyclo_pilot.crw import (
    FEATURE_NAMES,
    extract_crw_features,
    fit_crw_reference,
    load_full_predictor,
    reference_to_arrays,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit V3 CRW references using real images only."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crw_v3_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("outputs/csd_d0_real_gate/split_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crw_v3_real_geometry"),
    )
    return parser.parse_args()


def leave_one_out_fpr(scores: np.ndarray, alpha: float) -> float:
    values = np.asarray(scores, dtype=np.float64)
    pvalues = []
    for index, value in enumerate(values):
        reference = np.delete(values, index)
        count = int(np.sum(reference >= value))
        pvalues.append((1 + count) / len(values))
    return float(np.mean(np.asarray(pvalues) <= alpha))


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRW real-only protocol is not locked")
    checkpoint_path = Path(
        protocol["parent_predictor"]["checkpoint"]
    )
    expected_hash = str(
        protocol["parent_predictor"]["checkpoint_sha256"]
    ).lower()
    if sha256(checkpoint_path).lower() != expected_hash:
        raise RuntimeError("V3 predictor checkpoint hash mismatch")
    split_manifest = json.loads(
        args.split_manifest.read_text(encoding="utf-8")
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
        for path in split_manifest[
            str(data["conformal_calibration_split"])
        ][: int(data["calibration_count"])]
    ]
    if {str(path) for path in reference_paths} & {
        str(path) for path in calibration_paths
    }:
        raise RuntimeError("Reference and calibration paths overlap")
    wavelet = d0["wavelet"]
    input_config = protocol["input"]
    wavelet_config = CSDPatchConfig(
        resolution=int(input_config["resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(input_config["evaluation_border"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(checkpoint_path, device)
    print("Extracting white-reference real CRW features...", flush=True)
    white = extract_crw_features(
        reference_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    print("Extracting conformal-calibration real CRW features...", flush=True)
    calibration = extract_crw_features(
        calibration_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
    )
    mad_floor = float(protocol["scores"]["mad_floor"])
    references = {}
    audits: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {}
    for branch in ("conditional", "unconditional"):
        features = getattr(white, branch)
        for name, count in (("BE", 2), ("BEC", len(FEATURE_NAMES))):
            prefix = f"{branch}_{name}"
            reference, audit = fit_crw_reference(
                features, count, mad_floor
            )
            references[prefix] = reference
            audits[prefix] = audit
            arrays.update(reference_to_arrays(prefix, reference))

    calibration_rows = []
    calibration_sorted: dict[str, list[float]] = {}
    fpr_audit: dict[str, float] = {}
    for branch in ("conditional", "unconditional"):
        features = getattr(calibration, branch)
        for name in ("BE", "BEC"):
            prefix = f"{branch}_{name}"
            score, _ = score_crw(features, references[prefix])
            calibration_sorted[prefix] = sorted(score.tolist())
            fpr_audit[prefix] = leave_one_out_fpr(score, 0.05)
            for index, value in enumerate(score):
                if len(calibration_rows) <= index:
                    calibration_rows.append(
                        {"path": calibration.paths[index]}
                    )
                calibration_rows[index][f"{prefix}_T"] = float(value)

    finite = all(
        np.all(np.isfinite(values))
        for values in (
            white.conditional,
            white.unconditional,
            calibration.conditional,
            calibration.unconditional,
        )
    )
    mad_floor_zero = all(
        int(audit["mad_floor_count"]) == 0
        for audit in audits.values()
    )
    covariance_positive = all(
        float(audit["minimum_covariance_eigenvalue"]) > 0.0
        for audit in audits.values()
    )
    gate = {
        "all_values_finite": finite,
        "mad_floor_count_zero": mad_floor_zero,
        "minimum_covariance_eigenvalue_above_zero": covariance_positive,
    }
    gate["fake_test_authorized"] = all(gate.values())
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "crw_references.npz", **arrays)
    np.savez_compressed(
        args.output / "real_features.npz",
        white_conditional=white.conditional,
        white_unconditional=white.unconditional,
        calibration_conditional=calibration.conditional,
        calibration_unconditional=calibration.unconditional,
    )
    calibration_reference = {
        "feature_names": list(FEATURE_NAMES),
        "subband_names": list(white.subband_names),
        "sorted_scores": calibration_sorted,
    }
    args.output.joinpath("calibration_reference.json").write_text(
        json.dumps(calibration_reference, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(calibration_rows).to_csv(
        args.output / "calibration_scores.csv", index=False
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "fake_images_read": 0,
        "reference_image_count": len(white.paths),
        "calibration_image_count": len(calibration.paths),
        "feature_names": list(FEATURE_NAMES),
        "subband_names": list(white.subband_names),
        "reference_audits": audits,
        "leave_one_out_calibration_fpr_at_0.05": fpr_audit,
        "gate": gate,
        "protocol_sha256": sha256(args.protocol),
        "predictor_checkpoint_sha256": sha256(checkpoint_path),
        "references_sha256": sha256(
            args.output / "crw_references.npz"
        ),
        "calibration_reference_sha256": sha256(
            args.output / "calibration_reference.json"
        ),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# V3 Conditional Residual Whiteness real-only geometry",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Device: `{device}`",
        f"- White/calibration real images: {len(white.paths)}/{len(calibration.paths)}",
        "- Fake images read: **0**",
        f"- Numerical gate: **{'PASS' if gate['fake_test_authorized'] else 'FAIL'}**",
        "",
        "## Gate",
        "",
        f"- All values finite: `{gate['all_values_finite']}`",
        f"- MAD floor count zero: `{gate['mad_floor_count_zero']}`",
        (
            "- Covariance minimum eigenvalue > 0: "
            f"`{gate['minimum_covariance_eigenvalue_above_zero']}`"
        ),
        "",
        "## Calibration LOO empirical FPR at alpha=0.05",
        "",
    ]
    report.extend(
        f"- {name}: {value:.4%}" for name, value in fpr_audit.items()
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
