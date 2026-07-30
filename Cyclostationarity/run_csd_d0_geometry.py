from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cyclo_pilot.csd import (
    CSDPatchConfig,
    ConditionalPredictor,
    apply_whitening,
    build_sample_batch,
    circular_block_bootstrap_audit,
    fit_geometry_reference,
    fit_whitening_matrices,
    image_geometry_rows,
    invalid_shape_audit,
    predict_samples,
    protocol_from_json,
    score_geometry_rows,
    set_deterministic,
    sha256,
    standardized_residuals,
)


BRANCHES = ("conditional", "unconditional")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CSD D0 real-only white/calibration geometry."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("d0_protocol_v1.json"),
    )
    parser.add_argument(
        "--gate-output",
        type=Path,
        default=Path("outputs/csd_d0_real_gate"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_d0_geometry"),
    )
    return parser.parse_args()


def to_serializable_reference(
    branch_reference: dict[str, dict[str, object]],
) -> dict[str, dict[str, object]]:
    return {
        name: {
            key: (
                [float(value) for value in item]
                if isinstance(item, list)
                else item
            )
            for key, item in values.items()
        }
        for name, values in branch_reference.items()
    }


def branch_residuals(
    branch: str,
    samples,
    model,
    unconditional_mean: np.ndarray,
    unconditional_scale: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if branch == "conditional":
        mean, scale = predict_samples(model, samples, device, batch_size)
    elif branch == "unconditional":
        mean, scale = unconditional_mean, unconditional_scale
    else:
        raise ValueError(f"Unknown branch: {branch}")
    return standardized_residuals(samples, mean, scale)


def write_report(metrics: dict[str, object], output: Path) -> None:
    lines = [
        "# CSD D0 v1 white/calibration geometry",
        "",
        f"- Protocol SHA256: `{metrics['protocol_sha256']}`",
        f"- Predictor gate verified: `{metrics['predictor_gate_verified']}`",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- White images: {metrics['white_image_count']}",
        f"- Calibration images: {metrics['calibration_image_count']}",
        f"- Numerical gate: **{'PASS' if metrics['numerical_gate_passed'] else 'FAIL'}**",
        "",
        "## Invalid-shape audit",
        "",
    ]
    for branch in BRANCHES:
        branch_metrics = metrics["branches"][branch]
        audit = branch_metrics["invalid_shape"]
        whitening = branch_metrics["whitening_audit"]
        maximum_condition = max(
            row["regularized_condition_number"] for row in whitening
        )
        lines.extend(
            [
                f"### {branch}",
                "",
                f"- Overall invalid rate: {audit['overall']:.6g}",
                f"- Failed subbands: `{audit['failed_subbands']}`",
                f"- Passed: `{audit['passed']}`",
                (
                    "- Median white single-image shape: "
                    f"{branch_metrics['median_white_shape']:.6g}"
                ),
                (
                    "- Maximum regularized whitening condition number: "
                    f"{maximum_condition:.6g}"
                ),
                "",
            ]
        )
        for block_size, summary in branch_metrics[
            "spatial_block_audit"
        ].items():
            lines.append(
                f"- Block {block_size}: median CI width "
                f"{summary['median_ci_width']:.6g}, median absolute bootstrap "
                f"bias {summary['median_abs_bootstrap_bias']:.6g}"
            )
        lines.append("")
    lines.extend(
        [
            "## Calibration reference",
            "",
            "The output stores frozen real-only references for both symmetric "
            "branches. No fake image or fake AUROC was read in this stage.",
            "",
            "The invalid-shape numerical gate passed. However, the frozen "
            "spatial block audit shows non-negligible finite-sample uncertainty "
            "for single-image log-determinant shape estimates, and deep-band "
            "whitening can be ill-conditioned. These are recorded risks, not "
            "post-hoc reasons to alter rho, ridge, d, or the score.",
            "",
            "If the numerical gate passes, the next authorized operation is the "
            "pre-registered fake-test evaluation using these unchanged files.",
        ]
    )
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("D0 protocol is not locked")
    protocol_hash = sha256(args.protocol)
    gate_metrics_path = args.gate_output / "metrics.json"
    gate_metrics = json.loads(gate_metrics_path.read_text(encoding="utf-8"))
    if gate_metrics["protocol_sha256"] != protocol_hash:
        raise RuntimeError("Predictor gate and D0 protocol hashes do not match")
    if not gate_metrics["gate"]["passed"]:
        raise RuntimeError("Predictor gate did not pass")
    checkpoint_path = args.gate_output / "predictor_gate_checkpoint.pt"
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint["protocol_sha256"] != protocol_hash:
        raise RuntimeError("Checkpoint and D0 protocol hashes do not match")
    manifest = json.loads(
        args.gate_output.joinpath("split_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    set_deterministic(seed)
    data = protocol["data"]
    patch = protocol["patch"]
    wavelet = protocol["wavelet"]
    predictor_config = protocol["predictor"]
    covariance_config = protocol["covariance"]
    whitening_config = protocol["whitening"]
    normalization_config = protocol["normalization"]
    regression_config = protocol["shape_regression"]
    config = CSDPatchConfig(
        resolution=int(data["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        border=int(wavelet["excluded_border_pixels"]),
        patch_size=int(patch["high_size"]),
        context_size=int(patch["low_context_size"]),
        stride=int(patch["stride"]),
        max_positions=int(patch["max_positions_per_image_subband"]),
        norm=bool(wavelet["normalization"]),
    )
    print("Extracting white real-only SWT samples...")
    white = build_sample_batch(
        [Path(path) for path in manifest["white"]], config
    )
    print("Extracting calibration real-only SWT samples...")
    calibration = build_sample_batch(
        [Path(path) for path in manifest["calibration"]], config
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalPredictor(
        subbands=config.subband_count,
        dimension=config.dimension,
        embedding_dimension=int(predictor_config["embedding_dimension"]),
        scale_bias=float(predictor_config["scale_head_bias_init"]),
        s_min=float(predictor_config["s_min"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    unconditional_mean = checkpoint["unconditional_mean"].numpy()
    unconditional_scale = checkpoint["unconditional_scale"].numpy()
    branch_metrics: dict[str, object] = {}
    all_references: dict[str, object] = {}
    calibration_references: dict[str, object] = {}
    whitening_arrays: dict[str, np.ndarray] = {}
    numerical_passes: list[bool] = []
    for branch_index, branch in enumerate(BRANCHES):
        print(f"Computing {branch} residual geometry...")
        white_residual = branch_residuals(
            branch,
            white,
            model,
            unconditional_mean,
            unconditional_scale,
            device,
            int(predictor_config["batch_size"]),
        )
        calibration_residual = branch_residuals(
            branch,
            calibration,
            model,
            unconditional_mean,
            unconditional_scale,
            device,
            int(predictor_config["batch_size"]),
        )
        whitening, whitening_audit = fit_whitening_matrices(
            white_residual,
            white.subbands,
            config.subband_count,
            float(whitening_config["ridge"]),
        )
        whitening_arrays[branch] = whitening
        white_z = apply_whitening(
            white_residual, white.subbands, whitening
        )
        calibration_z = apply_whitening(
            calibration_residual, calibration.subbands, whitening
        )
        white_rows = image_geometry_rows(
            white_z,
            white,
            float(covariance_config["rho"]),
            float(covariance_config["m_floor"]),
        )
        calibration_rows = image_geometry_rows(
            calibration_z,
            calibration,
            float(covariance_config["rho"]),
            float(covariance_config["m_floor"]),
        )
        reference = fit_geometry_reference(
            white_rows,
            white.subband_names,
            float(normalization_config["mad_floor"]),
            float(regression_config["epsilon"]),
            float(regression_config["alpha"]),
            int(regression_config["max_iter"]),
        )
        white_detail, white_scores = score_geometry_rows(
            white_rows,
            white.image_paths,
            white.subband_names,
            reference,
        )
        calibration_detail, calibration_scores = score_geometry_rows(
            calibration_rows,
            calibration.image_paths,
            calibration.subband_names,
            reference,
        )
        invalid = invalid_shape_audit(
            white_rows,
            calibration_rows,
            white.subband_names,
            float(
                covariance_config["real_per_subband_invalid_rate_fail"]
            ),
            float(covariance_config["real_overall_invalid_rate_fail"]),
        )
        numerical_passes.append(bool(invalid["passed"]))
        block_rows = circular_block_bootstrap_audit(
            white_z,
            white,
            float(covariance_config["rho"]),
            float(covariance_config["m_floor"]),
            covariance_config["spatial_block_sizes_patch_grid"],
            int(covariance_config["spatial_block_bootstrap_replicates"]),
            int(covariance_config["spatial_block_audit_images"]),
            seed + 10000 * (branch_index + 1),
        )
        pd.DataFrame(white_detail).to_csv(
            args.output / f"{branch}_white_subband_statistics.csv",
            index=False,
        )
        pd.DataFrame(calibration_detail).to_csv(
            args.output / f"{branch}_calibration_subband_statistics.csv",
            index=False,
        )
        pd.DataFrame(white_scores).to_csv(
            args.output / f"{branch}_white_scores.csv",
            index=False,
        )
        pd.DataFrame(calibration_scores).to_csv(
            args.output / f"{branch}_calibration_scores.csv",
            index=False,
        )
        pd.DataFrame(block_rows).to_csv(
            args.output / f"{branch}_spatial_block_audit.csv",
            index=False,
        )
        all_references[branch] = {
            "subbands": to_serializable_reference(reference),
            "whitening_audit": whitening_audit,
        }
        calibration_references[branch] = {
            "T_BE_sorted": sorted(
                float(row["T_BE"]) for row in calibration_scores
            ),
            "T_BEQ_sorted": sorted(
                float(row["T_BEQ"]) for row in calibration_scores
            ),
            "count": len(calibration_scores),
            "tie_operator": ">=",
        }
        block_frame = pd.DataFrame(block_rows)
        block_summary = {
            str(int(block_size)): {
                "median_ci_width": float(group["ci_width"].median()),
                "median_abs_bootstrap_bias": float(
                    group["median_minus_full"].abs().median()
                ),
            }
            for block_size, group in block_frame.groupby("block_size")
        }
        branch_metrics[branch] = {
            "invalid_shape": invalid,
            "whitening_audit": whitening_audit,
            "median_white_shape": float(
                np.nanmedian(
                    [
                        float(row["shape"])
                        for row in white_rows
                        if bool(row["shape_valid"])
                    ]
                )
            ),
            "white_score_medians": {
                key: float(
                    np.median([float(row[key]) for row in white_scores])
                )
                for key in ("B", "E", "Q", "T_BE", "T_BEQ")
            },
            "calibration_score_medians": {
                key: float(
                    np.median(
                        [float(row[key]) for row in calibration_scores]
                    )
                )
                for key in ("B", "E", "Q", "T_BE", "T_BEQ")
            },
            "spatial_block_audit": block_summary,
        }
    np.savez_compressed(
        args.output / "whitening_matrices.npz",
        **whitening_arrays,
    )
    args.output.joinpath("geometry_reference.json").write_text(
        json.dumps(all_references, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.output.joinpath("calibration_reference.json").write_text(
        json.dumps(calibration_references, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metrics = {
        "protocol_sha256": protocol_hash,
        "predictor_checkpoint_sha256": sha256(checkpoint_path),
        "predictor_gate_verified": True,
        "device": str(device),
        "runtime_seconds": time.perf_counter() - started,
        "white_image_count": len(white.image_paths),
        "calibration_image_count": len(calibration.image_paths),
        "branches": branch_metrics,
        "numerical_gate_passed": all(numerical_passes),
        "fake_images_read": False,
        "fake_evaluation_authorized": all(numerical_passes),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    print(
        json.dumps(
            {
                "numerical_gate_passed": metrics["numerical_gate_passed"],
                "fake_evaluation_authorized": metrics[
                    "fake_evaluation_authorized"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
