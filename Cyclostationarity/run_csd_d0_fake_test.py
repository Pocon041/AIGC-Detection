from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import (
    CSDPatchConfig,
    ConditionalPredictor,
    apply_whitening,
    build_sample_batch,
    image_geometry_rows,
    predict_samples,
    protocol_from_json,
    score_geometry_rows,
    set_deterministic,
    sha256,
    standardized_residuals,
)
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen CSD D0 GenImage-Tiny fake test."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--evaluation-protocol",
        type=Path,
        default=Path("d0_fake_test_v1.json"),
    )
    parser.add_argument(
        "--gate-output",
        type=Path,
        default=Path("outputs/csd_d0_real_gate"),
    )
    parser.add_argument(
        "--geometry-output",
        type=Path,
        default=Path("outputs/csd_d0_geometry"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_d0_fake_test"),
    )
    return parser.parse_args()


def verify_hash(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"Frozen hash mismatch for {path}: {actual} != {expected}"
        )


def eligible(paths: list[Path], resolution: int) -> list[Path]:
    output: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def frozen_test_manifest(
    evaluation: dict[str, object],
    split_manifest: dict[str, list[str]],
    resolution: int,
) -> dict[str, list[str]]:
    data = evaluation["data"]
    root = Path(data["root"])
    count = int(data["fake_per_generator"])
    seed = int(evaluation["seed"])
    output: dict[str, list[str]] = {
        "real": list(split_manifest["test_real"])
    }
    mapping = evaluation["dataset_to_generator"]
    for index, (dataset, generator) in enumerate(mapping.items()):
        paths = eligible(
            image_files(root / dataset / "val" / "ai"),
            resolution,
        )
        random.Random(seed + 1000 + index).shuffle(paths)
        if len(paths) < count:
            raise ValueError(
                f"Need {count} eligible {generator} images, found {len(paths)}"
            )
        output[str(generator)] = [str(path) for path in paths[:count]]
    flattened = [path for paths in output.values() for path in paths]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("Test manifest contains duplicate paths")
    return output


def conformal_pvalue(value: float, reference: list[float]) -> float:
    sorted_reference = np.asarray(reference, dtype=np.float64)
    count = len(sorted_reference) - int(
        np.searchsorted(sorted_reference, value, side="left")
    )
    return float((1 + count) / (len(sorted_reference) + 1))


def evaluate_auc(
    frame: pd.DataFrame,
    generators: list[str],
) -> dict[str, object]:
    output: dict[str, object] = {}
    real = frame[frame["label"] == "real"]
    for generator in generators:
        fake = frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ]
        selected = pd.concat((real, fake), ignore_index=True)
        labels = (selected["label"] == "fake").astype(int)
        output[generator] = {
            "conditional_T_BE": float(
                roc_auc_score(labels, selected["conditional_T_BE"])
            ),
            "conditional_T_BEQ": float(
                roc_auc_score(labels, selected["conditional_T_BEQ"])
            ),
            "unconditional_T_BEQ": float(
                roc_auc_score(labels, selected["unconditional_T_BEQ"])
            ),
        }
        output[generator]["delta_conditional"] = (
            output[generator]["conditional_T_BEQ"]
            - output[generator]["unconditional_T_BEQ"]
        )
        output[generator]["delta_shape"] = (
            output[generator]["conditional_T_BEQ"]
            - output[generator]["conditional_T_BE"]
        )
    return output


def macro_from_generator_metrics(
    metrics: dict[str, object],
    generators: list[str],
) -> dict[str, float]:
    keys = (
        "conditional_T_BE",
        "conditional_T_BEQ",
        "unconditional_T_BEQ",
    )
    output = {
        key: float(np.mean([metrics[name][key] for name in generators]))
        for key in keys
    }
    output["delta_conditional"] = (
        output["conditional_T_BEQ"] - output["unconditional_T_BEQ"]
    )
    output["delta_shape"] = (
        output["conditional_T_BEQ"] - output["conditional_T_BE"]
    )
    return output


def paired_hierarchical_bootstrap(
    frame: pd.DataFrame,
    generators: list[str],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    real = frame[frame["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    delta_conditional = np.empty(replicates, dtype=np.float64)
    delta_shape = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sampled_real = real.iloc[
            rng.integers(0, len(real), size=len(real))
        ]
        auc_rows = []
        for generator in generators:
            source = fake[generator]
            sampled_fake = source.iloc[
                rng.integers(0, len(source), size=len(source))
            ]
            selected = pd.concat(
                (sampled_real, sampled_fake), ignore_index=True
            )
            labels = (selected["label"] == "fake").astype(int)
            auc_rows.append(
                (
                    roc_auc_score(labels, selected["conditional_T_BE"]),
                    roc_auc_score(labels, selected["conditional_T_BEQ"]),
                    roc_auc_score(labels, selected["unconditional_T_BEQ"]),
                )
            )
        macro = np.mean(np.asarray(auc_rows), axis=0)
        delta_conditional[replicate] = macro[1] - macro[2]
        delta_shape[replicate] = macro[1] - macro[0]
    return {
        "delta_conditional_ci95": [
            float(value)
            for value in np.quantile(delta_conditional, (0.025, 0.975))
        ],
        "delta_shape_ci95": [
            float(value)
            for value in np.quantile(delta_shape, (0.025, 0.975))
        ],
        "replicates": replicates,
    }


def leave_one_subband_out(
    detail: pd.DataFrame,
    generators: list[str],
    subbands: list[str],
) -> dict[str, object]:
    rows: dict[str, object] = {}
    key_columns = ["path", "label", "generator"]
    for omitted in subbands:
        selected = detail[detail["subband"] != omitted].copy()
        selected["conditional_BE_component"] = (
            selected["conditional_u_bias"] ** 2
            + selected["conditional_u_scale"] ** 2
        )
        selected["conditional_BEQ_component"] = (
            selected["conditional_BE_component"]
            + selected["conditional_u_shape"] ** 2
        )
        selected["unconditional_BEQ_component"] = (
            selected["unconditional_u_bias"] ** 2
            + selected["unconditional_u_scale"] ** 2
            + selected["unconditional_u_shape"] ** 2
        )
        pooled = (
            selected.groupby(key_columns, as_index=False)[
                [
                    "conditional_BE_component",
                    "conditional_BEQ_component",
                    "unconditional_BEQ_component",
                ]
            ]
            .mean()
            .rename(
                columns={
                    "conditional_BE_component": "conditional_T_BE",
                    "conditional_BEQ_component": "conditional_T_BEQ",
                    "unconditional_BEQ_component": "unconditional_T_BEQ",
                }
            )
        )
        generator_metrics = evaluate_auc(pooled, generators)
        rows[omitted] = macro_from_generator_metrics(
            generator_metrics, generators
        )
    return rows


def single_subband_auc(
    detail: pd.DataFrame,
    generators: list[str],
    subbands: list[str],
) -> dict[str, object]:
    output: dict[str, object] = {}
    for subband in subbands:
        selected = detail[detail["subband"] == subband].copy()
        selected["conditional_T_BE"] = (
            selected["conditional_u_bias"] ** 2
            + selected["conditional_u_scale"] ** 2
        )
        selected["conditional_T_BEQ"] = (
            selected["conditional_T_BE"]
            + selected["conditional_u_shape"] ** 2
        )
        selected["unconditional_T_BEQ"] = (
            selected["unconditional_u_bias"] ** 2
            + selected["unconditional_u_scale"] ** 2
            + selected["unconditional_u_shape"] ** 2
        )
        generator_metrics = evaluate_auc(selected, generators)
        output[subband] = macro_from_generator_metrics(
            generator_metrics, generators
        )
    return output


def write_figures(
    scores: pd.DataFrame,
    generator_metrics: dict[str, object],
    generators: list[str],
    output: Path,
) -> None:
    x = np.arange(len(generators))
    width = 0.25
    figure, axis = plt.subplots(figsize=(9.0, 4.8))
    axis.bar(
        x - width,
        [generator_metrics[name]["conditional_T_BE"] for name in generators],
        width,
        label="conditional BE",
    )
    axis.bar(
        x,
        [generator_metrics[name]["conditional_T_BEQ"] for name in generators],
        width,
        label="conditional BEQ",
    )
    axis.bar(
        x + width,
        [
            generator_metrics[name]["unconditional_T_BEQ"]
            for name in generators
        ],
        width,
        label="unconditional BEQ",
    )
    axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set_xticks(x, generators, rotation=25)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("AUROC")
    axis.set_title("Frozen CSD D0 GenImage-Tiny sensitivity")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "auc_by_generator.png", dpi=180)
    plt.close(figure)

    groups = ["real"] + generators
    values = [
        np.log1p(
            scores.loc[
                scores["generator"] == name,
                "conditional_T_BEQ",
            ].to_numpy()
        )
        for name in groups
    ]
    figure, axis = plt.subplots(figsize=(9.0, 4.8))
    axis.boxplot(values, tick_labels=groups, showfliers=False)
    axis.set_ylabel("log(1 + conditional T_BEQ)")
    axis.set_title("Frozen conditional anomaly score distributions")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "score_distributions.png", dpi=180)
    plt.close(figure)


def write_report(metrics: dict[str, object], output: Path) -> None:
    macro = metrics["primary_macro"]
    bootstrap = metrics["bootstrap"]
    lines = [
        "# CSD D0 v1 GenImage-Tiny fake-test sensitivity",
        "",
        f"- Statistical gate: **{'PASS' if metrics['statistical_gate_passed'] else 'FAIL'}**",
        f"- D1 authorized: **{'YES' if metrics['d1_authorized'] else 'NO'}**",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Direction flips: `{metrics['direction_flips_used']}`",
        "",
        "## Primary macro-generator endpoints",
        "",
        f"- Conditional T_BE AUROC: {macro['conditional_T_BE']:.6f}",
        f"- Conditional T_BEQ AUROC: {macro['conditional_T_BEQ']:.6f}",
        f"- Unconditional T_BEQ AUROC: {macro['unconditional_T_BEQ']:.6f}",
        f"- Delta conditional: {macro['delta_conditional']:.6f}",
        (
            "- Delta conditional CI95: "
            f"[{bootstrap['delta_conditional_ci95'][0]:.6f}, "
            f"{bootstrap['delta_conditional_ci95'][1]:.6f}]"
        ),
        f"- Delta shape: {macro['delta_shape']:.6f}",
        (
            "- Delta shape CI95: "
            f"[{bootstrap['delta_shape_ci95'][0]:.6f}, "
            f"{bootstrap['delta_shape_ci95'][1]:.6f}]"
        ),
        "",
        "## Generator-level endpoints",
        "",
        "| Generator | cond BE | cond BEQ | raw BEQ | Δcond | Δshape |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for generator, row in metrics["generator_metrics"].items():
        lines.append(
            f"| {generator} | {row['conditional_T_BE']:.4f} | "
            f"{row['conditional_T_BEQ']:.4f} | "
            f"{row['unconditional_T_BEQ']:.4f} | "
            f"{row['delta_conditional']:.4f} | "
            f"{row['delta_shape']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This is a GenImage-Tiny sensitivity experiment. Real images have "
            "historical JPEG processing while many generated images are PNG. "
            "Therefore this result cannot by itself authorize D1, even if the "
            "statistical increment gates pass.",
            "",
            "The score direction was frozen by real-only calibration and was "
            "never flipped using fake labels.",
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
    evaluation = protocol_from_json(args.evaluation_protocol)
    if not protocol.get("locked") or not evaluation.get("locked"):
        raise RuntimeError("D0 protocol or fake-test protocol is not locked")
    parent_hash = sha256(args.protocol)
    if evaluation["parent_protocol_sha256"] != parent_hash:
        raise RuntimeError("Fake-test parent protocol hash mismatch")
    geometry_reference_path = args.geometry_output / "geometry_reference.json"
    calibration_reference_path = (
        args.geometry_output / "calibration_reference.json"
    )
    whitening_path = args.geometry_output / "whitening_matrices.npz"
    checkpoint_path = args.gate_output / "predictor_gate_checkpoint.pt"
    verify_hash(
        geometry_reference_path,
        evaluation["geometry_reference_sha256"],
    )
    verify_hash(
        calibration_reference_path,
        evaluation["calibration_reference_sha256"],
    )
    verify_hash(
        whitening_path,
        evaluation["whitening_matrices_sha256"],
    )
    verify_hash(
        checkpoint_path,
        evaluation["predictor_checkpoint_sha256"],
    )
    geometry_metrics = json.loads(
        args.geometry_output.joinpath("metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if not geometry_metrics["fake_evaluation_authorized"]:
        raise RuntimeError("Real-only geometry did not authorize fake evaluation")
    split_manifest = json.loads(
        args.gate_output.joinpath("split_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    seed = int(evaluation["seed"])
    set_deterministic(seed)
    data = protocol["data"]
    patch = protocol["patch"]
    wavelet = protocol["wavelet"]
    predictor_config = protocol["predictor"]
    covariance_config = protocol["covariance"]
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
    test_manifest = frozen_test_manifest(
        evaluation, split_manifest, config.resolution
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "fake_test_manifest.json"
    manifest_path.write_text(
        json.dumps(test_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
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
    references = json.loads(
        geometry_reference_path.read_text(encoding="utf-8")
    )
    calibration_references = json.loads(
        calibration_reference_path.read_text(encoding="utf-8")
    )
    whitening_file = np.load(whitening_path)
    whitening = {
        branch: whitening_file[branch]
        for branch in ("conditional", "unconditional")
    }
    branch_score_rows = {
        "conditional": [],
        "unconditional": [],
    }
    branch_detail_rows = {
        "conditional": [],
        "unconditional": [],
    }
    for generator, paths in test_manifest.items():
        label = "real" if generator == "real" else "fake"
        print(f"Scoring {generator}: {len(paths)} images...")
        samples = build_sample_batch([Path(path) for path in paths], config)
        conditional_mean, conditional_scale = predict_samples(
            model,
            samples,
            device,
            int(predictor_config["batch_size"]),
        )
        residuals = {
            "conditional": standardized_residuals(
                samples, conditional_mean, conditional_scale
            ),
            "unconditional": standardized_residuals(
                samples, unconditional_mean, unconditional_scale
            ),
        }
        for branch in ("conditional", "unconditional"):
            z_values = apply_whitening(
                residuals[branch], samples.subbands, whitening[branch]
            )
            geometry_rows = image_geometry_rows(
                z_values,
                samples,
                float(covariance_config["rho"]),
                float(covariance_config["m_floor"]),
            )
            detail, scores = score_geometry_rows(
                geometry_rows,
                samples.image_paths,
                samples.subband_names,
                references[branch]["subbands"],
            )
            for row in detail:
                row["label"] = label
                row["generator"] = generator
            for row in scores:
                row["label"] = label
                row["generator"] = generator
                for score_name in ("T_BE", "T_BEQ"):
                    pvalue = conformal_pvalue(
                        float(row[score_name]),
                        calibration_references[branch][
                            f"{score_name}_sorted"
                        ],
                    )
                    row[f"p_{score_name}"] = pvalue
                    row[f"A_{score_name}"] = -math.log(pvalue)
            branch_detail_rows[branch].extend(detail)
            branch_score_rows[branch].extend(scores)
    conditional_scores = pd.DataFrame(branch_score_rows["conditional"])
    unconditional_scores = pd.DataFrame(branch_score_rows["unconditional"])
    conditional_detail = pd.DataFrame(branch_detail_rows["conditional"])
    unconditional_detail = pd.DataFrame(branch_detail_rows["unconditional"])
    key = ["path", "label", "generator"]
    scores = conditional_scores[
        key + ["B", "E", "Q", "T_BE", "T_BEQ", "p_T_BE", "p_T_BEQ"]
    ].rename(
        columns={
            column: f"conditional_{column}"
            for column in (
                "B",
                "E",
                "Q",
                "T_BE",
                "T_BEQ",
                "p_T_BE",
                "p_T_BEQ",
            )
        }
    )
    scores = scores.merge(
        unconditional_scores[
            key + ["B", "E", "Q", "T_BE", "T_BEQ", "p_T_BE", "p_T_BEQ"]
        ].rename(
            columns={
                column: f"unconditional_{column}"
                for column in (
                    "B",
                    "E",
                    "Q",
                    "T_BE",
                    "T_BEQ",
                    "p_T_BE",
                    "p_T_BEQ",
                )
            }
        ),
        on=key,
        validate="one_to_one",
    )
    detail_key = ["path", "label", "generator", "subband"]
    detail_columns = detail_key + ["u_bias", "u_scale", "u_shape"]
    detail = conditional_detail[detail_columns].rename(
        columns={
            column: f"conditional_{column}"
            for column in ("u_bias", "u_scale", "u_shape")
        }
    )
    detail = detail.merge(
        unconditional_detail[detail_columns].rename(
            columns={
                column: f"unconditional_{column}"
                for column in ("u_bias", "u_scale", "u_shape")
            }
        ),
        on=detail_key,
        validate="one_to_one",
    )
    all_generators = (
        list(evaluation["primary_generators"])
        + list(evaluation["secondary_generators"])
    )
    primary_generators = list(evaluation["primary_generators"])
    generator_metrics = evaluate_auc(scores, all_generators)
    primary_macro = macro_from_generator_metrics(
        generator_metrics, primary_generators
    )
    bootstrap = paired_hierarchical_bootstrap(
        scores,
        primary_generators,
        int(
            evaluation["statistics"][
                "paired_hierarchical_bootstrap_replicates"
            ]
        ),
        seed + 80000,
    )
    subbands = list(checkpoint["subband_names"])
    loo = leave_one_subband_out(detail, primary_generators, subbands)
    single = single_subband_auc(detail, primary_generators, subbands)
    positive_both_generators = [
        generator
        for generator in primary_generators
        if generator_metrics[generator]["delta_conditional"] > 0
        and generator_metrics[generator]["delta_shape"] > 0
    ]
    loo_conditional_positive = sum(
        row["delta_conditional"] > 0 for row in loo.values()
    )
    loo_shape_positive = sum(row["delta_shape"] > 0 for row in loo.values())
    audit_rule = evaluation["single_subband_audit"]
    gate_components = {
        "conditional_increment_ci95_lower_above_zero": (
            bootstrap["delta_conditional_ci95"][0] > 0
        ),
        "shape_increment_ci95_lower_above_zero": (
            bootstrap["delta_shape_ci95"][0] > 0
        ),
        "minimum_two_primary_generators_both_increments_positive": (
            len(positive_both_generators)
            >= int(
                evaluation["statistical_go"][
                    "minimum_primary_generators_with_both_point_increments_positive"
                ]
            )
        ),
        "leave_one_subband_out_conditional_rule": (
            loo_conditional_positive
            >= int(
                audit_rule[
                    "required_positive_conditional_increments"
                ]
            )
        ),
        "leave_one_subband_out_shape_rule": (
            loo_shape_positive
            >= int(audit_rule["required_positive_shape_increments"])
        ),
    }
    statistical_gate = all(gate_components.values())
    controlled_codec_available = False
    light_processing_tested = False
    d1_authorized = (
        statistical_gate
        and controlled_codec_available
        and light_processing_tested
    )
    scores.to_csv(args.output / "scores.csv", index=False)
    detail.to_csv(args.output / "subband_scores.csv", index=False)
    write_figures(scores, generator_metrics, all_generators, args.output)
    metrics = {
        "parent_protocol_sha256": parent_hash,
        "evaluation_protocol_sha256": sha256(args.evaluation_protocol),
        "fake_test_manifest_sha256": sha256(manifest_path),
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "real_count": int(np.sum(scores["label"] == "real")),
        "fake_count": int(np.sum(scores["label"] == "fake")),
        "fake_per_generator": {
            generator: int(
                np.sum(
                    (scores["label"] == "fake")
                    & (scores["generator"] == generator)
                )
            )
            for generator in all_generators
        },
        "direction_flips_used": False,
        "generator_metrics": generator_metrics,
        "primary_macro": primary_macro,
        "bootstrap": bootstrap,
        "positive_both_primary_generators": positive_both_generators,
        "leave_one_subband_out": loo,
        "single_subband_macro_auc": single,
        "leave_one_subband_out_positive_counts": {
            "conditional": loo_conditional_positive,
            "shape": loo_shape_positive,
        },
        "gate_components": gate_components,
        "statistical_gate_passed": statistical_gate,
        "controlled_codec_core_data_available": controlled_codec_available,
        "light_processing_stability_tested": light_processing_tested,
        "d1_authorized": d1_authorized,
        "d1_blockers": [
            name
            for name, passed in (
                ("statistical_gate", statistical_gate),
                ("controlled_codec_core_data", controlled_codec_available),
                ("light_processing_stability", light_processing_tested),
            )
            if not passed
        ],
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    print(
        json.dumps(
            {
                "statistical_gate_passed": statistical_gate,
                "d1_authorized": d1_authorized,
                "d1_blockers": metrics["d1_blockers"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()

