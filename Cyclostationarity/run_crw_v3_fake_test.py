from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_crw_features,
    load_full_predictor,
    reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from run_csd_d0_fake_test import frozen_test_manifest


SCORE_COLUMNS = (
    "conditional_T_BE",
    "conditional_T_BEC",
    "unconditional_T_BEC",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen V3 CRW GenImage-Tiny sensitivity test."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crw_v3_protocol.json"),
    )
    parser.add_argument(
        "--evaluation-protocol",
        type=Path,
        default=Path("crw_v3_fake_test.json"),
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
        "--geometry-output",
        type=Path,
        default=Path("outputs/crw_v3_real_geometry"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crw_v3_fake_test"),
    )
    return parser.parse_args()


def verify(path: Path, expected: str) -> None:
    if sha256(path).lower() != expected.lower():
        raise RuntimeError(f"Frozen hash mismatch: {path}")


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (np.zeros(len(real), dtype=np.int64), np.ones(len(fake), dtype=np.int64))
    )
    values = np.concatenate((real, fake))
    return float(roc_auc_score(labels, values))


def generator_auc(
    frame: pd.DataFrame,
    generators: list[str],
) -> dict[str, dict[str, float]]:
    real = frame[frame["label"] == "real"]
    output: dict[str, dict[str, float]] = {}
    for generator in generators:
        fake = frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ]
        row = {
            column: auc(
                real[column].to_numpy(),
                fake[column].to_numpy(),
            )
            for column in SCORE_COLUMNS
        }
        row["delta_conditional"] = (
            row["conditional_T_BEC"] - row["unconditional_T_BEC"]
        )
        row["delta_correlation"] = (
            row["conditional_T_BEC"] - row["conditional_T_BE"]
        )
        output[generator] = row
    return output


def macro_auc(
    metrics: dict[str, dict[str, float]],
    generators: list[str],
) -> dict[str, float]:
    output = {
        column: float(
            np.mean([metrics[generator][column] for generator in generators])
        )
        for column in SCORE_COLUMNS
    }
    output["delta_conditional"] = (
        output["conditional_T_BEC"] - output["unconditional_T_BEC"]
    )
    output["delta_correlation"] = (
        output["conditional_T_BEC"] - output["conditional_T_BE"]
    )
    return output


def paired_bootstrap(
    frame: pd.DataFrame,
    generators: list[str],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    real = frame[frame["label"] == "real"]
    fake = {
        generator: frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ]
        for generator in generators
    }
    conditional_delta = np.empty(replicates, dtype=np.float64)
    correlation_delta = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sampled_real = real.iloc[
            rng.integers(0, len(real), size=len(real))
        ]
        generator_rows = []
        for generator in generators:
            source = fake[generator]
            sampled_fake = source.iloc[
                rng.integers(0, len(source), size=len(source))
            ]
            row = {
                column: auc(
                    sampled_real[column].to_numpy(),
                    sampled_fake[column].to_numpy(),
                )
                for column in SCORE_COLUMNS
            }
            generator_rows.append(row)
        conditional_bec = float(
            np.mean([row["conditional_T_BEC"] for row in generator_rows])
        )
        conditional_be = float(
            np.mean([row["conditional_T_BE"] for row in generator_rows])
        )
        unconditional_bec = float(
            np.mean([row["unconditional_T_BEC"] for row in generator_rows])
        )
        conditional_delta[replicate] = (
            conditional_bec - unconditional_bec
        )
        correlation_delta[replicate] = (
            conditional_bec - conditional_be
        )
    return {
        "replicates": replicates,
        "delta_conditional_ci95": np.quantile(
            conditional_delta, (0.025, 0.975)
        ).tolist(),
        "delta_correlation_ci95": np.quantile(
            correlation_delta, (0.025, 0.975)
        ).tolist(),
    }


def subband_audits(
    scores: pd.DataFrame,
    detail: pd.DataFrame,
    generators: list[str],
    subband_names: list[str],
) -> tuple[dict[str, object], dict[str, object]]:
    loo: dict[str, object] = {}
    single: dict[str, object] = {}
    keys = ["path", "label", "generator"]
    for subband in subband_names:
        omitted = detail[detail["subband"] != subband]
        pooled = omitted.groupby(keys, as_index=False)[
            [
                "conditional_BE_subscore",
                "conditional_BEC_subscore",
                "unconditional_BEC_subscore",
            ]
        ].mean()
        pooled = pooled.rename(
            columns={
                "conditional_BE_subscore": "conditional_T_BE",
                "conditional_BEC_subscore": "conditional_T_BEC",
                "unconditional_BEC_subscore": "unconditional_T_BEC",
            }
        )
        metrics = generator_auc(pooled, generators)
        loo[subband] = macro_auc(metrics, generators)

        selected = detail[detail["subband"] == subband].rename(
            columns={
                "conditional_BE_subscore": "conditional_T_BE",
                "conditional_BEC_subscore": "conditional_T_BEC",
                "unconditional_BEC_subscore": "unconditional_T_BEC",
            }
        )
        metrics = generator_auc(selected, generators)
        single[subband] = macro_auc(metrics, generators)
    return loo, single


def write_figure(
    generator_metrics: dict[str, dict[str, float]],
    generators: list[str],
    output: Path,
) -> None:
    x = np.arange(len(generators))
    width = 0.25
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for offset, (column, label) in enumerate(
        (
            ("conditional_T_BE", "conditional BE"),
            ("conditional_T_BEC", "conditional BEC"),
            ("unconditional_T_BEC", "unconditional BEC"),
        )
    ):
        axis.bar(
            x + (offset - 1) * width,
            [generator_metrics[name][column] for name in generators],
            width,
            label=label,
        )
    axis.axhline(0.5, color="black", linewidth=1, linestyle="--")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("AUROC")
    axis.set_xticks(x, generators, rotation=25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "auc_by_generator.png", dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    evaluation = protocol_from_json(args.evaluation_protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked") or not evaluation.get("locked"):
        raise RuntimeError("CRW protocols are not locked")
    parent = evaluation["parent_real_geometry"]
    verify(args.protocol, str(parent["protocol_sha256"]))
    verify(
        args.geometry_output / "metrics.json",
        str(parent["metrics_sha256"]),
    )
    verify(
        args.geometry_output / "crw_references.npz",
        str(parent["references_sha256"]),
    )
    verify(
        args.geometry_output / "calibration_reference.json",
        str(parent["calibration_reference_sha256"]),
    )
    geometry_metrics = json.loads(
        args.geometry_output.joinpath("metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if not geometry_metrics["gate"]["fake_test_authorized"]:
        raise RuntimeError("Real-only CRW geometry did not authorize fake test")
    split_manifest = json.loads(
        args.split_manifest.read_text(encoding="utf-8")
    )
    test_manifest = frozen_test_manifest(
        evaluation,
        split_manifest,
        int(protocol["input"]["resolution"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "fake_test_manifest.json"
    manifest_path.write_text(
        json.dumps(test_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    checkpoint_path = Path(
        protocol["parent_predictor"]["checkpoint"]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(checkpoint_path, device)
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(protocol["input"]["resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(protocol["input"]["evaluation_border"])
    reference_file = np.load(
        args.geometry_output / "crw_references.npz"
    )
    references = {
        prefix: reference_from_arrays(reference_file, prefix)
        for prefix in (
            "conditional_BE",
            "conditional_BEC",
            "unconditional_BEC",
        )
    }
    calibration = json.loads(
        args.geometry_output.joinpath(
            "calibration_reference.json"
        ).read_text(encoding="utf-8")
    )["sorted_scores"]

    score_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for generator, path_rows in test_manifest.items():
        label = "real" if generator == "real" else "fake"
        print(f"Scoring {generator}: {len(path_rows)} images", flush=True)
        features = extract_crw_features(
            [Path(path) for path in path_rows],
            model,
            checkpoint,
            device,
            wavelet_config,
            border,
        )
        branch_features = {
            "conditional_BE": features.conditional,
            "conditional_BEC": features.conditional,
            "unconditional_BEC": features.unconditional,
        }
        image_scores: dict[str, np.ndarray] = {}
        subband_scores: dict[str, np.ndarray] = {}
        for prefix, values in branch_features.items():
            image_scores[prefix], subband_scores[prefix] = score_crw(
                values, references[prefix]
            )
        for image, path in enumerate(features.paths):
            row: dict[str, object] = {
                "path": path,
                "label": label,
                "generator": generator,
            }
            for prefix in image_scores:
                value = float(image_scores[prefix][image])
                row[f"{prefix}_T"] = value
                row[f"{prefix}_p"] = conformal_pvalue(
                    value, np.asarray(calibration[prefix])
                )
            score_rows.append(row)
            for subband, name in enumerate(features.subband_names):
                detail_rows.append(
                    {
                        "path": path,
                        "label": label,
                        "generator": generator,
                        "subband": name,
                        "conditional_BE_subscore": float(
                            subband_scores["conditional_BE"][
                                image, subband
                            ]
                        ),
                        "conditional_BEC_subscore": float(
                            subband_scores["conditional_BEC"][
                                image, subband
                            ]
                        ),
                        "unconditional_BEC_subscore": float(
                            subband_scores["unconditional_BEC"][
                                image, subband
                            ]
                        ),
                    }
                )

    scores = pd.DataFrame(score_rows).rename(
        columns={
            "conditional_BE_T": "conditional_T_BE",
            "conditional_BEC_T": "conditional_T_BEC",
            "unconditional_BEC_T": "unconditional_T_BEC",
        }
    )
    detail = pd.DataFrame(detail_rows)
    all_generators = (
        list(evaluation["primary_generators"])
        + list(evaluation["secondary_generators"])
    )
    primary = list(evaluation["primary_generators"])
    generator_metrics = generator_auc(scores, all_generators)
    primary_macro = macro_auc(generator_metrics, primary)
    bootstrap = paired_bootstrap(
        scores,
        primary,
        int(evaluation["statistics"]["bootstrap_replicates"]),
        int(evaluation["seed"]) + 90000,
    )
    loo, single = subband_audits(
        scores,
        detail,
        primary,
        list(checkpoint["subband_names"]),
    )
    conditional_loo_positive = sum(
        row["delta_conditional"] > 0 for row in loo.values()
    )
    correlation_loo_positive = sum(
        row["delta_correlation"] > 0 for row in loo.values()
    )
    positive_generators = [
        generator
        for generator in primary
        if generator_metrics[generator]["delta_conditional"] > 0
        and generator_metrics[generator]["delta_correlation"] > 0
    ]
    required_loo = int(
        evaluation["go"]["leave_one_subband_out_positive_required"]
    )
    gate = {
        "delta_conditional_lower_ci_above_zero": (
            bootstrap["delta_conditional_ci95"][0] > 0
        ),
        "delta_correlation_lower_ci_above_zero": (
            bootstrap["delta_correlation_ci95"][0] > 0
        ),
        "minimum_two_primary_generators_both_point_deltas_positive": (
            len(positive_generators)
            >= int(
                evaluation["go"][
                    "minimum_primary_generators_with_both_point_deltas_positive"
                ]
            )
        ),
        "conditional_leave_one_out_rule": (
            conditional_loo_positive >= required_loo
        ),
        "correlation_leave_one_out_rule": (
            correlation_loo_positive >= required_loo
        ),
    }
    gate["statistical_go"] = all(gate.values())
    real = scores[scores["label"] == "real"]
    empirical_fpr = {
        column: float(np.mean(real[column] <= 0.05))
        for column in (
            "conditional_BE_p",
            "conditional_BEC_p",
            "unconditional_BEC_p",
        )
    }
    scores.to_csv(args.output / "scores.csv", index=False)
    detail.to_csv(args.output / "subband_scores.csv", index=False)
    write_figure(generator_metrics, all_generators, args.output)
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "real_count": int(np.sum(scores["label"] == "real")),
        "fake_count": int(np.sum(scores["label"] == "fake")),
        "direction_flips_used": False,
        "generator_metrics": generator_metrics,
        "primary_macro": primary_macro,
        "bootstrap": bootstrap,
        "test_real_empirical_fpr_at_0.05": empirical_fpr,
        "positive_both_primary_generators": positive_generators,
        "leave_one_subband_out": loo,
        "single_subband": single,
        "leave_one_out_positive_counts": {
            "conditional": conditional_loo_positive,
            "correlation": correlation_loo_positive,
        },
        "gate": gate,
        "d1_authorized": False,
        "d1_reason": (
            "GenImage-Tiny is source/codec confounded and cannot alone "
            "authorize D1."
        ),
        "evaluation_protocol_sha256": sha256(args.evaluation_protocol),
        "fake_test_manifest_sha256": sha256(manifest_path),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# V3 Conditional Residual Whiteness fake sensitivity",
        "",
        f"- Runtime: {metrics['runtime_seconds']:.1f} s",
        f"- Real/fake images: {metrics['real_count']}/{metrics['fake_count']}",
        "- Direction flips: **none**",
        f"- Statistical gate: **{'PASS' if gate['statistical_go'] else 'FAIL'}**",
        "- D1 authorized: **NO** (GenImage-Tiny codec/source confounding)",
        "",
        "## Primary macro-generator endpoints",
        "",
        f"- Conditional T_BE AUROC: {primary_macro['conditional_T_BE']:.4f}",
        f"- Conditional T_BEC AUROC: {primary_macro['conditional_T_BEC']:.4f}",
        f"- Unconditional T_BEC AUROC: {primary_macro['unconditional_T_BEC']:.4f}",
        f"- Conditional increment: {primary_macro['delta_conditional']:.4f}",
        f"- Correlation increment: {primary_macro['delta_correlation']:.4f}",
        (
            "- Conditional increment 95% CI: "
            f"[{bootstrap['delta_conditional_ci95'][0]:.4f}, "
            f"{bootstrap['delta_conditional_ci95'][1]:.4f}]"
        ),
        (
            "- Correlation increment 95% CI: "
            f"[{bootstrap['delta_correlation_ci95'][0]:.4f}, "
            f"{bootstrap['delta_correlation_ci95'][1]:.4f}]"
        ),
        "",
        "## Generator AUROC",
        "",
        "| Generator | cond BE | cond BEC | uncond BEC | Δcond | Δcorr |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for generator in all_generators:
        row = generator_metrics[generator]
        report.append(
            f"| {generator} | {row['conditional_T_BE']:.4f} | "
            f"{row['conditional_T_BEC']:.4f} | "
            f"{row['unconditional_T_BEC']:.4f} | "
            f"{row['delta_conditional']:.4f} | "
            f"{row['delta_correlation']:.4f} |"
        )
    report.extend(
        [
            "",
            "## Test-real empirical FPR at alpha=0.05",
            "",
        ]
    )
    report.extend(
        f"- {name}: {value:.4%}" for name, value in empirical_fpr.items()
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
