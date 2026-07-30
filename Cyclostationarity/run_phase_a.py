from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from cyclo_pilot.data import ImageRecord, load_image
from cyclo_pilot.features import FeatureConfig, extract_cycle_universe
from cyclo_pilot.phase_a import (
    ARCHITECTURE_SEPARATIONS,
    auc_summary,
    cycle_feature_names,
    fixed_jitter_banks,
    generate_matched_random_bank,
    hierarchical_bootstrap,
    interval,
    merge_scored_frames,
    paired_bootstrap_difference,
    polyphase_feature_names,
    psd_feature_names,
    score_bank,
    summarize_with_bootstrap,
)


CONDITIONS = {
    "native": {
        "features": Path("outputs/quick_pilot_final/features.csv"),
        "primary_transform": "native",
    },
    "jpeg95": {
        "features": Path("outputs/jpeg95_sensitivity/features.csv"),
        "primary_transform": "jpeg95",
    },
}
POLYPHASE_BANKS = {
    "poly_s2": (2,),
    "poly_s4": (4,),
    "poly_s8": (8,),
    "poly_s2_4": (2, 4),
    "poly_s2_4_8": (2, 4, 8),
}
ALL_SEPARATIONS = tuple(range(2, 33, 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute the frozen Phase A specificity analyses."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/phase_a"),
    )
    parser.add_argument("--random-banks", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument(
        "--recompute-cycle-universe",
        action="store_true",
    )
    return parser.parse_args()


def protocol_digest() -> str:
    path = Path(__file__).with_name("protocol_v1.json")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_cycle_universe(
    source_frame: pd.DataFrame,
    condition: str,
    primary_transform: str,
    output: Path,
    seed: int,
    recompute: bool,
) -> pd.DataFrame:
    cache_path = output / f"cycle_universe_{condition}.csv"
    if cache_path.exists() and not recompute:
        cached = pd.read_csv(cache_path)
        expected = source_frame[
            source_frame["transform"] == primary_transform
        ]
        if len(cached) == len(expected):
            return cached

    primary = source_frame[
        source_frame["transform"] == primary_transform
    ].copy()
    config = FeatureConfig()
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for row in tqdm(
        primary.itertuples(index=False),
        total=len(primary),
        desc=f"cycle universe ({condition})",
    ):
        record = ImageRecord(
            path=Path(row.path),
            split=str(row.split),
            label=str(row.label),
            generator=str(row.generator),
            group=str(row.group),
            transform=str(row.transform),
        )
        try:
            image, metadata = load_image(record, seed=seed)
            features = extract_cycle_universe(
                image,
                config,
                ALL_SEPARATIONS,
            )
            rows.append({**metadata, **features})
        except Exception as error:
            failures.append(
                {
                    "path": str(record.path),
                    "transform": record.transform,
                    "error": repr(error),
                }
            )
    if failures:
        raise RuntimeError(
            f"Cycle-universe extraction failed for {len(failures)} rows: "
            f"{failures[:2]}"
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(cache_path, index=False)
    return frame


def analyze_polyphase(
    frame: pd.DataFrame,
    primary_transform: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    scored_frames: list[pd.DataFrame] = []
    bank_names: list[str] = []
    for bank_name, scales in POLYPHASE_BANKS.items():
        names = polyphase_feature_names(frame, scales)
        _, scored = score_bank(
            frame,
            primary_transform,
            names,
            bank_name,
            two_sided=True,
        )
        scored_frames.append(scored)
        bank_names.append(bank_name)
    _, psd_scored = score_bank(
        frame,
        primary_transform,
        psd_feature_names(frame),
        "psd",
        two_sided=True,
    )
    scored_frames.append(psd_scored)
    bank_names.append("psd")
    scored = merge_scored_frames(scored_frames)
    score_columns = [f"score_{bank}" for bank in bank_names]
    bootstrap = hierarchical_bootstrap(
        scored,
        score_columns,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    summaries = summarize_with_bootstrap(scored, bank_names, bootstrap)
    comparisons: dict[str, object] = {}
    for bank_name in POLYPHASE_BANKS:
        comparison = paired_bootstrap_difference(
            bootstrap,
            bank_name,
            "psd",
        )
        for metric, key in (
            ("pooled", "pooled_auroc"),
            ("macro", "macro_generator_auroc"),
            ("worst", "worst_generator_auroc"),
        ):
            comparison[metric]["observed_difference"] = float(
                summaries[bank_name][key] - summaries["psd"][key]
            )
        comparisons[f"{bank_name}_minus_psd"] = comparison

    increments = {}
    for name, first, second in (
        ("delta_plus4", "poly_s2_4", "poly_s2"),
        ("delta_plus8", "poly_s2_4_8", "poly_s2_4"),
    ):
        difference = paired_bootstrap_difference(bootstrap, first, second)
        for metric, key in (
            ("pooled", "pooled_auroc"),
            ("macro", "macro_generator_auroc"),
            ("worst", "worst_generator_auroc"),
        ):
            difference[metric]["observed_difference"] = float(
                summaries[first][key] - summaries[second][key]
            )
        increments[name] = difference
    return (
        {
            "banks": summaries,
            "comparisons": comparisons,
            "increments": increments,
        },
        scored,
    )


def analyze_cycle_specificity(
    frame: pd.DataFrame,
    primary_transform: str,
    n_random_banks: int,
    n_bootstrap: int,
    seed: int,
    output: Path,
    condition: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    arch_names = cycle_feature_names(ARCHITECTURE_SEPARATIONS)
    _, arch_scored = score_bank(
        frame,
        primary_transform,
        arch_names,
        "architecture",
        two_sided=False,
    )
    scored_frames = [arch_scored]
    jitter_specs = fixed_jitter_banks()
    for jitter_name, separations in jitter_specs.items():
        _, jitter_scored = score_bank(
            frame,
            primary_transform,
            cycle_feature_names(separations),
            jitter_name,
            two_sided=False,
        )
        scored_frames.append(jitter_scored)
    scored = merge_scored_frames(scored_frames)
    fixed_bank_names = ["architecture", *jitter_specs]
    fixed_score_columns = [f"score_{name}" for name in fixed_bank_names]
    bootstrap = hierarchical_bootstrap(
        scored,
        fixed_score_columns,
        n_bootstrap=n_bootstrap,
        seed=seed + 101,
    )
    fixed_summaries = summarize_with_bootstrap(
        scored,
        fixed_bank_names,
        bootstrap,
    )
    jitter_comparisons = {
        f"architecture_minus_{name}": paired_bootstrap_difference(
            bootstrap,
            "architecture",
            name,
        )
        for name in jitter_specs
    }
    for name in jitter_specs:
        comparison = jitter_comparisons[f"architecture_minus_{name}"]
        for metric, key in (
            ("pooled", "pooled_auroc"),
            ("macro", "macro_generator_auroc"),
            ("worst", "worst_generator_auroc"),
        ):
            comparison[metric]["observed_difference"] = float(
                fixed_summaries["architecture"][key]
                - fixed_summaries[name][key]
            )

    rng = np.random.default_rng(seed)
    random_rows: list[dict[str, object]] = []
    for bank_index in tqdm(
        range(n_random_banks),
        desc=f"matched banks ({condition})",
    ):
        separations = generate_matched_random_bank(rng)
        bank_name = f"random_{bank_index:04d}"
        _, random_scored = score_bank(
            frame,
            primary_transform,
            cycle_feature_names(separations),
            bank_name,
            two_sided=False,
        )
        summary = auc_summary(random_scored, f"score_{bank_name}")
        random_rows.append(
            {
                "bank": bank_index,
                "separations": ",".join(map(str, separations)),
                "pooled_auroc": summary["pooled_auroc"],
                "macro_generator_auroc": summary[
                    "macro_generator_auroc"
                ],
                "worst_generator_auroc": summary[
                    "worst_generator_auroc"
                ],
            }
        )
    random_frame = pd.DataFrame(random_rows)
    random_frame.to_csv(
        output / f"random_banks_{condition}.csv",
        index=False,
    )
    unique_bank_count = int(random_frame["separations"].nunique())
    unique_metric_triplet_count = int(
        random_frame[
            [
                "pooled_auroc",
                "macro_generator_auroc",
                "worst_generator_auroc",
            ]
        ]
        .drop_duplicates()
        .shape[0]
    )
    architecture = fixed_summaries["architecture"]
    percentiles = {
        metric: float(np.mean(random_frame[metric] <= architecture[metric]))
        for metric in (
            "pooled_auroc",
            "macro_generator_auroc",
            "worst_generator_auroc",
        )
    }
    random_distribution = {
        metric: {
            "median": float(random_frame[metric].median()),
            "ci95": interval(random_frame[metric].to_numpy()),
            "minimum": float(random_frame[metric].min()),
            "maximum": float(random_frame[metric].max()),
        }
        for metric in (
            "pooled_auroc",
            "macro_generator_auroc",
            "worst_generator_auroc",
        )
    }
    return (
        {
            "fixed_banks": fixed_summaries,
            "jitter_comparisons": jitter_comparisons,
            "random_bank_count": n_random_banks,
            "unique_random_bank_count": unique_bank_count,
            "unique_random_metric_triplet_count": unique_metric_triplet_count,
            "random_sampling_note": (
                "The frozen finite universe contains 72 valid bank "
                "specifications. The 1000 seeded draws sample this universe "
                "with replacement, so repeated specifications are expected."
            ),
            "empirical_specificity_percentile": percentiles,
            "random_bank_distribution": random_distribution,
            "nyquist_jitter_degeneracy": (
                "For separation 32, outward +2 aliases to separation 30; "
                "p2 inward/outward jitter is not independent."
            ),
        },
        scored,
    )


def write_report(metrics: dict[str, object], output: Path) -> None:
    lines = [
        "# Frozen Phase A results",
        "",
        f"Protocol SHA-256: `{metrics['protocol_sha256']}`",
        "",
        "所有特征、数据拆分、随机频率宇宙与统计规则均在读取本结果前冻结。",
        "",
    ]
    for condition, result in metrics["conditions"].items():
        lines.extend(
            [
                f"## {condition}",
                "",
                "### Polyphase scale ablation",
                "",
                "| Bank | Pooled AUROC | Macro AUROC | Worst AUROC | Macro−PSD |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        poly = result["polyphase"]
        for bank_name, bank in poly["banks"].items():
            if bank_name == "psd":
                difference = 0.0
            else:
                difference = poly["comparisons"][
                    f"{bank_name}_minus_psd"
                ]["macro"]["observed_difference"]
            lines.append(
                f"| {bank_name} | {bank['pooled_auroc']:.3f} | "
                f"{bank['macro_generator_auroc']:.3f} | "
                f"{bank['worst_generator_auroc']:.3f} | "
                f"{difference:+.3f} |"
            )
        plus4 = poly["increments"]["delta_plus4"]["macro"]
        plus8 = poly["increments"]["delta_plus8"]["macro"]
        s8_psd = poly["comparisons"]["poly_s8_minus_psd"]["macro"]
        lines.extend(
            [
                "",
                f"- Macro Δ+4: {plus4['observed_difference']:+.3f}, "
                f"95% CI [{plus4['ci95'][0]:+.3f}, "
                f"{plus4['ci95'][1]:+.3f}]",
                f"- Macro Δ+8: {plus8['observed_difference']:+.3f}, "
                f"95% CI [{plus8['ci95'][0]:+.3f}, "
                f"{plus8['ci95'][1]:+.3f}]",
                f"- Macro poly_s8−PSD: "
                f"{s8_psd['observed_difference']:+.3f}, "
                f"95% CI [{s8_psd['ci95'][0]:+.3f}, "
                f"{s8_psd['ci95'][1]:+.3f}]",
                "",
                "### Frequency-bank specificity",
                "",
                "| Bank | Pooled AUROC | Macro AUROC | Worst AUROC |",
                "|---|---:|---:|---:|",
            ]
        )
        cycle = result["cycle_specificity"]
        for bank_name, bank in cycle["fixed_banks"].items():
            lines.append(
                f"| {bank_name} | {bank['pooled_auroc']:.3f} | "
                f"{bank['macro_generator_auroc']:.3f} | "
                f"{bank['worst_generator_auroc']:.3f} |"
            )
        percentile = cycle["empirical_specificity_percentile"]
        inward = cycle["jitter_comparisons"][
            "architecture_minus_jitter_inward"
        ]["macro"]
        outward = cycle["jitter_comparisons"][
            "architecture_minus_jitter_outward"
        ]["macro"]
        lines.extend(
            [
                "",
                f"- Macro architecture−inward jitter: "
                f"{inward['observed_difference']:+.3f}, "
                f"95% CI [{inward['ci95'][0]:+.3f}, "
                f"{inward['ci95'][1]:+.3f}]",
                f"- Macro architecture−outward jitter: "
                f"{outward['observed_difference']:+.3f}, "
                f"95% CI [{outward['ci95'][0]:+.3f}, "
                f"{outward['ci95'][1]:+.3f}]",
                "- Architecture-bank empirical specificity percentile:",
                f"  - pooled: {100 * percentile['pooled_auroc']:.1f}%",
                "  - macro-generator: "
                f"{100 * percentile['macro_generator_auroc']:.1f}%",
                f"  - worst-generator: "
                f"{100 * percentile['worst_generator_auroc']:.1f}%",
                "- These are empirical percentiles inside the frozen matched "
                "frequency universe, not mechanism p-values.",
                f"- Random-bank audit: {cycle['random_bank_count']} seeded "
                f"draws, {cycle['unique_random_bank_count']} unique bank "
                "specifications, "
                f"{cycle['unique_random_metric_triplet_count']} unique metric "
                "triplets.",
                f"- {cycle['random_sampling_note']}",
                f"- {cycle['nyquist_jitter_degeneracy']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Decision boundary",
            "",
            "1. **Polyphase MAE remains rejected.** The s=8 component drives "
            "the apparent gain, but every Polyphase−PSD macro confidence "
            "interval includes zero. The alignment of s=8 with JPEG's 8×8 "
            "grid is a dominant alternative explanation.",
            "2. **The native signal is frequency-localized but not yet "
            "decoder-specific.** Its architecture bank is above the frozen "
            "random universe and both ±2-bin jitter banks, but this evidence "
            "weakens after common JPEG95 output encoding.",
            "3. **Proceed only to Phase B Stage-frequency mapping.** This is "
            "a mechanism-discovery go, not an acute-AA intervention or a "
            "detector claim.",
            "",
            "Pooled and macro AUROC coincide here because every fake "
            "generator contributes the same number of test images.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def save_plot(metrics: dict[str, object], output: Path) -> None:
    conditions = list(metrics["conditions"])
    figure, axes = plt.subplots(
        len(conditions),
        2,
        figsize=(11.5, 4.1 * len(conditions)),
        squeeze=False,
    )
    for row, condition in enumerate(conditions):
        result = metrics["conditions"][condition]
        poly = result["polyphase"]["banks"]
        names = list(POLYPHASE_BANKS) + ["psd"]
        values = [poly[name]["macro_generator_auroc"] for name in names]
        axes[row, 0].bar(names, values, color="#4C78A8")
        axes[row, 0].axhline(0.5, color="black", linewidth=1, linestyle="--")
        axes[row, 0].set_ylim(0.35, 0.9)
        axes[row, 0].set_title(f"{condition}: macro AUROC")
        axes[row, 0].tick_params(axis="x", rotation=35)
        axes[row, 0].grid(axis="y", alpha=0.25)

        random_path = output / f"random_banks_{condition}.csv"
        random_frame = pd.read_csv(random_path)
        architecture = result["cycle_specificity"]["fixed_banks"][
            "architecture"
        ]["macro_generator_auroc"]
        inward = result["cycle_specificity"]["fixed_banks"][
            "jitter_inward"
        ]["macro_generator_auroc"]
        outward = result["cycle_specificity"]["fixed_banks"][
            "jitter_outward"
        ]["macro_generator_auroc"]
        axes[row, 1].hist(
            random_frame["macro_generator_auroc"],
            bins=30,
            color="#A0CBE8",
            edgecolor="white",
        )
        axes[row, 1].axvline(
            architecture,
            color="#E45756",
            linewidth=2,
            label="architecture",
        )
        axes[row, 1].axvline(
            inward,
            color="#54A24B",
            linewidth=1.5,
            label="jitter inward",
        )
        axes[row, 1].axvline(
            outward,
            color="#F2CF5B",
            linewidth=1.5,
            label="jitter outward",
        )
        axes[row, 1].set_title(f"{condition}: matched random banks")
        axes[row, 1].set_xlabel("macro-generator AUROC")
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "phase_a_summary.png", dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    metrics: dict[str, object] = {
        "protocol_sha256": protocol_digest(),
        "random_banks": args.random_banks,
        "hierarchical_bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
        "conditions": {},
    }
    for condition, config in CONDITIONS.items():
        source_path = Path(__file__).parent / config["features"]
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        source_frame = pd.read_csv(source_path)
        primary_transform = str(config["primary_transform"])
        polyphase, polyphase_scored = analyze_polyphase(
            source_frame,
            primary_transform,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
        )
        polyphase_scored.to_csv(
            args.output / f"polyphase_scores_{condition}.csv",
            index=False,
        )
        cycle_frame = ensure_cycle_universe(
            source_frame,
            condition,
            primary_transform,
            args.output,
            args.seed,
            args.recompute_cycle_universe,
        )
        specificity, cycle_scored = analyze_cycle_specificity(
            cycle_frame,
            primary_transform,
            n_random_banks=args.random_banks,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            output=args.output,
            condition=condition,
        )
        cycle_scored.to_csv(
            args.output / f"cycle_scores_{condition}.csv",
            index=False,
        )
        metrics["conditions"][condition] = {
            "polyphase": polyphase,
            "cycle_specificity": specificity,
        }
    metrics["runtime_seconds"] = time.perf_counter() - started
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(metrics, args.output)
    save_plot(metrics, args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
