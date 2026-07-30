from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from cyclo_pilot.data import (
    add_control_records,
    build_quick_protocol,
    load_image,
)
from cyclo_pilot.features import FeatureConfig, extract_features
from cyclo_pilot.stats import evaluate_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast, no-training cyclostationarity mechanism pilot."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\Genimage-Tiny"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/quick_pilot"),
    )
    parser.add_argument(
        "--real-source",
        default="imagenet_ai_0419_biggan",
        help="Canonical source used once for duplicated ImageNet real images.",
    )
    parser.add_argument("--real-discovery", type=int, default=48)
    parser.add_argument("--real-calibration", type=int, default=48)
    parser.add_argument("--real-test", type=int, default=48)
    parser.add_argument("--fake-per-generator", type=int, default=24)
    parser.add_argument("--control-per-group", type=int, default=4)
    parser.add_argument(
        "--primary-transform",
        default="native",
        choices=["native", "jpeg95", "resize75", "phase_scramble"],
        help="Frozen transform applied to discovery, calibration, and test.",
    )
    parser.add_argument(
        "--controls",
        nargs="*",
        default=["jpeg95", "resize75", "phase_scramble"],
        choices=["jpeg95", "resize75", "phase_scramble"],
    )
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--max-windows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Debug-only cap after protocol construction; zero means no cap.",
    )
    return parser.parse_args()


def save_plot(
    scored: pd.DataFrame,
    output: Path,
    primary_transform: str,
) -> None:
    score_columns = [
        c for c in scored.columns if c.startswith("score_")
    ]
    if not score_columns:
        return
    native = scored[scored["transform"] == primary_transform]
    n_columns = min(3, len(score_columns))
    n_rows = int(np.ceil(len(score_columns) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4.8 * n_columns, 3.9 * n_rows),
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for axis, column in zip(flat_axes, score_columns):
        groups = []
        labels = []
        real = native[native["label"] == "real"][column].dropna()
        groups.append(real)
        labels.append("real")
        for generator, subset in native[native["label"] == "fake"].groupby(
            "generator"
        ):
            groups.append(subset[column].dropna())
            labels.append(generator)
        axis.boxplot(groups, tick_labels=labels, showfliers=False)
        axis.tick_params(axis="x", rotation=55, labelsize=8)
        axis.set_title(column.replace("score_", ""))
        axis.set_ylabel("max robust z")
        axis.grid(axis="y", alpha=0.25)
    for axis in flat_axes[len(score_columns):]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "score_distributions.png", dpi=180)
    plt.close(figure)


def write_report(
    metrics: dict,
    frame: pd.DataFrame,
    elapsed: float,
    output: Path,
    primary_transform: str,
) -> None:
    lines = [
        "# Cyclostationarity quick pilot",
        "",
        "该报告由解析特征脚本自动生成；没有训练 MAE 或真假分类器。",
        "",
        "## Protocol",
        "",
        f"- Total processed rows: {len(frame)}",
        f"- Runtime: {elapsed:.1f} seconds",
        f"- Primary transform: `{primary_transform}`",
        "- Native-resolution decoding; no resize in the primary condition",
        "- Integer-grid overlapping windows; image is the calibration unit",
        "- Real discovery, real calibration, and test are disjoint",
        "- Feature normalization is fitted only on discovery real images",
        "",
        "## Primary results",
        "",
        "| Bank | Features | AUROC [95% CI] | Real FPR @ p≤.05 | Fake TPR @ p≤.05 |",
        "|---|---:|---:|---:|---:|",
    ]
    for bank, result in metrics["banks"].items():
        lines.append(
            f"| {bank} | {result['n_features']} | "
            f"{result['auroc']:.3f} "
            f"[{result['auroc_ci95'][0]:.3f}, "
            f"{result['auroc_ci95'][1]:.3f}] | "
            f"{result['real_fpr_at_p05']:.3f} | "
            f"{result['fake_tpr_at_p05']:.3f} |"
        )

    lines.extend(["", "## Per-generator cycle result", ""])
    cycle = metrics["banks"].get("cycle_arch", {})
    if cycle:
        lines.extend(
            [
                "| Generator | N | AUROC | TPR @ p≤.05 | Median score |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for generator, result in cycle["per_generator"].items():
            lines.append(
                f"| {generator} | {result['n']} | "
                f"{result['auroc']:.3f} | "
                f"{result['tpr_at_p05']:.3f} | "
                f"{result['median_score']:.3f} |"
            )

    lines.extend(["", "## Control conditions", ""])
    if not metrics["controls"]:
        lines.append("No transformed controls were run.")
    else:
        lines.extend(
            [
                "| Transform | Label | Bank | N | Flag rate @ p≤.05 |",
                "|---|---|---|---:|---:|",
            ]
        )
        for transform, labels in metrics["controls"].items():
            for label, banks in labels.items():
                if label == "comparison":
                    continue
                for bank, result in banks.items():
                    lines.append(
                        f"| {transform} | {label} | {bank} | "
                        f"{result['n']} | {result['flag_rate_p05']:.3f} |"
                    )

    lines.extend(["", "## Paired AUROC comparisons", ""])
    lines.extend(
        [
            "| Difference | Estimate | 95% bootstrap CI |",
            "|---|---:|---:|",
        ]
    )
    for name, result in metrics["comparisons"].items():
        lines.append(
            f"| {name} | {result['auroc_difference']:.3f} | "
            f"[{result['ci95'][0]:.3f}, {result['ci95'][1]:.3f}] |"
        )

    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- A high native AUROC is not causal evidence; codec/source confounds remain possible.",
            "- Phase scrambling is only a PSD-preserving sensitivity control.",
            "- `cycle_control` should not systematically dominate `cycle_arch`; if it does, the signal is probably broad content coupling rather than architecture-motivated periodicity.",
            "- The mechanism gate still requires paired standard/antialiased decoders.",
            "- Do not tune the feature bank on calibration or test results.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = FeatureConfig(
        window_size=args.window_size,
        stride=args.stride,
        max_windows=args.max_windows,
    )
    records = build_quick_protocol(
        root=args.data_root,
        real_source=args.real_source,
        n_real_discovery=args.real_discovery,
        n_real_calibration=args.real_calibration,
        n_real_test=args.real_test,
        n_fake_per_generator=args.fake_per_generator,
        seed=args.seed,
        window_size=args.window_size,
        stride=args.stride,
    )
    if args.primary_transform != "native":
        records = [
            replace(record, transform=args.primary_transform)
            for record in records
        ]
    records = add_control_records(
        records,
        controls=args.controls,
        per_group=args.control_per_group,
    )
    if args.limit:
        records = records[: args.limit]

    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for record in tqdm(records, desc="analytic features"):
        try:
            image, metadata = load_image(record, seed=args.seed)
            features = extract_features(image, config)
            rows.append({**metadata, **features})
        except Exception as error:
            failures.append(
                {
                    "path": str(record.path),
                    "transform": record.transform,
                    "error": repr(error),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No images processed successfully: {failures[:3]}")
    frame.to_csv(args.output / "features.csv", index=False)
    (args.output / "failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    scored, metrics = evaluate_scores(
        frame,
        primary_transform=args.primary_transform,
    )
    scored.to_csv(args.output / "scores.csv", index=False)
    elapsed = time.perf_counter() - started
    metrics["runtime_seconds"] = elapsed
    metrics["environment"] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    metrics["data_audit"] = {
        "formats": dict(Counter(frame["original_format"])),
        "formats_by_label": {
            label: dict(Counter(subset["original_format"]))
            for label, subset in frame.groupby("label")
        },
        "sizes": {
            f"{width}x{height}": int(count)
            for (width, height), count in Counter(
                zip(frame["original_width"], frame["original_height"])
            ).most_common()
        },
        "failed": len(failures),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_plot(scored, args.output, args.primary_transform)
    write_report(
        metrics,
        frame,
        elapsed,
        args.output,
        args.primary_transform,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
