"""Retrospective real-only audit of two-sided score geometry.

This script reads only already-extracted score CSVs.  It fits every marginal
CDF and every covariance on real branch-fit data, fixes a worst-source real
threshold on a disjoint calibration split, and opens development fake scores
only for candidates that pass the heldout-real gate.

The analysis is exploratory: the parent visual/frequency representations were
already inspected on historical GenImage and Chameleon blocks.  No result from
this script is a fresh zero-shot claim.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class Candidate:
    name: str
    columns: tuple[str, ...]


CANDIDATES = (
    Candidate("A_visual_local_1d", ("visual_local_distance",)),
    Candidate(
        "A_visual_copula_2d",
        ("visual_global_distance", "visual_local_distance"),
    ),
    Candidate(
        "A_frequency_copula_2d",
        ("frequency_parallel_mean", "frequency_perp_mean"),
    ),
    Candidate(
        "A_vf_copula_4d",
        (
            "visual_global_distance",
            "visual_local_distance",
            "frequency_parallel_mean",
            "frequency_perp_mean",
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parent-dir",
        type=Path,
        default=Path("outputs/realonly_visual_frequency_union"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/realonly_two_sided_copula_retro"),
    )
    return parser.parse_args()


class AccessLedger:
    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def read_csv(self, path: Path, stage: str) -> pd.DataFrame:
        self.rows.append({"path": str(path.resolve()), "stage": stage})
        return pd.read_csv(path)


class EmpiricalGaussianCopula:
    def __init__(self, columns: Iterable[str]) -> None:
        self.columns = tuple(columns)
        self.sorted_: dict[str, np.ndarray] = {}
        self.location_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    @staticmethod
    def _normal_scores(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        ranks = np.searchsorted(reference, values, side="right")
        u = (ranks.astype(np.float64) + 0.5) / (len(reference) + 1.0)
        u = np.clip(u, 0.5 / (len(reference) + 1.0), 1.0 - 0.5 / (len(reference) + 1.0))
        return norm.ppf(u)

    def fit(self, frame: pd.DataFrame) -> "EmpiricalGaussianCopula":
        z_columns: list[np.ndarray] = []
        for column in self.columns:
            values = frame[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite fit values in {column}")
            reference = np.sort(values)
            self.sorted_[column] = reference
            z_columns.append(self._normal_scores(values, reference))
        z = np.column_stack(z_columns)
        if z.shape[1] == 1:
            self.location_ = np.array([float(np.mean(z[:, 0]))], dtype=np.float64)
            variance = max(float(np.var(z[:, 0], ddof=1)), 1e-8)
            self.precision_ = np.array([[1.0 / variance]], dtype=np.float64)
        else:
            model = LedoitWolf().fit(z)
            self.location_ = model.location_.astype(np.float64, copy=True)
            self.precision_ = model.precision_.astype(np.float64, copy=True)
        return self

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self.location_ is None or self.precision_ is None:
            raise RuntimeError("Copula must be fitted before scoring")
        z = np.column_stack(
            [
                self._normal_scores(
                    frame[column].to_numpy(dtype=np.float64), self.sorted_[column]
                )
                for column in self.columns
            ]
        )
        centered = z - self.location_
        return np.einsum("ni,ij,nj->n", centered, self.precision_, centered)


def higher_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="higher"))


def source_worst_threshold(frame: pd.DataFrame, score: str) -> tuple[float, dict[str, float]]:
    thresholds = {
        source: higher_quantile(group[score].to_numpy(dtype=np.float64), 0.95)
        for source, group in frame.groupby("source", sort=True)
    }
    return max(thresholds.values()), thresholds


def fpr_summary(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, object]:
    by_source = {
        source: float(np.mean(group[score].to_numpy(dtype=np.float64) > threshold))
        for source, group in frame.groupby("source", sort=True)
    }
    return {
        "overall": float(np.mean(frame[score].to_numpy(dtype=np.float64) > threshold)),
        "by_source": by_source,
        "maximum_source": max(by_source.values()),
    }


def auc_summary(frame: pd.DataFrame, score: str) -> dict[str, object]:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    result: dict[str, object] = {"overall_auroc": float(roc_auc_score(labels, values))}
    if "generator" in frame.columns:
        real = frame.loc[labels == 0]
        per_generator: dict[str, float] = {}
        fake = frame.loc[labels == 1]
        for generator, group in fake.groupby("generator", sort=True):
            pair = pd.concat([real, group], ignore_index=True)
            pair_labels = pair["label"].astype(str).str.lower().eq("fake").astype(int)
            per_generator[str(generator)] = float(
                roc_auc_score(pair_labels, pair[score].to_numpy(dtype=np.float64))
            )
        if per_generator:
            result["by_generator_auroc"] = per_generator
            result["macro_auroc"] = float(np.mean(list(per_generator.values())))
            result["minimum_generator_auroc"] = float(min(per_generator.values()))
    return result


def post_score_loso(
    branch_fit: pd.DataFrame,
    calibration: pd.DataFrame,
    heldout: pd.DataFrame,
    candidate: Candidate,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for source in sorted(heldout["source"].unique()):
        fit_fold = branch_fit.loc[branch_fit["source"].ne(source)].reset_index(drop=True)
        calibration_fold = calibration.loc[calibration["source"].ne(source)].copy()
        test_fold = heldout.loc[heldout["source"].eq(source)].copy()
        model = EmpiricalGaussianCopula(candidate.columns).fit(fit_fold)
        score = candidate.name
        calibration_fold[score] = model.score(calibration_fold)
        test_fold[score] = model.score(test_fold)
        threshold, _ = source_worst_threshold(calibration_fold, score)
        result[str(source)] = float(
            np.mean(test_fold[score].to_numpy(dtype=np.float64) > threshold)
        )
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger = AccessLedger()

    branch_fit = ledger.read_csv(
        args.parent_dir / "real_branch_fit_scores.csv", "real_branch_fit"
    )
    calibration = ledger.read_csv(
        args.parent_dir / "real_calibration_scores.csv", "real_threshold_calibration"
    )
    heldout = ledger.read_csv(
        args.parent_dir / "real_heldout_scores.csv", "real_heldout_gate"
    )

    real_metrics: dict[str, object] = {}
    models: dict[str, EmpiricalGaussianCopula] = {}
    passing: list[Candidate] = []
    for candidate in CANDIDATES:
        model = EmpiricalGaussianCopula(candidate.columns).fit(branch_fit)
        models[candidate.name] = model
        calibration[candidate.name] = model.score(calibration)
        heldout[candidate.name] = model.score(heldout)
        threshold, source_thresholds = source_worst_threshold(
            calibration, candidate.name
        )
        fpr = fpr_summary(heldout, candidate.name, threshold)
        loso = post_score_loso(branch_fit, calibration, heldout, candidate)
        passed = bool(
            fpr["overall"] <= 0.05
            and fpr["maximum_source"] <= 0.10
            and max(loso.values()) <= 0.10
        )
        if passed:
            passing.append(candidate)
        real_metrics[candidate.name] = {
            "columns": list(candidate.columns),
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
            "post_score_loso_fpr": loso,
            "passed": passed,
        }

    real_snapshot = list(ledger.rows)
    (args.output_dir / "real_gate.json").write_text(
        json.dumps(
            {
                "all_candidates": real_metrics,
                "passing_candidates": [candidate.name for candidate in passing],
                "access_ledger": real_snapshot,
                "new_image_reads": 0,
                "claim": "retrospective development only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    calibration.to_csv(args.output_dir / "real_calibration_scores.csv", index=False)
    heldout.to_csv(args.output_dir / "real_heldout_scores.csv", index=False)

    development: dict[str, object] = {}
    if passing:
        datasets = {
            "genimage": ledger.read_csv(
                args.parent_dir / "genimage_scores.csv", "development_after_real_gate"
            ),
            "chameleon_a_historical": ledger.read_csv(
                args.parent_dir / "chameleon_a_scores.csv",
                "historical_development_after_real_gate",
            ),
            "chameleon_b_historical": ledger.read_csv(
                args.parent_dir / "chameleon_b_scores.csv",
                "historical_development_after_real_gate",
            ),
        }
        datasets["chameleon_combined_historical"] = pd.concat(
            [datasets["chameleon_a_historical"], datasets["chameleon_b_historical"]],
            ignore_index=True,
        )
        for dataset_name, frame in datasets.items():
            output = frame.copy()
            dataset_metrics: dict[str, object] = {}
            for candidate in passing:
                output[candidate.name] = models[candidate.name].score(output)
                threshold = float(real_metrics[candidate.name]["threshold"])
                summary = auc_summary(output, candidate.name)
                labels = output["label"].astype(str).str.lower()
                summary["real_fpr"] = float(
                    np.mean(
                        output.loc[labels.eq("real"), candidate.name].to_numpy(
                            dtype=np.float64
                        )
                        > threshold
                    )
                )
                summary["fake_tpr"] = float(
                    np.mean(
                        output.loc[labels.eq("fake"), candidate.name].to_numpy(
                            dtype=np.float64
                        )
                        > threshold
                    )
                )
                dataset_metrics[candidate.name] = summary
            development[dataset_name] = dataset_metrics
            output.to_csv(args.output_dir / f"{dataset_name}_scores.csv", index=False)

    payload = {
        "real_gate": real_metrics,
        "development": development,
        "access_ledger": ledger.rows,
        "new_image_reads": 0,
        "fresh_zero_shot_claim": False,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# Real-only two-sided copula retrospective",
        "",
        "All marginal CDFs, covariances, and thresholds use real data only. "
        "The parent representations and historical test blocks were already development data; "
        "these values are not fresh confirmation.",
        "",
        "## Real gate",
        "",
    ]
    for name, values in real_metrics.items():
        fpr = values["heldout_fpr"]
        lines.append(
            f"- `{name}`: pass={values['passed']}, heldout overall/max-source "
            f"FPR={fpr['overall']:.4f}/{fpr['maximum_source']:.4f}, "
            f"max post-score LOSO={max(values['post_score_loso_fpr'].values()):.4f}."
        )
    if development:
        lines.extend(["", "## Development evidence", ""])
        for dataset_name, values in development.items():
            for name, metric in values.items():
                suffix = ""
                if "macro_auroc" in metric:
                    suffix = (
                        f", macro/min={metric['macro_auroc']:.4f}/"
                        f"{metric['minimum_generator_auroc']:.4f}"
                    )
                lines.append(
                    f"- `{dataset_name}` / `{name}`: AUROC={metric['overall_auroc']:.4f}"
                    f"{suffix}, fixed-threshold FPR/TPR={metric['real_fpr']:.4f}/"
                    f"{metric['fake_tpr']:.4f}."
                )
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
