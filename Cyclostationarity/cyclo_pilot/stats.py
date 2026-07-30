from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class RealReference:
    feature_names: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    two_sided: bool = False

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame.loc[:, self.feature_names].to_numpy(dtype=np.float64)
        robust_z = (values - self.center) / self.scale
        if self.two_sided:
            robust_z = np.abs(robust_z)
        return np.max(robust_z, axis=1)


def fit_real_reference(
    frame: pd.DataFrame,
    feature_names: list[str],
    min_scale: float = 1e-6,
    two_sided: bool = False,
) -> RealReference:
    values = frame.loc[:, feature_names].to_numpy(dtype=np.float64)
    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0)
    scale = np.maximum(1.4826 * mad, min_scale)
    return RealReference(tuple(feature_names), center, scale, two_sided)


def conformal_pvalues(
    calibration_scores: np.ndarray,
    test_scores: np.ndarray,
) -> np.ndarray:
    calibration = np.asarray(calibration_scores, dtype=np.float64)
    test = np.asarray(test_scores, dtype=np.float64)
    return (
        1.0
        + np.sum(
            calibration[None, :] >= test[:, None],
            axis=1,
        )
    ) / (calibration.size + 1.0)


def bootstrap_auc_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 20260728,
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled = np.concatenate(
            [
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            ]
        )
        aucs[index] = roc_auc_score(labels[sampled], scores[sampled])
    low, high = np.quantile(aucs, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_auc_difference_ci(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 20260728,
) -> tuple[float, float, float]:
    labels = np.asarray(labels, dtype=int)
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    rng = np.random.default_rng(seed)
    differences = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled = np.concatenate(
            [
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            ]
        )
        differences[index] = (
            roc_auc_score(labels[sampled], first[sampled])
            - roc_auc_score(labels[sampled], second[sampled])
        )
    low, high = np.quantile(differences, [0.025, 0.975])
    observed = roc_auc_score(labels, first) - roc_auc_score(labels, second)
    return float(observed), float(low), float(high)


def feature_banks(frame: pd.DataFrame) -> dict[str, list[str]]:
    columns = list(frame.columns)
    banks = {
        "cycle_arch": [
            c for c in columns
            if c.startswith("cyc_arch_") and c.endswith("_rgb_q90mean")
        ],
        "cycle_control": [
            c for c in columns
            if c.startswith("cyc_control_") and c.endswith("_rgb_q90mean")
        ],
        "polyphase": [
            c for c in columns
            if c.startswith("poly_") and c.endswith("_ratio")
        ],
        "psd": [c for c in columns if c.startswith("psd_")],
        "neighbor": [
            c for c in columns
            if c.startswith("neighbor_") and c != "neighbor_residual_var"
        ],
    }
    banks["cycle_joint"] = (
        banks["cycle_arch"]
        + [
            c for c in columns
            if c.startswith("phase_arch_") and c.endswith("_rho_mean")
        ]
        + banks["polyphase"]
    )
    return banks


def evaluate_scores(
    frame: pd.DataFrame,
    primary_transform: str = "native",
) -> tuple[pd.DataFrame, dict]:
    discovery = frame[
        (frame["split"] == "discovery_real")
        & (frame["transform"] == primary_transform)
    ]
    calibration = frame[
        (frame["split"] == "calibration_real")
        & (frame["transform"] == primary_transform)
    ]
    test = frame[
        frame["split"].isin(["test_real", "test_fake"])
        & (frame["transform"] == primary_transform)
    ].copy()
    if discovery.empty or calibration.empty or test.empty:
        raise ValueError("Discovery, calibration, and test rows are required")

    banks = feature_banks(frame)
    one_sided_banks = {"cycle_arch", "cycle_control"}
    references: dict[str, RealReference] = {}
    for bank_name, names in banks.items():
        if not names:
            continue
        reference = fit_real_reference(
            discovery,
            names,
            two_sided=bank_name not in one_sided_banks,
        )
        references[bank_name] = reference
        calibration_scores = reference.score(calibration)
        test[f"score_{bank_name}"] = reference.score(test)
        test[f"p_{bank_name}"] = conformal_pvalues(
            calibration_scores,
            test[f"score_{bank_name}"].to_numpy(),
        )

    metrics: dict[str, object] = {
        "counts": {
            "discovery_real": int(len(discovery)),
            "calibration_real": int(len(calibration)),
            "test_real": int(np.sum(test["label"] == "real")),
            "test_fake": int(np.sum(test["label"] == "fake")),
        },
        "banks": {},
    }
    labels = (test["label"] == "fake").astype(int).to_numpy()
    for bank_name in references:
        score = test[f"score_{bank_name}"].to_numpy()
        auc = float(roc_auc_score(labels, score))
        real_mask = test["label"] == "real"
        fake_mask = ~real_mask
        pvalues = test[f"p_{bank_name}"].to_numpy()
        bank_metrics = {
            "n_features": len(references[bank_name].feature_names),
            "auroc": auc,
            "auroc_ci95": bootstrap_auc_ci(labels, score),
            "real_fpr_at_p05": float(np.mean(pvalues[real_mask] <= 0.05)),
            "fake_tpr_at_p05": float(np.mean(pvalues[fake_mask] <= 0.05)),
            "median_real_score": float(np.median(score[real_mask])),
            "median_fake_score": float(np.median(score[fake_mask])),
            "per_generator": {},
        }
        for generator, subset in test[fake_mask].groupby("generator"):
            generator_score = subset[f"score_{bank_name}"].to_numpy()
            generator_p = subset[f"p_{bank_name}"].to_numpy()
            combined_labels = np.concatenate(
                [
                    np.zeros(int(np.sum(real_mask))),
                    np.ones(len(subset)),
                ]
            )
            combined_scores = np.concatenate(
                [score[real_mask], generator_score]
            )
            bank_metrics["per_generator"][generator] = {
                "n": int(len(subset)),
                "auroc": float(
                    roc_auc_score(combined_labels, combined_scores)
                ),
                "tpr_at_p05": float(np.mean(generator_p <= 0.05)),
                "median_score": float(np.median(generator_score)),
            }
        metrics["banks"][bank_name] = bank_metrics

    controls = frame[
        frame["split"].isin(["test_real", "test_fake"])
        & (frame["transform"] != primary_transform)
    ].copy()
    metrics["controls"] = {}
    if references and not controls.empty:
        for bank_name, reference in references.items():
            controls[f"score_{bank_name}"] = reference.score(controls)
            calibration_scores = reference.score(calibration)
            controls[f"p_{bank_name}"] = conformal_pvalues(
                calibration_scores,
                controls[f"score_{bank_name}"].to_numpy(),
            )
        for (transform, label), subset in controls.groupby(
            ["transform", "label"]
        ):
            metrics["controls"].setdefault(transform, {})[label] = {
                bank_name: {
                    "n": int(len(subset)),
                    "median_score": float(
                        np.median(subset[f"score_{bank_name}"])
                    ),
                    "flag_rate_p05": float(
                        np.mean(subset[f"p_{bank_name}"] <= 0.05)
                    ),
                }
                for bank_name in references
            }
        for transform, subset in controls.groupby("transform"):
            if subset["label"].nunique() < 2:
                continue
            transform_labels = (subset["label"] == "fake").astype(int)
            metrics["controls"][transform]["comparison"] = {
                bank_name: {
                    "auroc": float(
                        roc_auc_score(
                            transform_labels,
                            subset[f"score_{bank_name}"],
                        )
                    ),
                    "note": "exploratory; transformed controls are small",
                }
                for bank_name in references
            }

    metrics["comparisons"] = {}
    comparison_pairs = (
        ("cycle_arch", "cycle_control"),
        ("cycle_arch", "psd"),
        ("cycle_joint", "psd"),
    )
    for first, second in comparison_pairs:
        if first not in references or second not in references:
            continue
        observed, low, high = bootstrap_auc_difference_ci(
            labels,
            test[f"score_{first}"].to_numpy(),
            test[f"score_{second}"].to_numpy(),
        )
        metrics["comparisons"][f"{first}_minus_{second}"] = {
            "auroc_difference": observed,
            "ci95": [low, high],
        }
    scored = pd.concat([test, controls], ignore_index=True, sort=False)
    return scored, metrics
