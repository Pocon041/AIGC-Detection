from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .stats import conformal_pvalues, fit_real_reference


ARCHITECTURE_SEPARATIONS = (4, 8, 16, 32)
ORIENTATIONS = ("x", "y", "diag", "anti")
RANDOM_SEPARATION_STRATA: dict[int, tuple[int, ...]] = {
    4: (2, 6),
    8: (6, 10, 12),
    16: (12, 14, 18, 20),
    32: (24, 26, 28, 30),
}


@dataclass(frozen=True)
class BankScores:
    name: str
    features: tuple[str, ...]
    calibration_scores: np.ndarray
    test_scores: np.ndarray
    test_pvalues: np.ndarray


def cycle_feature_names(separations: Iterable[int]) -> list[str]:
    return [
        f"cycle_sep{separation}_{orientation}"
        for separation in separations
        for orientation in ORIENTATIONS
    ]


def polyphase_feature_names(
    frame: pd.DataFrame,
    scales: Iterable[int],
) -> list[str]:
    prefixes = tuple(f"poly_s{scale}_" for scale in scales)
    return sorted(
        column
        for column in frame.columns
        if column.startswith(prefixes) and column.endswith("_ratio")
    )


def psd_feature_names(frame: pd.DataFrame) -> list[str]:
    return sorted(column for column in frame.columns if column.startswith("psd_"))


def protocol_splits(
    frame: pd.DataFrame,
    primary_transform: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary = frame[frame["transform"] == primary_transform]
    discovery = primary[primary["split"] == "discovery_real"].copy()
    calibration = primary[primary["split"] == "calibration_real"].copy()
    test = primary[
        primary["split"].isin(("test_real", "test_fake"))
    ].copy()
    if discovery.empty or calibration.empty or test.empty:
        raise ValueError(
            f"Incomplete protocol for primary transform {primary_transform!r}"
        )
    if test["label"].nunique() != 2:
        raise ValueError("Test split must contain both real and fake images")
    return discovery, calibration, test


def score_bank(
    frame: pd.DataFrame,
    primary_transform: str,
    feature_names: list[str],
    name: str,
    two_sided: bool,
) -> tuple[BankScores, pd.DataFrame]:
    discovery, calibration, test = protocol_splits(
        frame,
        primary_transform,
    )
    missing = [feature for feature in feature_names if feature not in frame]
    if missing:
        raise KeyError(f"Missing {len(missing)} features for {name}: {missing[:3]}")
    reference = fit_real_reference(
        discovery,
        feature_names,
        two_sided=two_sided,
    )
    calibration_scores = reference.score(calibration)
    test_scores = reference.score(test)
    test_pvalues = conformal_pvalues(calibration_scores, test_scores)
    scored = test[
        ["path", "split", "label", "generator", "group", "transform"]
    ].copy()
    scored[f"score_{name}"] = test_scores
    scored[f"p_{name}"] = test_pvalues
    return (
        BankScores(
            name=name,
            features=tuple(feature_names),
            calibration_scores=calibration_scores,
            test_scores=test_scores,
            test_pvalues=test_pvalues,
        ),
        scored,
    )


def merge_scored_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    frames = list(frames)
    if not frames:
        raise ValueError("At least one scored frame is required")
    keys = ["path", "split", "label", "generator", "group", "transform"]
    merged = frames[0]
    for frame in frames[1:]:
        value_columns = [column for column in frame if column not in keys]
        merged = merged.merge(
            frame[keys + value_columns],
            on=keys,
            how="inner",
            validate="one_to_one",
        )
    return merged


def auc_summary(
    scored: pd.DataFrame,
    score_column: str,
) -> dict[str, object]:
    real = scored[scored["label"] == "real"]
    fake = scored[scored["label"] == "fake"]
    labels = (scored["label"] == "fake").astype(int)
    per_generator: dict[str, float] = {}
    for generator, subset in fake.groupby("generator"):
        combined_scores = np.concatenate(
            [real[score_column].to_numpy(), subset[score_column].to_numpy()]
        )
        combined_labels = np.concatenate(
            [np.zeros(len(real)), np.ones(len(subset))]
        )
        per_generator[generator] = float(
            roc_auc_score(combined_labels, combined_scores)
        )
    macro = float(np.mean(list(per_generator.values())))
    worst = float(np.min(list(per_generator.values())))
    leave_one_out = {
        generator: float(
            np.mean(
                [
                    value
                    for name, value in per_generator.items()
                    if name != generator
                ]
            )
        )
        for generator in per_generator
    }
    return {
        "pooled_auroc": float(roc_auc_score(labels, scored[score_column])),
        "macro_generator_auroc": macro,
        "worst_generator_auroc": worst,
        "per_generator_auroc": per_generator,
        "leave_one_generator_out_macro": leave_one_out,
    }


def _auc(real_scores: np.ndarray, fake_scores: np.ndarray) -> float:
    labels = np.concatenate(
        [np.zeros(len(real_scores)), np.ones(len(fake_scores))]
    )
    scores = np.concatenate([real_scores, fake_scores])
    return float(roc_auc_score(labels, scores))


def hierarchical_bootstrap(
    scored: pd.DataFrame,
    score_columns: list[str],
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Paired hierarchical bootstrap across real images and generators."""
    real = scored[scored["label"] == "real"].reset_index(drop=True)
    fake = scored[scored["label"] == "fake"].reset_index(drop=True)
    generators = tuple(sorted(fake["generator"].unique()))
    fake_indices = {
        str(generator): np.flatnonzero(
            fake["generator"].to_numpy() == generator
        )
        for generator in generators
    }
    rng = np.random.default_rng(seed)
    output = {
        column: {
            "pooled": np.empty(n_bootstrap, dtype=np.float64),
            "macro": np.empty(n_bootstrap, dtype=np.float64),
            "worst": np.empty(n_bootstrap, dtype=np.float64),
        }
        for column in score_columns
    }

    for bootstrap_index in range(n_bootstrap):
        sampled_real = rng.integers(0, len(real), size=len(real))
        sampled_generators = rng.choice(
            generators,
            size=len(generators),
            replace=True,
        )
        sampled_fake_groups: list[np.ndarray] = []
        for generator in sampled_generators:
            source = fake_indices[str(generator)]
            sampled_fake_groups.append(
                rng.choice(source, size=len(source), replace=True)
            )

        for column in score_columns:
            real_scores = real[column].to_numpy()[sampled_real]
            group_aucs: list[float] = []
            pooled_fake: list[np.ndarray] = []
            fake_values = fake[column].to_numpy()
            for group_indices in sampled_fake_groups:
                group_scores = fake_values[group_indices]
                group_aucs.append(_auc(real_scores, group_scores))
                pooled_fake.append(group_scores)
            output[column]["pooled"][bootstrap_index] = _auc(
                real_scores,
                np.concatenate(pooled_fake),
            )
            output[column]["macro"][bootstrap_index] = float(
                np.mean(group_aucs)
            )
            output[column]["worst"][bootstrap_index] = float(
                np.min(group_aucs)
            )
    return output


def interval(values: np.ndarray) -> list[float]:
    low, high = np.quantile(values, (0.025, 0.975))
    return [float(low), float(high)]


def summarize_with_bootstrap(
    scored: pd.DataFrame,
    bank_names: list[str],
    bootstrap: dict[str, dict[str, np.ndarray]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for bank in bank_names:
        score_column = f"score_{bank}"
        summary = auc_summary(scored, score_column)
        summary["hierarchical_ci95"] = {
            metric: interval(bootstrap[score_column][metric])
            for metric in ("pooled", "macro", "worst")
        }
        result[bank] = summary
    return result


def paired_bootstrap_difference(
    bootstrap: dict[str, dict[str, np.ndarray]],
    first_bank: str,
    second_bank: str,
) -> dict[str, object]:
    first = bootstrap[f"score_{first_bank}"]
    second = bootstrap[f"score_{second_bank}"]
    return {
        metric: {
            "mean_bootstrap_difference": float(
                np.mean(first[metric] - second[metric])
            ),
            "ci95": interval(first[metric] - second[metric]),
        }
        for metric in ("pooled", "macro", "worst")
    }


def generate_matched_random_bank(
    rng: np.random.Generator,
) -> tuple[int, ...]:
    selected: list[int] = []
    used_by_orientation: set[int] = set()
    # The same separations are applied to every orientation. Preventing
    # duplicates keeps the bank at exactly 4 x 4 = 16 features.
    for architecture_separation in ARCHITECTURE_SEPARATIONS:
        choices = [
            separation
            for separation in RANDOM_SEPARATION_STRATA[
                architecture_separation
            ]
            if separation not in used_by_orientation
        ]
        if not choices:
            raise RuntimeError("Random-bank strata cannot produce unique entries")
        choice = int(rng.choice(choices))
        selected.append(choice)
        used_by_orientation.add(choice)
    return tuple(selected)


def fixed_jitter_banks() -> dict[str, tuple[int, ...]]:
    return {
        "jitter_inward": (2, 6, 14, 30),
        # Separation 34 aliases to 30 for a 64-point real DFT. The final
        # component is therefore intentionally shared and marked degenerate.
        "jitter_outward": (6, 10, 18, 30),
    }
