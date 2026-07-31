from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from cyclo_pilot.csd import protocol_from_json, sha256
from run_hybrid_r0d_confirmation import load_r0, score_r0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop an R1+P3 fusion without using any Chameleon score "
            "for formula, parameter, weight, or threshold selection."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("r1_p3_fusion_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/r1_p3_fusion_v1"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    for item in protocol["parents"]:
        path = Path(str(item["path"]))
        expected = str(item["sha256"]).lower()
        actual = sha256(path).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent changed: {path}: {actual} != {expected}"
            )


def path_key(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False).str.lower()


def assert_no_chameleon(frame: pd.DataFrame, role: str) -> None:
    leaked = frame[
        path_key(frame["path"]).str.contains("chameleon", regex=False)
    ]
    if len(leaked):
        raise RuntimeError(
            f"Chameleon entered {role}: {leaked.iloc[0]['path']}"
        )


def keyed_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    right_columns: list[str],
) -> pd.DataFrame:
    first = left.copy()
    second = right[["path", *right_columns]].copy()
    first["_key"] = path_key(first["path"])
    second["_key"] = path_key(second["path"])
    if first["_key"].duplicated().any():
        raise RuntimeError("Duplicate paths in left merge frame")
    if second["_key"].duplicated().any():
        raise RuntimeError("Duplicate paths in right merge frame")
    merged = first.merge(
        second.drop(columns="path"),
        on="_key",
        how="left",
        validate="one_to_one",
    )
    if merged[right_columns].isna().any().any():
        missing = merged.loc[
            merged[right_columns].isna().any(axis=1), "path"
        ].iloc[0]
        raise RuntimeError(f"Missing paired score for {missing}")
    return merged.drop(columns="_key")


def robust_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, 1e-6)


def standardized(
    frame: pd.DataFrame,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    values = frame[["R1", "S_P3"]].to_numpy(np.float64)
    return np.clip(
        (values - center[None, :]) / scale[None, :], -8.0, 8.0
    )


def score_fixed(
    name: str,
    z: np.ndarray,
    candidates: dict[str, dict[str, object]],
) -> np.ndarray:
    candidate = candidates[name]
    kind = str(candidate["kind"])
    if kind == "r1":
        return z[:, 0]
    if kind == "p3":
        return z[:, 1]
    if kind == "linear":
        alpha = float(candidate["alpha"])
        return (1.0 - alpha) * z[:, 0] + alpha * z[:, 1]
    if kind == "soft_or":
        tau = float(candidate["tau"])
        return (
            tau * np.logaddexp(z[:, 0] / tau, z[:, 1] / tau)
            - tau * math.log(2.0)
        )
    if kind == "max":
        return np.maximum(z[:, 0], z[:, 1])
    raise ValueError(f"{name} is not a fixed candidate")


def balanced_logistic(
    z: np.ndarray,
    y: np.ndarray,
    l2: float,
) -> dict[str, object]:
    y = np.asarray(y, dtype=np.float64)
    n0 = float(np.sum(y == 0))
    n1 = float(np.sum(y == 1))
    if n0 == 0 or n1 == 0:
        raise RuntimeError("Positive logistic requires both classes")
    sample_weight = np.where(y == 0, 0.5 / n0, 0.5 / n1)

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = parameters[0]
        weight = parameters[1:]
        logit = intercept + z @ weight
        value = np.sum(
            sample_weight * (np.logaddexp(0.0, logit) - y * logit)
        )
        value += 0.5 * l2 * float(weight @ weight)
        difference = sample_weight * (expit(logit) - y)
        gradient = np.concatenate(
            (
                np.asarray([np.sum(difference)]),
                z.T @ difference + l2 * weight,
            )
        )
        return float(value), gradient

    result = minimize(
        objective,
        x0=np.asarray([0.0, 0.5, 0.5], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=((None, None), (0.0, None), (0.0, None)),
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Positive logistic failed: {result.message}")
    return {
        "intercept": float(result.x[0]),
        "weight": result.x[1:].tolist(),
        "l2": float(l2),
        "objective": float(result.fun),
    }


def score_logistic(z: np.ndarray, model: dict[str, object]) -> np.ndarray:
    return float(model["intercept"]) + z @ np.asarray(
        model["weight"], dtype=np.float64
    )


def auc_fast(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = int(np.sum(labels == 1))
    negative = int(np.sum(labels == 0))
    if positive == 0 or negative == 0:
        raise RuntimeError("AUROC requires both classes")
    ranks = rankdata(scores, method="average")
    return float(
        (
            np.sum(ranks[labels == 1])
            - positive * (positive + 1) / 2.0
        )
        / (positive * negative)
    )


def candidate_definitions(
    protocol: dict[str, object],
) -> dict[str, dict[str, object]]:
    config = protocol["selection"]["candidates"]
    output: dict[str, dict[str, object]] = {
        "R1": {"kind": "r1", "complexity": 0},
        "P3": {"kind": "p3", "complexity": 0},
    }
    for alpha in config["linear_alphas"]:
        output[f"linear_a{float(alpha):.2f}"] = {
            "kind": "linear",
            "alpha": float(alpha),
            "complexity": 1,
        }
    for tau in config["soft_or_taus"]:
        output[f"soft_or_t{float(tau):g}"] = {
            "kind": "soft_or",
            "tau": float(tau),
            "complexity": 2,
        }
    if bool(config["include_max"]):
        output["max_or"] = {"kind": "max", "complexity": 2}
    for l2 in config["positive_logistic_l2"]:
        output[f"positive_logistic_l2_{float(l2):g}"] = {
            "kind": "positive_logistic",
            "l2": float(l2),
            "complexity": 3,
        }
    return output


def hash_split_real(
    frame: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    real = frame[frame["label"] == "real"].copy()
    real["_order"] = real["path"].astype(str).map(
        lambda path: hashlib.sha256(
            f"{seed}|fusion-real|{path.lower()}".encode("utf-8")
        ).hexdigest()
    )
    real = real.sort_values("_order").drop(columns="_order")
    split = len(real) // 2
    return real.iloc[:split].copy(), real.iloc[split:].copy()


def select_candidate(
    train: pd.DataFrame,
    center: np.ndarray,
    scale: np.ndarray,
    protocol: dict[str, object],
) -> tuple[
    str,
    dict[str, dict[str, object]],
    dict[str, dict[str, object]],
]:
    candidates = candidate_definitions(protocol)
    fit_real, validation_real = hash_split_real(
        train, int(protocol["seed"])
    )
    fake = train[train["label"] == "fake"].copy()
    generators = sorted(fake["generator"].astype(str).unique())
    if len(generators) != 6:
        raise RuntimeError("Expected six GenImage fusion generators")
    fit_real_z = standardized(fit_real, center, scale)
    validation_real_z = standardized(validation_real, center, scale)
    fake_z = standardized(fake, center, scale)
    results: dict[str, dict[str, object]] = {}

    for name, candidate in candidates.items():
        by_generator: dict[str, float] = {}
        fold_models: dict[str, object] = {}
        for generator in generators:
            held_mask = fake["generator"].astype(str).eq(generator).to_numpy()
            validation_z = np.concatenate(
                (validation_real_z, fake_z[held_mask]), axis=0
            )
            validation_y = np.concatenate(
                (
                    np.zeros(len(validation_real_z), dtype=np.int64),
                    np.ones(int(np.sum(held_mask)), dtype=np.int64),
                )
            )
            if candidate["kind"] == "positive_logistic":
                training_z = np.concatenate(
                    (
                        fit_real_z,
                        fake_z[~held_mask],
                    ),
                    axis=0,
                )
                training_y = np.concatenate(
                    (
                        np.zeros(
                            len(fit_real_z),
                            dtype=np.int64,
                        ),
                        np.ones(int(np.sum(~held_mask)), dtype=np.int64),
                    )
                )
                model = balanced_logistic(
                    training_z, training_y, float(candidate["l2"])
                )
                score = score_logistic(validation_z, model)
                fold_models[generator] = model
            else:
                score = score_fixed(name, validation_z, candidates)
            by_generator[generator] = auc_fast(validation_y, score)
        values = np.asarray(list(by_generator.values()), dtype=np.float64)
        results[name] = {
            **candidate,
            "by_generator_auroc": by_generator,
            "macro_auroc": float(np.mean(values)),
            "minimum_generator_auroc": float(np.min(values)),
            "fold_models": fold_models,
        }

    fusion_names = [
        name
        for name, value in candidates.items()
        if value["kind"] not in ("r1", "p3")
    ]
    fusion_names.sort(
        key=lambda name: (
            results[name]["minimum_generator_auroc"],
            results[name]["macro_auroc"],
            -int(results[name]["complexity"]),
            name,
        ),
        reverse=True,
    )
    winner = fusion_names[0]
    rule = protocol["selection"]["approval"]
    r1 = results["R1"]
    approved = (
        results[winner]["minimum_generator_auroc"]
        >= r1["minimum_generator_auroc"]
        + float(rule["minimum_generator_auc_gain_over_r1"])
        and results[winner]["macro_auroc"]
        >= r1["macro_auroc"]
        - float(rule["maximum_macro_auc_drop_from_r1"])
    )
    selection = {
        "winner": winner,
        "approved": bool(approved),
        "rule": rule,
        "r1_reference": {
            "macro_auroc": r1["macro_auroc"],
            "minimum_generator_auroc": r1[
                "minimum_generator_auroc"
            ],
        },
        "winner_metrics": {
            "macro_auroc": results[winner]["macro_auroc"],
            "minimum_generator_auroc": results[winner][
                "minimum_generator_auroc"
            ],
        },
        "chameleon_scores_used": 0,
    }
    return winner, results, selection


def p3_train_scores(protocol: dict[str, object]) -> pd.DataFrame:
    paths = protocol["data"]
    frame = pd.read_csv(Path(str(paths["p3_train_features"])))
    with np.load(Path(str(paths["p3_projection"]))) as projection:
        feature_names = [
            str(value) for value in projection["feature_names"].tolist()
        ]
        z = np.clip(
            (
                frame[feature_names].to_numpy(np.float64)
                - projection["center"][None, :]
            )
            / projection["scale"][None, :],
            -8.0,
            8.0,
        )
        conditional = (
            z @ projection["weight"]
            - float(projection["score_center"])
        ) / float(projection["score_scale"])
    tail_source = pd.read_csv(
        Path(str(paths["p1_train_scores"])),
        usecols=["path", "spectrum_tail_minus_mid"],
    )
    frame = keyed_merge(
        frame,
        tail_source,
        ["spectrum_tail_minus_mid"],
    )
    with np.load(Path(str(paths["p1_model"]))) as p1_model:
        tail = (
            -frame["spectrum_tail_minus_mid"].to_numpy(np.float64)
            - float(p1_model["tail_center"])
        ) / float(p1_model["tail_scale"])
    output = frame[
        ["path", "source", "role", "label", "generator"]
    ].copy()
    output["S_condlocal"] = conditional
    output["S_tail"] = tail
    output["S_P3"] = np.logaddexp(conditional, tail) - math.log(2.0)
    return output


def r1_train_scores(
    frame: pd.DataFrame,
    checkpoint: Path,
    output: Path,
) -> pd.DataFrame:
    cache = output / "r1_genimage_train_scores.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        if path_key(cached["path"]).tolist() != path_key(
            frame["path"]
        ).tolist():
            raise RuntimeError("Cached R1 train path order changed")
        return cached
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_r0(checkpoint, device)
    result = frame[
        ["path", "source", "role", "label", "generator", "S_P3"]
    ].copy()
    result["R1"] = score_r0(
        model, result["path"].astype(str).tolist(), device
    )
    result.to_csv(cache, index=False)
    return result


def paired_scores(
    r1_path: Path,
    p3_path: Path,
    name: str,
) -> pd.DataFrame:
    r1 = pd.read_csv(r1_path)
    p3 = pd.read_csv(p3_path)
    if "R1" not in r1 or "S_P3" not in p3:
        raise RuntimeError(f"Missing R1/P3 columns for {name}")
    output = keyed_merge(r1, p3, ["S_P3"])
    if "label" not in output:
        raise RuntimeError(f"Missing labels for {name}")
    return output


def fit_final_candidate(
    name: str,
    candidates: dict[str, dict[str, object]],
    train: pd.DataFrame,
    center: np.ndarray,
    scale: np.ndarray,
) -> dict[str, object] | None:
    candidate = candidates[name]
    if candidate["kind"] != "positive_logistic":
        return None
    z = standardized(train, center, scale)
    y = train["label"].astype(str).eq("fake").to_numpy(np.int64)
    return balanced_logistic(z, y, float(candidate["l2"]))


def score_candidate(
    frame: pd.DataFrame,
    name: str,
    candidates: dict[str, dict[str, object]],
    center: np.ndarray,
    scale: np.ndarray,
    model: dict[str, object] | None,
) -> np.ndarray:
    z = standardized(frame, center, scale)
    if candidates[name]["kind"] == "positive_logistic":
        if model is None:
            raise RuntimeError("Missing fitted logistic fusion")
        return score_logistic(z, model)
    return score_fixed(name, z, candidates)


def source_threshold(
    calibration: pd.DataFrame,
    column: str,
) -> tuple[float, dict[str, float]]:
    values = {
        str(source): float(
            np.quantile(group[column], 0.95, method="higher")
        )
        for source, group in calibration.groupby("source")
    }
    return max(values.values()), values


def binary_metrics(
    frame: pd.DataFrame,
    column: str,
    threshold: float,
) -> dict[str, float]:
    labels = frame["label"].astype(str).eq("fake").to_numpy(np.int64)
    scores = frame[column].to_numpy(np.float64)
    prediction = scores > threshold
    real = labels == 0
    fake = labels == 1
    fpr = float(np.mean(prediction[real]))
    tpr = float(np.mean(prediction[fake]))
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "real_fpr": fpr,
        "fake_tpr": tpr,
        "balanced_accuracy": 0.5 * (1.0 - fpr + tpr),
    }


def generator_metrics(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, object]:
    real = frame[frame["label"] == "real"]
    by_generator = {}
    for generator, fake in frame[frame["label"] == "fake"].groupby(
        "generator"
    ):
        pair = pd.concat((real, fake), ignore_index=True)
        labels = pair["label"].eq("fake").to_numpy(np.int64)
        by_generator[str(generator)] = auc_fast(
            labels, pair[column].to_numpy(np.float64)
        )
    values = np.asarray(list(by_generator.values()), dtype=np.float64)
    return {
        "by_generator_auroc": by_generator,
        "macro_auroc": float(np.mean(values)),
        "minimum_generator_auroc": float(np.min(values)),
    }


def bootstrap_deltas(
    frame: pd.DataFrame,
    selected: str,
    replicates: int,
    seed: int,
) -> dict[str, list[float]]:
    labels = frame["label"].astype(str).eq("fake").to_numpy(np.int64)
    real = np.flatnonzero(labels == 0)
    fake = np.flatnonzero(labels == 1)
    scores = {
        column: frame[column].to_numpy(np.float64)
        for column in ("R1", "S_P3", selected)
    }
    rng = np.random.default_rng(seed)
    values = {
        "selected_minus_R1": np.empty(replicates, dtype=np.float64),
        "selected_minus_P3": np.empty(replicates, dtype=np.float64),
    }
    for index in range(replicates):
        sampled = np.concatenate(
            (
                rng.choice(real, len(real), replace=True),
                rng.choice(fake, len(fake), replace=True),
            )
        )
        y = labels[sampled]
        selected_auc = auc_fast(y, scores[selected][sampled])
        values["selected_minus_R1"][index] = (
            selected_auc - auc_fast(y, scores["R1"][sampled])
        )
        values["selected_minus_P3"][index] = (
            selected_auc - auc_fast(y, scores["S_P3"][sampled])
        )
    return {
        name: np.quantile(value, (0.025, 0.975)).tolist()
        for name, value in values.items()
    }


def bootstrap_generator_deltas(
    frame: pd.DataFrame,
    replicates: int,
    seed: int,
) -> dict[str, list[float]]:
    real = frame.index[frame["label"] == "real"].to_numpy()
    fake_groups = {
        str(generator): group.index.to_numpy()
        for generator, group in frame[frame["label"] == "fake"].groupby(
            "generator"
        )
    }
    score_columns = {
        "R1": frame["R1"].to_numpy(np.float64),
        "P3": frame["S_P3"].to_numpy(np.float64),
        "fusion": frame["fusion"].to_numpy(np.float64),
    }
    rng = np.random.default_rng(seed)
    values = {
        "macro_fusion_minus_R1": np.empty(
            replicates, dtype=np.float64
        ),
        "macro_fusion_minus_P3": np.empty(
            replicates, dtype=np.float64
        ),
        "minimum_fusion_minus_R1": np.empty(
            replicates, dtype=np.float64
        ),
        "minimum_fusion_minus_P3": np.empty(
            replicates, dtype=np.float64
        ),
    }
    for replicate in range(replicates):
        sampled_real = rng.choice(real, len(real), replace=True)
        generator_auc = {name: [] for name in score_columns}
        for fake in fake_groups.values():
            sampled_fake = rng.choice(fake, len(fake), replace=True)
            sampled = np.concatenate((sampled_real, sampled_fake))
            labels = np.concatenate(
                (
                    np.zeros(len(sampled_real), dtype=np.int64),
                    np.ones(len(sampled_fake), dtype=np.int64),
                )
            )
            for name, score in score_columns.items():
                generator_auc[name].append(
                    auc_fast(labels, score[sampled])
                )
        macro = {
            name: float(np.mean(auc))
            for name, auc in generator_auc.items()
        }
        minimum = {
            name: float(np.min(auc))
            for name, auc in generator_auc.items()
        }
        values["macro_fusion_minus_R1"][replicate] = (
            macro["fusion"] - macro["R1"]
        )
        values["macro_fusion_minus_P3"][replicate] = (
            macro["fusion"] - macro["P3"]
        )
        values["minimum_fusion_minus_R1"][replicate] = (
            minimum["fusion"] - minimum["R1"]
        )
        values["minimum_fusion_minus_P3"][replicate] = (
            minimum["fusion"] - minimum["P3"]
        )
    return {
        name: np.quantile(value, (0.025, 0.975)).tolist()
        for name, value in values.items()
    }


def score_dataset(
    frame: pd.DataFrame,
    name: str,
    selected_name: str,
    candidates: dict[str, dict[str, object]],
    center: np.ndarray,
    scale: np.ndarray,
    final_model: dict[str, object] | None,
    thresholds: dict[str, float],
    output: Path,
    bootstrap: int,
    seed: int,
) -> dict[str, object]:
    scored = frame.copy()
    scored["R1_z"] = standardized(scored, center, scale)[:, 0]
    scored["P3_z"] = standardized(scored, center, scale)[:, 1]
    scored["R1_baseline"] = scored["R1"]
    scored["P3_baseline"] = scored["S_P3"]
    scored["fusion"] = score_candidate(
        scored,
        selected_name,
        candidates,
        center,
        scale,
        final_model,
    )
    scored.to_csv(output / f"{name}_scores.csv", index=False)
    metrics = {
        "count": len(scored),
        "real_count": int(np.sum(scored["label"] == "real")),
        "fake_count": int(np.sum(scored["label"] == "fake")),
        "R1": binary_metrics(
            scored.rename(columns={"R1_baseline": "_R1"}),
            "_R1",
            thresholds["R1"],
        ),
        "P3": binary_metrics(
            scored.rename(columns={"P3_baseline": "_P3"}),
            "_P3",
            thresholds["P3"],
        ),
        "fusion": binary_metrics(
            scored, "fusion", thresholds["fusion"]
        ),
    }
    temporary = scored.rename(
        columns={"R1_baseline": "R1_original"}
    ).copy()
    temporary["fusion_selected"] = temporary["fusion"]
    metrics["paired_delta_ci95"] = bootstrap_deltas(
        temporary.rename(columns={"fusion_selected": "selected"}),
        "selected",
        bootstrap,
        seed,
    )
    if "generator" in scored and name == "genimage_development":
        metrics["generator_metrics"] = {
            "R1": generator_metrics(scored, "R1"),
            "P3": generator_metrics(scored, "S_P3"),
            "fusion": generator_metrics(scored, "fusion"),
        }
        metrics["generator_paired_delta_ci95"] = (
            bootstrap_generator_deltas(
                scored, bootstrap, seed + 777
            )
        )
    return metrics


def write_report(
    output: Path,
    metrics: dict[str, object],
) -> None:
    selected = metrics["selection"]["winner"]
    approved = metrics["selection"]["approved"]
    lines = [
        "# R1 + P3 fusion development",
        "",
        f"- Selected candidate: **{selected}**",
        f"- Fusion approval: **{approved}**",
        "- Chameleon samples used for fusion fitting/selection/threshold: **0**",
        "- R1 itself was trained with an old labeled Chameleon block; "
        "this is not a Chameleon zero-shot detector.",
        "",
        "## Generator-LOO selection",
        "",
        "| Candidate | Macro AUROC | Minimum-generator AUROC |",
        "|---|---:|---:|",
    ]
    ordered = sorted(
        metrics["candidate_selection"].items(),
        key=lambda item: (
            item[1]["minimum_generator_auroc"],
            item[1]["macro_auroc"],
        ),
        reverse=True,
    )
    for name, value in ordered:
        lines.append(
            f"| {name} | {value['macro_auroc']:.4f} | "
            f"{value['minimum_generator_auroc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen-score audits",
            "",
            "| Dataset | Branch | AUROC | FPR | TPR | BA |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for dataset, result in metrics["datasets"].items():
        for branch in ("R1", "P3", "fusion"):
            value = result[branch]
            lines.append(
                f"| {dataset} | {branch} | {value['auroc']:.4f} | "
                f"{value['real_fpr']:.2%} | {value['fake_tpr']:.2%} | "
                f"{value['balanced_accuracy']:.2%} |"
            )
    lines.extend(
        [
            "",
            "All Chameleon results are retrospective/exploratory. The "
            "fusion method was selected without their labels, but the "
            "source has influenced the broader research process.",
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
        raise RuntimeError("R1+P3 fusion protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)

    data = protocol["data"]
    p3_train = p3_train_scores(protocol)
    assert_no_chameleon(p3_train, "fusion training")
    train = r1_train_scores(
        p3_train,
        Path(str(data["r1_checkpoint"])),
        args.output,
    )
    registered = pd.read_csv(Path(str(data["registered_real_scores"])))
    allowed_sources = {
        str(source) for source in protocol["real_calibration"]["sources"]
    }
    registered = registered[
        registered["source"].astype(str).isin(allowed_sources)
    ].copy()
    calibration = registered[
        registered["role"] == "threshold_calibration"
    ].copy()
    heldout = registered[registered["role"] == "heldout_gate"].copy()
    assert_no_chameleon(calibration, "fusion standardization/threshold")
    assert_no_chameleon(heldout, "fusion real gate")
    if set(calibration["source"].astype(str)) != allowed_sources:
        raise RuntimeError("Missing a registered real calibration source")
    center, scale = robust_fit(
        calibration[["R1", "S_P3"]].to_numpy(np.float64)
    )

    winner, selection_results, selection = select_candidate(
        train, center, scale, protocol
    )
    candidates = candidate_definitions(protocol)
    final_model = fit_final_candidate(
        winner,
        candidates,
        train,
        center,
        scale,
    )

    for candidate_name in ("R1", "P3", winner):
        column = (
            candidate_name
            if candidate_name in ("R1", "P3")
            else "fusion"
        )
        if column == "fusion":
            calibration[column] = score_candidate(
                calibration,
                winner,
                candidates,
                center,
                scale,
                final_model,
            )
            heldout[column] = score_candidate(
                heldout,
                winner,
                candidates,
                center,
                scale,
                final_model,
            )
    thresholds = {}
    source_thresholds = {}
    for name, column in (
        ("R1", "R1"),
        ("P3", "S_P3"),
        ("fusion", "fusion"),
    ):
        threshold, sources = source_threshold(calibration, column)
        thresholds[name] = threshold
        source_thresholds[name] = sources

    gate_fpr = {
        name: {
            "overall": float(np.mean(heldout[column] > thresholds[name])),
            "by_source": {
                str(source): float(
                    np.mean(group[column] > thresholds[name])
                )
                for source, group in heldout.groupby("source")
            },
        }
        for name, column in (
            ("R1", "R1"),
            ("P3", "S_P3"),
            ("fusion", "fusion"),
        )
    }
    real_gate_config = protocol["real_calibration"]["gate"]
    fusion_gate_passed = (
        gate_fpr["fusion"]["overall"]
        <= float(real_gate_config["overall_fpr_at_most"])
        and max(gate_fpr["fusion"]["by_source"].values())
        <= float(real_gate_config["each_source_fpr_at_most"])
    )

    genimage = paired_scores(
        Path(str(data["r1_genimage_development"])),
        Path(str(data["p3_genimage_development"])),
        "genimage_development",
    )
    datasets = {
        "genimage_development": genimage,
        "chameleon_old_training_environment": paired_scores(
            Path(str(data["r1_chameleon_old"])),
            Path(str(data["p3_chameleon_old"])),
            "chameleon_old_training_environment",
        ),
        "chameleon_p3_block": paired_scores(
            Path(str(data["r1_chameleon_p3"])),
            Path(str(data["p3_chameleon_p3"])),
            "chameleon_p3_block",
        ),
        "chameleon_p5_block": paired_scores(
            Path(str(data["r1_chameleon_p5"])),
            Path(str(data["p3_chameleon_p5"])),
            "chameleon_p5_block",
        ),
    }
    bootstrap = int(protocol["evaluation"]["bootstrap_replicates"])
    dataset_metrics = {}
    for offset, (name, frame) in enumerate(datasets.items()):
        dataset_metrics[name] = score_dataset(
            frame,
            name,
            winner,
            candidates,
            center,
            scale,
            final_model,
            thresholds,
            args.output,
            bootstrap,
            int(protocol["seed"]) + 1000 * offset,
        )

    cleaned_results = {}
    for name, value in selection_results.items():
        cleaned_results[name] = {
            key: item
            for key, item in value.items()
            if key != "fold_models"
        }
    metrics = {
        "status": "EXPLORATORY_FUSION_DEVELOPMENT",
        "protocol_sha256": sha256(args.protocol),
        "r1_is_chameleon_zero_shot": False,
        "reason": (
            "R1 was trained with an old labeled Chameleon block. No "
            "Chameleon score was used to select or fit this fusion."
        ),
        "chameleon_samples_used_for_fusion_fit_selection_threshold": 0,
        "real_standardization": {
            "sources": sorted(allowed_sources),
            "center": center.tolist(),
            "scale": scale.tolist(),
        },
        "candidate_selection": cleaned_results,
        "selection": selection,
        "final_model": final_model,
        "thresholds": thresholds,
        "source_thresholds": source_thresholds,
        "heldout_real_gate": {
            "passed": fusion_gate_passed,
            "metrics": gate_fpr,
        },
        "datasets": dataset_metrics,
        "artifacts": {
            "r1_genimage_train_scores_sha256": sha256(
                args.output / "r1_genimage_train_scores.csv"
            )
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(args.output, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
