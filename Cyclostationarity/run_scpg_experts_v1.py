from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256


@dataclass(frozen=True)
class Expert:
    generator: str
    model: global_v2.LinearScore
    real_center: float
    real_scale: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return (
            self.model.score(frame) - self.real_center
        ) / self.real_scale

    def as_dict(self) -> dict[str, object]:
        return {
            "generator": self.generator,
            "model": self.model.as_dict(),
            "real_center": self.real_center,
            "real_scale": self.real_scale,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run mixture of signed conditional-gain experts."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_experts_v1_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_experts_v1"),
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("train_features", "train_features_sha256"),
        ("validation_features", "validation_features_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def fit_expert(
    generator: str,
    real: pd.DataFrame,
    fake: pd.DataFrame,
    c_value: float,
) -> Expert:
    model = global_v2.fit_logistic(
        real, {generator: fake}, "gm", c_value
    )
    real_score = model.score(real)
    center = float(np.mean(real_score))
    scale = max(float(np.std(real_score, ddof=1)), 1e-8)
    return Expert(generator, model, center, scale)


def expert_matrix(
    experts: list[Expert], frame: pd.DataFrame
) -> np.ndarray:
    return np.stack(
        [expert.score(frame) for expert in experts], axis=1
    )


def aggregate(matrix: np.ndarray, name: str) -> np.ndarray:
    if name == "mean":
        return np.mean(matrix, axis=1)
    if name == "max":
        return np.max(matrix, axis=1)
    if name == "top2_mean":
        return np.mean(
            np.partition(matrix, -2, axis=1)[:, -2:], axis=1
        )
    if name.startswith("logmeanexp_t"):
        temperature = float(name.split("_t", 1)[1])
        scaled = matrix / temperature
        maximum = np.max(scaled, axis=1, keepdims=True)
        return temperature * (
            maximum[:, 0]
            + np.log(np.mean(np.exp(scaled - maximum), axis=1))
        )
    raise ValueError(f"Unknown aggregator: {name}")


def standardized_radial(
    fit_real: pd.DataFrame, frame: pd.DataFrame
) -> np.ndarray:
    fit = np.log1p(fit_real["T_GM"].to_numpy())
    center = float(np.mean(fit))
    scale = max(float(np.std(fit, ddof=1)), 1e-8)
    return (
        np.log1p(frame["T_GM"].to_numpy()) - center
    ) / scale


def combined_score(
    experts: list[Expert],
    fit_real: pd.DataFrame,
    frame: pd.DataFrame,
    aggregator: str,
    expert_weight: float,
) -> np.ndarray:
    expert_score = aggregate(expert_matrix(experts, frame), aggregator)
    fit_expert_score = aggregate(
        expert_matrix(experts, fit_real), aggregator
    )
    center = float(np.mean(fit_expert_score))
    scale = max(float(np.std(fit_expert_score, ddof=1)), 1e-8)
    expert_z = (expert_score - center) / scale
    radial_z = standardized_radial(fit_real, frame)
    return expert_weight * expert_z + (
        1.0 - expert_weight
    ) * radial_z


def candidate_specs(
    protocol: dict[str, object],
) -> list[dict[str, object]]:
    return [
        {
            "name": f"c{c_value}_{aggregator}_w{weight}",
            "C": float(c_value),
            "aggregator": aggregator,
            "expert_weight": float(weight),
        }
        for c_value in protocol["expert"]["C"]
        for aggregator in protocol["aggregators"]
        for weight in protocol["radial_blend"]["expert_weight"]
    ]


def select_candidate(
    train: pd.DataFrame,
    generators: list[str],
    protocol: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    results = {}
    for candidate in candidate_specs(protocol):
        fold_auc = {}
        for held_out in generators:
            fit_real = real.iloc[:128]
            experts = [
                fit_expert(
                    generator,
                    fit_real,
                    frame.iloc[:128],
                    float(candidate["C"]),
                )
                for generator, frame in fake.items()
                if generator != held_out
            ]
            fold_auc[held_out] = global_v2.auc(
                combined_score(
                    experts,
                    fit_real,
                    real.iloc[128:256],
                    str(candidate["aggregator"]),
                    float(candidate["expert_weight"]),
                ),
                combined_score(
                    experts,
                    fit_real,
                    fake[held_out].iloc[128:256],
                    str(candidate["aggregator"]),
                    float(candidate["expert_weight"]),
                ),
            )
        values = list(fold_auc.values())
        results[str(candidate["name"])] = {
            "candidate": candidate,
            "fold_auc": fold_auc,
            "macro_auc": float(np.mean(values)),
            "minimum_auc": float(np.min(values)),
            "eligible_all_above_0.5": all(
                value > 0.5 for value in values
            ),
        }
    eligible = [
        row
        for row in results.values()
        if row["eligible_all_above_0.5"]
    ]
    pool = eligible or list(results.values())
    selected = sorted(
        pool,
        key=lambda row: (
            -float(row["macro_auc"]),
            -float(row["minimum_auc"]),
            str(row["candidate"]["name"]),
        ),
    )[0]
    return dict(selected["candidate"]), {
        "candidates": results,
        "selected": selected,
        "eligibility_fallback_used": not bool(eligible),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Expert-mixture protocol is not locked")
    verify_parent(protocol)
    train = pd.read_csv(
        Path(str(protocol["parent"]["train_features"]))
    )
    validation = pd.read_csv(
        Path(str(protocol["parent"]["validation_features"]))
    )
    parent_protocol = protocol_from_json(
        Path(str(protocol["parent"]["protocol"]))
    )
    generators = list(
        parent_protocol["data"]["generators"].values()
    )
    selected, selection = select_candidate(
        train, generators, protocol
    )
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    fit_real = real.iloc[:192]
    experts = [
        fit_expert(
            generator,
            fit_real,
            frame.iloc[:192],
            float(selected["C"]),
        )
        for generator, frame in fake.items()
    ]
    calibration = pd.concat(
        [
            real.iloc[192:256],
            *[frame.iloc[192:256] for frame in fake.values()],
        ],
        ignore_index=True,
    )
    calibration["expert_score"] = combined_score(
        experts,
        fit_real,
        calibration,
        str(selected["aggregator"]),
        float(selected["expert_weight"]),
    )
    threshold, calibration_bacc = global_v2.choose_threshold(
        type(
            "FrameScore",
            (),
            {
                "score": lambda self, frame: frame[
                    "expert_score"
                ].to_numpy()
            },
        )(),
        calibration[calibration["label"] == "real"],
        {
            generator: calibration[
                (calibration["label"] == "fake")
                & (calibration["generator"] == generator)
            ]
            for generator in generators
        },
    )
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = {
        "selected_candidate": selected,
        "experts": [expert.as_dict() for expert in experts],
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_bacc
        ),
        "selection": selection,
        "protocol_sha256": sha256(args.protocol),
    }
    frozen_path = args.output / "frozen_model.json"
    frozen_path.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    validation["SCPG_experts"] = combined_score(
        experts,
        fit_real,
        validation,
        str(selected["aggregator"]),
        float(selected["expert_weight"]),
    )
    scores_path = args.output / "validation_scores.csv"
    validation.to_csv(scores_path, index=False)
    evaluation = global_v2.evaluate_scores(
        validation,
        generators,
        "SCPG_experts",
        validation["SCPG_experts"].to_numpy(),
        threshold,
    )
    ci = global_v2.bootstrap_macro_auc(
        validation,
        generators,
        validation["SCPG_experts"].to_numpy(),
        5000,
        int(protocol["seed"]) + 90000,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "status": protocol["status"],
        "selected_candidate": selected,
        "selection_summary": selection["selected"],
        "validation": evaluation,
        "macro_auc_ci95": ci,
        "threshold": threshold,
        "calibration_generator_macro_balanced_accuracy": (
            calibration_bacc
        ),
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "frozen_model_sha256": sha256(frozen_path),
        "validation_scores_sha256": sha256(scores_path),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    macro = evaluation["macro"]
    (args.output / "report.md").write_text(
        "\n".join(
            [
                "# Mixture of Signed Conditional-Gain Experts",
                "",
                f"- Selected: {selected['name']}",
                f"- Macro AUROC: {macro['auroc']:.4f} "
                f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
                f"- Macro AP: {macro['average_precision']:.4f}",
                f"- Macro balanced accuracy: "
                f"{macro['balanced_accuracy']:.4f}",
                "",
                "This is a second-stage GenImage development result, "
                "not an independent external confirmation.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
