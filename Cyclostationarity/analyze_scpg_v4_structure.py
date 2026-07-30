from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import sha256


ROOT = Path("outputs/scpg_v4_1k_genimage")


def macro_auc(
    frame: pd.DataFrame, generators: list[str], score: np.ndarray
) -> tuple[float, dict[str, float]]:
    scored = frame[["label", "generator"]].copy()
    scored["score"] = score
    real = scored[scored["label"] == "real"]["score"].to_numpy()
    per_generator = {
        generator: global_v2.auc(
            real,
            scored[
                (scored["label"] == "fake")
                & (scored["generator"] == generator)
            ]["score"].to_numpy(),
        )
        for generator in generators
    }
    return float(np.mean(list(per_generator.values()))), per_generator


def family_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    generators: list[str],
    protocol: dict[str, object],
    family: str,
) -> dict[str, object]:
    candidate_source = protocol["global_detector"]["candidate_models"]
    restricted = {
        "candidate_models": {
            "lda_shrinkage": {
                "feature_families": [family],
                "alpha": candidate_source["lda_shrinkage"]["alpha"],
            },
            "logistic_l2": {
                "feature_families": [family],
                "C": candidate_source["logistic_l2"]["C"],
            },
        }
    }
    selected, selection = global_v2.select_candidate(
        train, generators, restricted
    )
    real = train[train["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: train[
            (train["label"] == "fake")
            & (train["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    model = global_v2.fit_candidate(
        selected,
        real.iloc[:192],
        {
            generator: frame.iloc[:192]
            for generator, frame in fake.items()
        },
    )
    auc, per_generator = macro_auc(
        validation, generators, model.score(validation)
    )
    return {
        "selected": selected,
        "train_loso_macro_auc": selection["selected"]["macro_auc"],
        "train_loso_minimum_auc": selection["selected"]["minimum_auc"],
        "validation_macro_auc": auc,
        "validation_per_generator_auc": per_generator,
    }


def main() -> None:
    protocol_path = Path("scpg_v4_1k_genimage_protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metrics = json.loads(
        (ROOT / "metrics.json").read_text(encoding="utf-8")
    )
    train_path = ROOT / "train_features.csv"
    validation_path = ROOT / "validation_scores.csv"
    if sha256(train_path) != metrics["train_features_sha256"]:
        raise RuntimeError("Train feature hash mismatch")
    if sha256(validation_path) != metrics["validation_scores_sha256"]:
        raise RuntimeError("Validation feature hash mismatch")
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    generators = list(protocol["data"]["generators"])
    families = {
        family: family_ablation(
            train, validation, generators, protocol, family
        )
        for family in ("gm", "gmn", "gmnq")
    }

    frozen = json.loads(
        (ROOT / "frozen_model.json").read_text(encoding="utf-8")
    )
    model_data = frozen["global"]["model"]
    family = str(model_data["family"])
    coefficient = np.asarray(
        model_data["coefficient"], dtype=np.float64
    )
    intercept = float(model_data["intercept"])
    matrix = global_v2.feature_matrix(validation, family)
    full_score = matrix @ coefficient + intercept
    full_auc, _ = macro_auc(validation, generators, full_score)
    gm_columns, _ = global_v2.feature_columns(validation)
    subband_names = [
        column.removeprefix("gm_") for column in gm_columns
    ]
    subband_mask_audit = {}
    for index, name in enumerate(subband_names):
        masked = matrix.copy()
        indices = [index, 9 + index, 18 + index, 27 + index]
        masked[:, indices] = 0.0
        masked_auc, per_generator = macro_auc(
            validation,
            generators,
            masked @ coefficient + intercept,
        )
        subband_mask_audit[name] = {
            "masked_macro_auc": masked_auc,
            "full_minus_masked": full_auc - masked_auc,
            "masked_per_generator_auc": per_generator,
            "coefficient_l1": float(
                np.sum(np.abs(coefficient[indices]))
            ),
        }
    component_ranges = {
        "gm_linear": (0, 9),
        "nll_linear": (9, 18),
        "gm_squared": (18, 27),
        "nll_squared": (27, 36),
    }
    component_mask_audit = {}
    for name, (start, stop) in component_ranges.items():
        masked = matrix.copy()
        masked[:, start:stop] = 0.0
        masked_auc, per_generator = macro_auc(
            validation,
            generators,
            masked @ coefficient + intercept,
        )
        component_mask_audit[name] = {
            "masked_macro_auc": masked_auc,
            "full_minus_masked": full_auc - masked_auc,
            "masked_per_generator_auc": per_generator,
            "coefficient_l1": float(
                np.sum(np.abs(coefficient[start:stop]))
            ),
        }
    output = {
        "status": (
            "post-hoc diagnostic audit; not a new validation-selected model"
        ),
        "family_ablation": families,
        "frozen_full_macro_auc": full_auc,
        "component_mask_audit": component_mask_audit,
        "subband_mask_audit": subband_mask_audit,
        "protocol_sha256": sha256(protocol_path),
        "train_features_sha256": sha256(train_path),
        "validation_scores_sha256": sha256(validation_path),
    }
    output_path = ROOT / "structure_audit.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ranked = sorted(
        subband_mask_audit.items(),
        key=lambda item: -item[1]["full_minus_masked"],
    )
    report = [
        "# SCPG-v4 structure audit",
        "",
        "Post-hoc diagnostic only; no model is reselected from validation.",
        "",
        "## Feature-family ablation",
        "",
        "| Family | Train LOSO AUC | Validation Macro AUC |",
        "|---|---:|---:|",
    ]
    for family_name, row in families.items():
        report.append(
            f"| {family_name} | "
            f"{row['train_loso_macro_auc']:.4f} | "
            f"{row['validation_macro_auc']:.4f} |"
        )
    report.extend(
        [
            "",
            "## Frozen-score component masking",
            "",
            "| Removed component | Full minus masked AUC |",
            "|---|---:|",
        ]
    )
    for name, row in component_mask_audit.items():
        report.append(
            f"| {name} | {row['full_minus_masked']:+.4f} |"
        )
    report.extend(
        [
            "",
            "## Frozen-score subband masking",
            "",
            "| Removed subband | Full minus masked AUC |",
            "|---|---:|",
        ]
    )
    for name, row in ranked:
        report.append(
            f"| {name} | {row['full_minus_masked']:+.4f} |"
        )
    (ROOT / "structure_audit.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
