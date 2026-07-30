from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import sha256


EXTERNAL_ROOT = Path("outputs/scpg_v4_chameleon_zero_shot")
GENIMAGE_ROOT = Path("outputs/scpg_v4_1k_genimage")


def external_auc(
    frame: pd.DataFrame, values: np.ndarray
) -> float:
    labels = (frame["label"] == "fake").to_numpy(dtype=np.int64)
    return float(roc_auc_score(labels, values))


def genimage_macro_auc(
    frame: pd.DataFrame,
    values: np.ndarray,
    generators: list[str],
) -> float:
    scored = frame[["label", "generator"]].copy()
    scored["score"] = values
    real = scored[scored["label"] == "real"]["score"].to_numpy()
    return float(
        np.mean(
            [
                global_v2.auc(
                    real,
                    scored[
                        (scored["label"] == "fake")
                        & (scored["generator"] == generator)
                    ]["score"].to_numpy(),
                )
                for generator in generators
            ]
        )
    )


def main() -> None:
    protocol = json.loads(
        Path("scpg_v4_chameleon_zero_shot_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    external_metrics = json.loads(
        (EXTERNAL_ROOT / "metrics.json").read_text(encoding="utf-8")
    )
    external_path = EXTERNAL_ROOT / "zero_shot_scores.csv"
    calibration_path = EXTERNAL_ROOT / "real_calibration_scores.csv"
    if sha256(external_path) != external_metrics[
        "zero_shot_scores_sha256"
    ]:
        raise RuntimeError("External score hash mismatch")
    if sha256(calibration_path) != external_metrics[
        "calibration_scores_sha256"
    ]:
        raise RuntimeError("Calibration score hash mismatch")
    external = pd.read_csv(external_path)
    calibration = pd.read_csv(calibration_path)
    genimage = pd.read_csv(GENIMAGE_ROOT / "validation_scores.csv")
    generators = ["vqdm", "sdv5", "wukong", "adm", "glide", "midjourney"]
    frozen = json.loads(
        Path(str(protocol["parent"]["frozen_model"])).read_text(
            encoding="utf-8"
        )
    )
    model_data = frozen["global"]["model"]
    coefficient = np.asarray(
        model_data["coefficient"], dtype=np.float64
    )
    intercept = float(model_data["intercept"])
    external_matrix = global_v2.feature_matrix(external, "gmnq")
    genimage_matrix = global_v2.feature_matrix(genimage, "gmnq")
    groups = {
        "gm_linear_only": list(range(0, 9)),
        "nll_linear_only": list(range(9, 18)),
        "gm_squared_only": list(range(18, 27)),
        "nll_squared_only": list(range(27, 36)),
        "all_linear": list(range(0, 18)),
        "all_gm": list(range(0, 9)) + list(range(18, 27)),
        "all_nll": list(range(9, 18)) + list(range(27, 36)),
        "full_gmnq": list(range(36)),
    }
    group_audit = {}
    for name, indices in groups.items():
        external_score = (
            external_matrix[:, indices] @ coefficient[indices]
            + intercept
        )
        genimage_score = (
            genimage_matrix[:, indices] @ coefficient[indices]
            + intercept
        )
        group_audit[name] = {
            "chameleon_auc": external_auc(
                external, external_score
            ),
            "genimage_macro_auc": genimage_macro_auc(
                genimage, genimage_score, generators
            ),
        }

    gm_columns, nll_columns = global_v2.feature_columns(external)
    base_columns = gm_columns + nll_columns
    single_feature_audit = {}
    for index, column in enumerate(base_columns):
        external_score = (
            external[column].to_numpy() * coefficient[index]
        )
        genimage_score = (
            genimage[column].to_numpy() * coefficient[index]
        )
        external_value = external_auc(external, external_score)
        genimage_value = genimage_macro_auc(
            genimage, genimage_score, generators
        )
        single_feature_audit[column] = {
            "linear_coefficient": float(coefficient[index]),
            "chameleon_oriented_auc": external_value,
            "genimage_oriented_macro_auc": genimage_value,
            "orientation_transfer_delta": external_value
            - genimage_value,
            "reversed_below_0.5_on_chameleon": external_value < 0.5,
        }

    subband_names = [
        column.removeprefix("gm_") for column in gm_columns
    ]
    full_external = external_matrix @ coefficient + intercept
    full_auc = external_auc(external, full_external)
    subband_mask_audit = {}
    for index, subband in enumerate(subband_names):
        indices = [index, 9 + index, 18 + index, 27 + index]
        masked = external_matrix.copy()
        masked[:, indices] = 0.0
        masked_auc = external_auc(
            external, masked @ coefficient + intercept
        )
        subband_mask_audit[subband] = {
            "masked_chameleon_auc": masked_auc,
            "full_minus_masked": full_auc - masked_auc,
        }

    feature_columns = gm_columns + nll_columns
    genimage_real = genimage[genimage["label"] == "real"]
    external_real = pd.concat(
        [
            calibration,
            external[external["label"] == "real"],
        ],
        ignore_index=True,
    )
    real_shift = {}
    for column in feature_columns:
        source = genimage_real[column].to_numpy(dtype=np.float64)
        target = external_real[column].to_numpy(dtype=np.float64)
        pooled_scale = max(float(np.std(source, ddof=1)), 1e-8)
        real_shift[column] = {
            "genimage_real_mean": float(np.mean(source)),
            "chameleon_real_mean": float(np.mean(target)),
            "mean_shift_in_genimage_sd": float(
                (np.mean(target) - np.mean(source)) / pooled_scale
            ),
            "genimage_real_sd": pooled_scale,
            "chameleon_real_sd": float(np.std(target, ddof=1)),
        }

    output = {
        "status": (
            "post-hoc read-only shift diagnosis; zero-shot score unchanged"
        ),
        "group_audit": group_audit,
        "single_feature_audit": single_feature_audit,
        "subband_mask_audit": subband_mask_audit,
        "real_feature_shift": real_shift,
        "reversed_linear_feature_count": sum(
            row["reversed_below_0.5_on_chameleon"]
            for row in single_feature_audit.values()
        ),
        "protocol_sha256": sha256(
            Path("scpg_v4_chameleon_zero_shot_protocol.json")
        ),
        "external_scores_sha256": sha256(external_path),
    }
    output_path = EXTERNAL_ROOT / "shift_audit.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ranked_shift = sorted(
        real_shift.items(),
        key=lambda item: -abs(item[1]["mean_shift_in_genimage_sd"]),
    )
    report = [
        "# Chameleon signed-direction shift audit",
        "",
        "Post-hoc diagnosis only; the frozen zero-shot result is unchanged.",
        "",
        "## Frozen coefficient groups",
        "",
        "| Group | GenImage Macro-AUC | Chameleon AUROC |",
        "|---|---:|---:|",
    ]
    for name, row in group_audit.items():
        report.append(
            f"| {name} | {row['genimage_macro_auc']:.4f} | "
            f"{row['chameleon_auc']:.4f} |"
        )
    report.extend(
        [
            "",
            "## Largest real-domain feature shifts",
            "",
            "| Feature | Mean shift (GenImage real SD) |",
            "|---|---:|",
        ]
    )
    for name, row in ranked_shift[:10]:
        report.append(
            f"| {name} | "
            f"{row['mean_shift_in_genimage_sd']:+.3f} |"
        )
    report.extend(
        [
            "",
            (
                "Linear features whose frozen GenImage orientation falls "
                f"below chance on Chameleon: "
                f"{output['reversed_linear_feature_count']}/18."
            ),
        ]
    )
    (EXTERNAL_ROOT / "shift_audit.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
