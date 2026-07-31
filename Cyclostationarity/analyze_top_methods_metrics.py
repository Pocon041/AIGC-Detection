from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "top_methods_metric_audit_20260731"
GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")


@dataclass(frozen=True)
class MethodSpec:
    name: str
    path: Path
    score_column: str
    threshold: float | None
    transform: Callable[[np.ndarray], np.ndarray] = lambda values: values


def read_scores(spec: MethodSpec) -> pd.DataFrame:
    frame = pd.read_csv(spec.path)
    required = {"path", "label", spec.score_column}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"{spec.name} is missing columns {sorted(missing)}")
    result = frame.copy()
    result["score"] = spec.transform(
        result[spec.score_column].to_numpy(dtype=np.float64)
    )
    if not np.all(np.isfinite(result["score"])):
        raise FloatingPointError(f"{spec.name} contains non-finite scores")
    result["label_binary"] = result["label"].astype(str).str.lower().eq("fake").astype(int)
    return result


def oracle_balanced_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    real = labels == 0
    fake = labels == 1
    weights = np.empty(len(labels), dtype=np.float64)
    weights[real] = 0.5 / int(np.sum(real))
    weights[fake] = 0.5 / int(np.sum(fake))
    fpr, tpr, thresholds = roc_curve(labels, scores, sample_weight=weights)
    balanced = 0.5 * (1.0 - fpr + tpr)
    best = np.flatnonzero(np.isclose(balanced, np.max(balanced), rtol=0.0, atol=1e-15))[0]
    return {
        "threshold": float(thresholds[best]),
        "balanced_accuracy": float(balanced[best]),
        "real_fpr": float(fpr[best]),
        "fake_tpr": float(tpr[best]),
    }


def binary_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float | None
) -> dict[str, float | None | dict[str, float]]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    real = labels == 0
    fake = labels == 1
    result: dict[str, float | None | dict[str, float]] = {
        "count": int(len(labels)),
        "real_count": int(np.sum(real)),
        "fake_count": int(np.sum(fake)),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "positive_prevalence": float(np.mean(labels)),
        "oracle_balanced": oracle_balanced_threshold(labels, scores),
    }
    if threshold is None:
        result.update(
            {
                "fixed_threshold": None,
                "fixed_real_fpr": None,
                "fixed_fake_tpr": None,
                "fixed_balanced_accuracy": None,
            }
        )
    else:
        prediction = scores > float(threshold)
        fpr = float(np.mean(prediction[real]))
        tpr = float(np.mean(prediction[fake]))
        result.update(
            {
                "fixed_threshold": float(threshold),
                "fixed_real_fpr": fpr,
                "fixed_fake_tpr": tpr,
                "fixed_balanced_accuracy": float(0.5 * (1.0 - fpr + tpr)),
            }
        )
    return result


def genimage_macro(frame: pd.DataFrame, threshold: float | None) -> dict[str, object]:
    if "generator" not in frame:
        raise RuntimeError("GenImage frame is missing generator")
    real = frame.loc[frame["label_binary"].eq(0)]
    per_generator: dict[str, dict[str, object]] = {}
    for generator in GENERATORS:
        fake = frame.loc[
            frame["label_binary"].eq(1) & frame["generator"].astype(str).eq(generator)
        ]
        pair = pd.concat([real, fake], ignore_index=True)
        if len(real) != 128 or len(fake) != 128:
            raise RuntimeError(
                f"unexpected common GenImage count for {generator}: "
                f"real={len(real)}, fake={len(fake)}"
            )
        per_generator[generator] = binary_metrics(
            pair["label_binary"].to_numpy(), pair["score"].to_numpy(), threshold
        )

    macro_fields = ("auroc", "average_precision", "fixed_balanced_accuracy")
    macro: dict[str, float | None] = {}
    for field in macro_fields:
        values = [per_generator[name][field] for name in GENERATORS]
        macro[field] = (
            None if any(value is None for value in values) else float(np.mean(values))
        )
    macro["minimum_generator_auroc"] = float(
        min(float(per_generator[name]["auroc"]) for name in GENERATORS)
    )

    pooled_balanced = binary_metrics(
        frame["label_binary"].to_numpy(), frame["score"].to_numpy(), threshold
    )
    # Pooled AP has a 6/7 fake prevalence and is intentionally retained only
    # as an audit field.  The fair headline AP is the 1:1 pairwise macro AP.
    return {
        "per_generator": per_generator,
        "macro": macro,
        "pooled_audit": pooled_balanced,
    }


def path_digest(frame: pd.DataFrame) -> str:
    import hashlib

    payload = "\n".join(frame["path"].astype(str).str.lower()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_report(metrics: dict[str, object]) -> None:
    lines = [
        "# Top-method AUROC / AP / accuracy audit",
        "",
        "GenImage headline values use six balanced real-vs-generator pairs and then take the macro mean. "
        "Macro AP therefore has a 0.5 random baseline. Fixed ACC uses one frozen threshold per method. "
        "Oracle ACC is test-label-tuned and is diagnostic only.",
        "",
        "| Method | Macro AUROC | Macro AP | Fixed-threshold Macro ACC | Oracle Macro ACC | Min AUROC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in metrics["genimage_common_cohort"]["methods"].items():
        macro = item["macro"]
        oracle = item["pooled_audit"]["oracle_balanced"]["balanced_accuracy"]
        fixed = macro["fixed_balanced_accuracy"]
        fixed_text = "N/A" if fixed is None else f"{fixed:.6f}"
        lines.append(
            f"| {name} | {macro['auroc']:.6f} | {macro['average_precision']:.6f} | "
            f"{fixed_text} | {oracle:.6f} | {macro['minimum_generator_auroc']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Chameleon strict zero-target-calibration",
            "",
            "The common block below uses exactly the same 512 real + 512 fake paths for P3, Nyquist v1, and low_D1. "
            "SCPG-v4 used a separate frozen 512+512 cohort and is reported separately.",
            "",
            "| Method/cohort | AUROC | AP | Fixed-threshold ACC | Oracle ACC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, item in metrics["chameleon"]["common_block_a"].items():
        fixed = item["fixed_balanced_accuracy"]
        fixed_text = "N/A" if fixed is None else f"{fixed:.6f}"
        lines.append(
            f"| {name} / common block A | {item['auroc']:.6f} | "
            f"{item['average_precision']:.6f} | {fixed_text} | "
            f"{item['oracle_balanced']['balanced_accuracy']:.6f} |"
        )
    scpg = metrics["chameleon"]["scpg_separate_frozen_cohort"]
    lines.append(
        f"| SCPG-v4 GMNQ / separate frozen cohort | {scpg['auroc']:.6f} | "
        f"{scpg['average_precision']:.6f} | {scpg['fixed_balanced_accuracy']:.6f} | "
        f"{scpg['oracle_balanced']['balanced_accuracy']:.6f} |"
    )
    lines.extend(
        [
            "",
            "low_D1 has no independently frozen real-only threshold yet, so its fixed ACC is deliberately N/A. "
            "Its oracle ACC must not be presented as deployment accuracy.",
        ]
    )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=False)
    genimage_specs = (
        MethodSpec(
            "SCPG-v4 GMNQ",
            ROOT / "outputs/scpg_v4_1k_genimage/validation_scores.csv",
            "SCPG_global",
            0.05780748790950596,
        ),
        MethodSpec(
            "P3",
            ROOT / "outputs/cise_p3_dev/genimage_development_scores.csv",
            "S_P3",
            2.396394793408888,
        ),
        MethodSpec(
            "low_D1",
            ROOT / "outputs/exploratory_srn_ecg_genimage_screen/genimage_scores.csv",
            "D1",
            None,
            transform=lambda values: -values,
        ),
        MethodSpec(
            "Nyquist surrogate v1",
            ROOT / "outputs/realonly_nyquist_surrogate/genimage_scores.csv",
            "S_nyquist_surrogate",
            2.722560313212101,
        ),
    )
    common_frames = {spec.name: read_scores(spec) for spec in genimage_specs}
    digests = {name: path_digest(frame) for name, frame in common_frames.items()}
    if len(set(digests.values())) != 1:
        raise RuntimeError(f"GenImage methods do not share one path cohort: {digests}")
    genimage = {
        spec.name: genimage_macro(common_frames[spec.name], spec.threshold)
        for spec in genimage_specs
    }

    chameleon_specs = (
        MethodSpec(
            "P3",
            ROOT / "outputs/cise_p3_confirmation/scores.csv",
            "S_P3",
            2.396394793408888,
        ),
        MethodSpec(
            "Nyquist surrogate v1",
            ROOT / "outputs/realonly_nyquist_surrogate/chameleon_a_scores.csv",
            "S_nyquist_surrogate",
            2.722560313212101,
        ),
        MethodSpec(
            "low_D1",
            ROOT / "outputs/exploratory_srn_ecg_chameleon_zeroshot/scores.csv",
            "low_D1",
            None,
        ),
    )
    chameleon_frames: dict[str, pd.DataFrame] = {}
    for spec in chameleon_specs:
        frame = read_scores(spec)
        if spec.name == "low_D1":
            if "block" not in frame:
                raise RuntimeError("low_D1 Chameleon scores lack block")
            frame = frame.loc[frame["block"].astype(str).eq("a")].reset_index(drop=True)
        chameleon_frames[spec.name] = frame
    chameleon_digests = {
        name: path_digest(frame) for name, frame in chameleon_frames.items()
    }
    if len(set(chameleon_digests.values())) != 1:
        raise RuntimeError(
            f"Chameleon common-block methods do not share paths: {chameleon_digests}"
        )
    common_chameleon = {
        spec.name: binary_metrics(
            chameleon_frames[spec.name]["label_binary"].to_numpy(),
            chameleon_frames[spec.name]["score"].to_numpy(),
            spec.threshold,
        )
        for spec in chameleon_specs
    }

    scpg_spec = MethodSpec(
        "SCPG-v4 GMNQ",
        ROOT / "outputs/scpg_v4_chameleon_zero_shot/zero_shot_scores.csv",
        "SCPG_global",
        0.05780748790950596,
    )
    scpg_frame = read_scores(scpg_spec)
    scpg_chameleon = binary_metrics(
        scpg_frame["label_binary"].to_numpy(),
        scpg_frame["score"].to_numpy(),
        scpg_spec.threshold,
    )

    metrics: dict[str, object] = {
        "definitions": {
            "genimage": "six 128-real vs 128-fake generator pairs; headline is their arithmetic macro mean",
            "macro_ap_random_baseline": 0.5,
            "fixed_accuracy": "strict score > frozen threshold; balanced pair accuracy",
            "oracle_accuracy": "single threshold maximizing balanced accuracy on the evaluation labels; diagnostic only",
            "low_D1_fixed_threshold": None,
        },
        "genimage_common_cohort": {
            "path_digest_sha256": next(iter(digests.values())),
            "row_count": 896,
            "methods": genimage,
        },
        "chameleon": {
            "common_block_a_path_digest_sha256": next(iter(chameleon_digests.values())),
            "common_block_a": common_chameleon,
            "scpg_separate_frozen_cohort": scpg_chameleon,
        },
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    per_generator_rows: list[dict[str, object]] = []
    for method, item in genimage.items():
        for generator, values in item["per_generator"].items():
            per_generator_rows.append(
                {
                    "method": method,
                    "generator": generator,
                    "auroc": values["auroc"],
                    "average_precision": values["average_precision"],
                    "fixed_balanced_accuracy": values["fixed_balanced_accuracy"],
                }
            )
    with (OUTPUT / "genimage_per_generator.csv").open(
        "x", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_generator_rows[0]))
        writer.writeheader()
        writer.writerows(per_generator_rows)
    write_report(metrics)
    print((OUTPUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
