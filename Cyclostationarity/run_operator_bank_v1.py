from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.detailed_pivot import extract_detailed_pivot_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fixed real-calibrated mechanism bank V1."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("operator_bank_v1_protocol.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/operator_bank_v1")
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parents"]
    pairs = (
        ("p3_protocol", "p3_protocol_sha256"),
        ("p3_metrics", "p3_metrics_sha256"),
        ("p3_real_scores", "p3_real_scores_sha256"),
        ("p3_genimage_scores", "p3_genimage_scores_sha256"),
        ("p3_dda_scores", "p3_dda_scores_sha256"),
        ("p3_chameleon_scores", "p3_chameleon_scores_sha256"),
        ("d2b_protocol", "d2b_protocol_sha256"),
        ("d2b_metrics", "d2b_metrics_sha256"),
        ("d2b_model", "d2b_model_sha256"),
        ("d2b_genimage_scores", "d2b_genimage_scores_sha256"),
        ("d2b_dda_scores", "d2b_dda_scores_sha256"),
        ("d2b_chameleon_scores", "d2b_chameleon_scores_sha256"),
        ("detailed_feature_code", "detailed_feature_code_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def score_d2b_real(
    protocol: dict[str, object],
    rows: pd.DataFrame,
    output: Path,
    cache_name: str = "d2b_registered_real_scores.csv",
) -> pd.DataFrame:
    cache = output / cache_name
    if cache.exists():
        cached = pd.read_csv(cache)
        if cached["path"].astype(str).tolist() != rows[
            "path"
        ].astype(str).tolist():
            raise RuntimeError("D2b real-score cache path order changed")
        return cached

    parent = protocol["parents"]
    d2b = protocol_from_json(Path(str(parent["d2b_protocol"])))
    d1 = protocol_from_json(
        Path(str(d2b["parent"]["d1_protocol"]))
    )
    d0 = protocol_from_json(
        Path(str(d1["parent"]["d0_protocol"]))
    )
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(d1["preprocessing"]["input_resolution"]),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(d1["parent"]["checkpoint"])), device
    )
    with np.load(Path(str(parent["d2b_model"]))) as saved:
        feature_names = tuple(
            str(value) for value in saved["feature_names"].tolist()
        )
        scaler_mean = saved["scaler_mean"]
        scaler_scale = saved["scaler_scale"]
        coefficient = saved["coefficient"][0]
        intercept = float(saved["intercept"][0])
    pivot = d1["pivot"]

    def loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print(
        f"Extracting D2b registered-real calibration/gate: {len(rows)}",
        flush=True,
    )
    batch = extract_detailed_pivot_features(
        paths=[Path(path) for path in rows["path"].astype(str)],
        model=predictor,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(d1["preprocessing"]["excluded_border_pixels"]),
        residual_clip=float(pivot["residual_clip"]),
        spatial_stride=int(pivot["covariance_spatial_stride"]),
        lags=tuple(
            (int(lag[0]), int(lag[1]))
            for lag in pivot["spatial_lags"]
        ),
        epsilon=float(pivot["epsilon"]),
        luma_loader=loader,
    )
    if batch.paths != rows["path"].astype(str).tolist():
        raise RuntimeError("D2b registered-real extraction order changed")
    if batch.feature_names != feature_names:
        raise RuntimeError("D2b feature order changed")
    standardized = (
        batch.features - scaler_mean[None, :]
    ) / scaler_scale[None, :]
    scored = rows.reset_index(drop=True).copy()
    scored["D2b_logit"] = standardized @ coefficient + intercept
    scored.to_csv(cache, index=False)
    return scored


def upper_p(calibration: np.ndarray, score: np.ndarray) -> np.ndarray:
    return (
        1
        + np.sum(calibration[None, :] >= score[:, None], axis=1)
    ) / (len(calibration) + 1)


def expert_union_p(
    calibration: pd.DataFrame,
    frame: pd.DataFrame,
    column: str,
    sources: list[str],
) -> np.ndarray:
    values = []
    for source in sources:
        source_scores = calibration[
            calibration["source"] == source
        ][column].to_numpy(dtype=np.float64)
        if len(source_scores) != 128:
            raise RuntimeError(
                f"Expected 128 {column} calibration values for {source}"
            )
        values.append(
            upper_p(
                source_scores,
                frame[column].to_numpy(dtype=np.float64),
            )
        )
    return np.max(np.stack(values, axis=1), axis=1)


def merge_experts(
    p3_path: Path, d2b_path: Path
) -> pd.DataFrame:
    p3 = pd.read_csv(p3_path)
    d2b = pd.read_csv(d2b_path)
    p3["_key"] = p3["path"].astype(str).str.lower()
    d2b["_key"] = d2b["path"].astype(str).str.lower()
    if p3["_key"].duplicated().any() or d2b["_key"].duplicated().any():
        raise RuntimeError("Duplicate expert paths")
    keep = ["_key", "D2b_logit"]
    merged = p3.merge(d2b[keep], on="_key", validate="one_to_one")
    if len(merged) != len(p3) or len(merged) != len(d2b):
        raise RuntimeError(
            f"Expert path mismatch: P3={len(p3)}, "
            f"D2b={len(d2b)}, common={len(merged)}"
        )
    return merged.drop(columns="_key")


def add_bank_score(
    frame: pd.DataFrame,
    calibration: pd.DataFrame,
    sources: list[str],
) -> pd.DataFrame:
    output = frame.copy()
    output["p_P3"] = expert_union_p(
        calibration, output, "S_P3", sources
    )
    output["p_D2b"] = expert_union_p(
        calibration, output, "D2b_logit", sources
    )
    output["p_bank"] = np.minimum(
        1.0,
        2.0
        * np.minimum(
            output["p_P3"].to_numpy(),
            output["p_D2b"].to_numpy(),
        ),
    )
    output["T_P3_cal"] = -np.log(output["p_P3"])
    output["T_D2b_cal"] = -np.log(output["p_D2b"])
    output["T_bank"] = -np.log(output["p_bank"])
    return output


def auc(frame: pd.DataFrame, column: str) -> float:
    labels = (frame["label"] == "fake").to_numpy(dtype=np.int64)
    return float(roc_auc_score(labels, frame[column]))


def evaluate(frame: pd.DataFrame) -> dict[str, object]:
    result: dict[str, object] = {
        "count": len(frame),
        "real_count": int(np.sum(frame["label"] == "real")),
        "fake_count": int(np.sum(frame["label"] == "fake")),
        "raw_P3_auroc": auc(frame, "S_P3"),
        "raw_D2b_auroc": auc(frame, "D2b_logit"),
        "calibrated_P3_auroc": auc(frame, "T_P3_cal"),
        "calibrated_D2b_auroc": auc(frame, "T_D2b_cal"),
        "bank_auroc": auc(frame, "T_bank"),
    }
    if "generator" in frame.columns:
        real = frame[frame["label"] == "real"]
        by_generator = {}
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator"):
            subset = pd.concat((real, fake), ignore_index=True)
            by_generator[str(generator)] = auc(subset, "T_bank")
        result["bank_by_generator_auroc"] = by_generator
        result["bank_macro_auroc"] = float(
            np.mean(list(by_generator.values()))
        )
        result["bank_minimum_generator_auroc"] = float(
            np.min(list(by_generator.values()))
        )
    result["fixed_threshold_real_fpr"] = float(
        np.mean(
            frame.loc[frame["label"] == "real", "p_bank"] < 0.05
        )
    )
    result["fixed_threshold_fake_tpr"] = float(
        np.mean(
            frame.loc[frame["label"] == "fake", "p_bank"] < 0.05
        )
    )
    return result


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Operator-bank protocol is not locked")
    verify(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    parent = protocol["parents"]
    p3_real = pd.read_csv(Path(str(parent["p3_real_scores"])))
    registered = p3_real[
        p3_real["role"].isin(
            ["threshold_calibration", "heldout_gate"]
        )
    ][["path", "source", "role", "label", "S_P3"]].copy()
    d2b_real = score_d2b_real(protocol, registered, args.output)
    calibration = d2b_real[
        d2b_real["role"] == "threshold_calibration"
    ].copy()
    sources = [str(value) for value in protocol["calibration"]["sources"]]
    heldout = add_bank_score(
        d2b_real[d2b_real["role"] == "heldout_gate"].copy(),
        calibration,
        sources,
    )
    heldout.to_csv(args.output / "heldout_real_scores.csv", index=False)
    fpr_by_source = {
        str(source): float(np.mean(group["p_bank"] < 0.05))
        for source, group in heldout.groupby("source")
    }
    real_gate = {
        "overall_fpr": float(np.mean(heldout["p_bank"] < 0.05)),
        "fpr_by_source": fpr_by_source,
    }

    paths = {
        "genimage": (
            Path(str(parent["p3_genimage_scores"])),
            Path(str(parent["d2b_genimage_scores"])),
        ),
        "dda": (
            Path(str(parent["p3_dda_scores"])),
            Path(str(parent["d2b_dda_scores"])),
        ),
        "chameleon": (
            Path(str(parent["p3_chameleon_scores"])),
            Path(str(parent["d2b_chameleon_scores"])),
        ),
    }
    scored = {}
    results = {}
    for name, (p3_path, d2b_path) in paths.items():
        frame = merge_experts(p3_path, d2b_path)
        scored[name] = add_bank_score(frame, calibration, sources)
        scored[name].to_csv(
            args.output / f"{name}_scores.csv", index=False
        )
        results[name] = evaluate(scored[name])

    gates_config = protocol["development"]["gates"]
    single_minimum = max(
        min(
            float(results[name]["raw_P3_auroc"])
            for name in results
        ),
        min(
            float(results[name]["raw_D2b_auroc"])
            for name in results
        ),
    )
    bank_minimum = min(
        float(results[name]["bank_auroc"]) for name in results
    )
    gates = {
        "real_overall_fpr": real_gate["overall_fpr"]
        <= float(gates_config["heldout_real_overall_fpr_at_most"]),
        "real_each_source_fpr": max(fpr_by_source.values())
        <= float(
            gates_config["heldout_real_each_source_fpr_at_most"]
        ),
        "genimage": float(results["genimage"]["bank_auroc"])
        >= float(gates_config["genimage_auroc_at_least"]),
        "dda": float(results["dda"]["bank_auroc"])
        >= float(gates_config["dda_auroc_at_least"]),
        "chameleon": float(results["chameleon"]["bank_auroc"])
        >= float(gates_config["chameleon_auroc_at_least"]),
        "worst_environment_improved": bank_minimum > single_minimum,
    }
    metrics = {
        "verdict": "PASS" if all(gates.values()) else "FAIL",
        "real_gate": real_gate,
        "development": results,
        "best_single_expert_minimum_environment_auroc": single_minimum,
        "bank_minimum_environment_auroc": bank_minimum,
        "gates": gates,
        "protocol_sha256": sha256(args.protocol),
        "registered_real_scores_sha256": sha256(
            args.output / "d2b_registered_real_scores.csv"
        ),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(
            [
                "# Mechanism operator bank V1 development",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                f"- Held-out real FPR: {real_gate['overall_fpr']:.4f}",
                (
                    "- GenImage bank AUROC: "
                    f"{results['genimage']['bank_auroc']:.4f}"
                ),
                f"- DDA bank AUROC: {results['dda']['bank_auroc']:.4f}",
                (
                    "- Chameleon bank AUROC: "
                    f"{results['chameleon']['bank_auroc']:.4f}"
                ),
                (
                    "- Worst-environment AUROC: "
                    f"{bank_minimum:.4f} "
                    f"(best single expert {single_minimum:.4f})"
                ),
                "",
                "No target labels, target real calibration, or learned "
                "routing were used.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
