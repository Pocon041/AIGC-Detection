from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from cyclo_pilot.conditional_spectral import (
    conditional_residual_feature_names,
)
from cyclo_pilot.csd import protocol_from_json, sha256


META_COLUMNS = {
    "path",
    "source",
    "role",
    "label",
    "generator",
    "content_id",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen CISE-P6 real-manifold geometry."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p6_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p6_geometry")
    )
    return parser.parse_args()


def robust_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, 1e-6)


def distance(
    values: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    precision: np.ndarray,
) -> np.ndarray:
    z = np.clip(
        (values - center[None, :]) / scale[None, :], -8.0, 8.0
    )
    return np.einsum("ni,ij,nj->n", z, precision, z)


def empirical_upper_p(
    calibration: np.ndarray, test: np.ndarray
) -> np.ndarray:
    return (
        1
        + np.sum(
            calibration[None, :] >= test[:, None],
            axis=1,
        )
    ) / (len(calibration) + 1)


def group_slices() -> dict[str, slice]:
    return {
        "marginal": slice(0, 30),
        "spatial": slice(30, 35),
        "cross_target": slice(35, 45),
    }


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        ("p3_protocol", "p3_protocol_sha256"),
        ("p3_predictor", "p3_predictor_sha256"),
        ("conditional_operator_code", "conditional_operator_code_sha256"),
        ("real_features", "real_features_sha256"),
        (
            "genimage_development_features",
            "genimage_development_features_sha256",
        ),
        (
            "dda_development_features",
            "dda_development_features_sha256",
        ),
        (
            "chameleon_development_features",
            "chameleon_development_features_sha256",
        ),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def fit_geometry(
    real: pd.DataFrame,
    feature_names: tuple[str, ...],
    sources: list[str],
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    geometry: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for source in sources:
        source_frame = real[
            (real["source"] == source)
            & (real["role"] == "reference_fit")
        ]
        if len(source_frame) != 128:
            raise RuntimeError(
                f"Expected 128 reference images for {source}, "
                f"found {len(source_frame)}"
            )
        geometry[source] = {}
        all_values = source_frame.loc[:, feature_names].to_numpy(
            dtype=np.float64
        )
        for group, feature_slice in group_slices().items():
            values = all_values[:, feature_slice]
            center, scale = robust_fit(values)
            z = np.clip(
                (values - center[None, :]) / scale[None, :],
                -8.0,
                8.0,
            )
            covariance = LedoitWolf().fit(z)
            geometry[source][group] = {
                "center": center,
                "scale": scale,
                "precision": covariance.precision_,
            }
    return geometry


def calibration_distances(
    real: pd.DataFrame,
    feature_names: tuple[str, ...],
    sources: list[str],
    geometry: dict[str, dict[str, dict[str, np.ndarray]]],
) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    for source in sources:
        frame = real[
            (real["source"] == source)
            & (real["role"] == "threshold_calibration")
        ]
        if len(frame) != 128:
            raise RuntimeError(
                f"Expected 128 calibration images for {source}, "
                f"found {len(frame)}"
            )
        values = frame.loc[:, feature_names].to_numpy(dtype=np.float64)
        output[source] = {}
        for group, feature_slice in group_slices().items():
            fitted = geometry[source][group]
            output[source][group] = distance(
                values[:, feature_slice],
                fitted["center"],
                fitted["scale"],
                fitted["precision"],
            )
    return output


def score_frame(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    sources: list[str],
    geometry: dict[str, dict[str, dict[str, np.ndarray]]],
    calibration: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    values = frame.loc[:, feature_names].to_numpy(dtype=np.float64)
    scored = frame[
        [column for column in frame.columns if column in META_COLUMNS]
    ].copy()
    group_ps = []
    for group, feature_slice in group_slices().items():
        source_ps = []
        for source in sources:
            fitted = geometry[source][group]
            test_distance = distance(
                values[:, feature_slice],
                fitted["center"],
                fitted["scale"],
                fitted["precision"],
            )
            p_value = empirical_upper_p(
                calibration[source][group], test_distance
            )
            scored[f"p_{group}__{source}"] = p_value
            source_ps.append(p_value)
        union_p = np.max(np.stack(source_ps, axis=1), axis=1)
        scored[f"p_{group}__real_union"] = union_p
        scored[f"T_{group}"] = -np.log(union_p)
        group_ps.append(union_p)
    bonferroni_p = np.minimum(
        1.0, len(group_ps) * np.min(np.stack(group_ps, axis=1), axis=1)
    )
    scored["p_P6"] = bonferroni_p
    scored["T_P6"] = -np.log(bonferroni_p)
    return scored


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    label = np.concatenate(
        (np.zeros(len(real), dtype=np.int64), np.ones(len(fake), dtype=np.int64))
    )
    return float(roc_auc_score(label, np.concatenate((real, fake))))


def evaluate(frame: pd.DataFrame) -> dict[str, object]:
    real = frame[frame["label"] == "real"]
    fake = frame[frame["label"] == "fake"]
    output: dict[str, object] = {
        "real_count": len(real),
        "fake_count": len(fake),
    }
    for column in (
        "T_marginal",
        "T_spatial",
        "T_cross_target",
        "T_P6",
    ):
        output[f"{column}_auroc"] = auc(
            real[column].to_numpy(), fake[column].to_numpy()
        )
    if "generator" in frame:
        by_generator = {
            str(generator): auc(
                real["T_P6"].to_numpy(),
                group["T_P6"].to_numpy(),
            )
            for generator, group in fake.groupby("generator")
        }
        output["T_P6_by_generator_auroc"] = by_generator
        output["T_P6_macro_auroc"] = float(
            np.mean(list(by_generator.values()))
        )
        output["T_P6_minimum_generator_auroc"] = float(
            np.min(list(by_generator.values()))
        )
    threshold = -math.log(0.05)
    output["fixed_threshold"] = threshold
    output["real_fpr"] = float(np.mean(real["T_P6"] > threshold))
    output["fake_tpr"] = float(np.mean(fake["T_P6"] > threshold))
    return output


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P6 protocol is not locked")
    verify(protocol)
    parent = protocol["parent"]
    feature_names = conditional_residual_feature_names()
    real = pd.read_csv(Path(str(parent["real_features"])))
    missing = set(feature_names) - set(real.columns)
    if missing:
        raise RuntimeError(f"Missing conditional features: {sorted(missing)}")
    sources = [str(value) for value in protocol["real_manifolds"]["sources"]]
    geometry = fit_geometry(real, feature_names, sources)
    calibration = calibration_distances(
        real, feature_names, sources, geometry
    )

    inputs = {
        "real_heldout": real[real["role"] == "heldout_gate"].copy(),
        "genimage_development": pd.read_csv(
            Path(str(parent["genimage_development_features"]))
        ),
        "dda_development": pd.read_csv(
            Path(str(parent["dda_development_features"]))
        ),
        "chameleon_development": pd.read_csv(
            Path(str(parent["chameleon_development_features"]))
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    scored: dict[str, pd.DataFrame] = {}
    for name, frame in inputs.items():
        scored[name] = score_frame(
            frame, feature_names, sources, geometry, calibration
        )
        scored[name].to_csv(args.output / f"{name}_scores.csv", index=False)

    heldout = scored["real_heldout"]
    threshold = -math.log(0.05)
    fpr_by_source = {
        str(source): float(np.mean(group["T_P6"] > threshold))
        for source, group in heldout.groupby("source")
    }
    real_gate = {
        "overall_fpr": float(np.mean(heldout["T_P6"] > threshold)),
        "fpr_by_source": fpr_by_source,
    }
    real_gate["passed"] = (
        real_gate["overall_fpr"]
        <= float(
            protocol["development"]["go"][
                "heldout_real_overall_fpr_at_most"
            ]
        )
        and max(fpr_by_source.values())
        <= float(
            protocol["development"]["go"][
                "heldout_real_each_source_fpr_at_most"
            ]
        )
    )
    results = {
        name: evaluate(frame)
        for name, frame in scored.items()
        if name != "real_heldout"
    }
    go = protocol["development"]["go"]
    development_gate = {
        "real_gate": bool(real_gate["passed"]),
        "genimage_macro": (
            float(results["genimage_development"]["T_P6_macro_auroc"])
            >= float(go["genimage_macro_auroc_at_least"])
        ),
        "chameleon": (
            float(results["chameleon_development"]["T_P6_auroc"])
            >= float(go["chameleon_development_auroc_at_least"])
        ),
    }
    metrics = {
        "verdict": (
            "PASS" if all(development_gate.values()) else "FAIL"
        ),
        "fake_images_used_to_fit_geometry": 0,
        "predictor_refit": False,
        "real_gate": real_gate,
        "development": results,
        "development_gates": development_gate,
        "protocol_sha256": sha256(args.protocol),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CISE-P6 real-manifold geometry development",
        "",
        f"- Verdict: **{metrics['verdict']}**",
        f"- Held-out real FPR: {real_gate['overall_fpr']:.4f}",
        (
            "- GenImage Macro-AUROC: "
            f"{results['genimage_development']['T_P6_macro_auroc']:.4f}"
        ),
        (
            "- GenImage minimum generator AUROC: "
            f"{results['genimage_development']['T_P6_minimum_generator_auroc']:.4f}"
        ),
        (
            "- DDA Macro-AUROC: "
            f"{results['dda_development']['T_P6_macro_auroc']:.4f}"
        ),
        (
            "- Chameleon AUROC: "
            f"{results['chameleon_development']['T_P6_auroc']:.4f}"
        ),
        "",
        "The geometry was fit and calibrated using real images only.",
    ]
    args.output.joinpath("report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
