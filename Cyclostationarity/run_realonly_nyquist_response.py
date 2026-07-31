from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

import run_dmfa0 as dmfa
import run_cise_p3_dev as p3
import run_realonly_nyquist_surrogate as ns


FEATURES = ns.FEATURES


def response_array(
    metadata: pd.DataFrame,
    original: pd.DataFrame,
    protocol: dict[str, object],
    model: torch.nn.Module,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    label: str,
) -> np.ndarray:
    ordered = metadata[["path"]].merge(
        original[["path", *FEATURES]], on="path", how="left", validate="one_to_one"
    )
    if ordered[FEATURES].isna().any().any():
        raise RuntimeError(f"Missing original features for {label}")
    print(f"Extracting factor-2 response for {label}", flush=True)
    degraded = ns.extract_surrogate_features(
        metadata,
        2,
        int(protocol["preprocessing"]["resolution"]),
        int(protocol["runtime"]["workers"]),
        model,
        transforms,
        device,
    )
    return degraded - ordered[FEATURES].to_numpy(np.float64)


def fit_geometry(
    metadata: pd.DataFrame,
    response: np.ndarray,
    protocol: dict[str, object],
) -> dict[str, object]:
    center, scale = dmfa.robust_fit(response)
    z = np.clip((response - center[None, :]) / scale[None, :], -8, 8)
    rank = int(protocol["response_geometry"]["pca_rank"])
    pca = PCA(n_components=rank, svd_solver="full")
    coordinates = pca.fit_transform(z)
    sources, source_centers, source_precisions = [], [], []
    for source, index in metadata.groupby("source", sort=True).groups.items():
        index = np.asarray(list(index), dtype=np.int64)
        model = LedoitWolf().fit(coordinates[index])
        sources.append(str(source))
        source_centers.append(model.location_)
        source_precisions.append(model.precision_)
    return {
        "response_center": center,
        "response_scale": scale,
        "pca_mean": pca.mean_,
        "pca_components": pca.components_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "sources": sources,
        "source_centers": np.stack(source_centers),
        "source_precisions": np.stack(source_precisions),
    }


def geometry_score(response: np.ndarray, geometry: dict[str, object]) -> np.ndarray:
    z = np.clip(
        (response - np.asarray(geometry["response_center"])[None, :])
        / np.asarray(geometry["response_scale"])[None, :],
        -8,
        8,
    )
    coordinates = (z - np.asarray(geometry["pca_mean"])[None, :]) @ np.asarray(
        geometry["pca_components"]
    ).T
    distances = []
    for center, precision in zip(
        np.asarray(geometry["source_centers"]),
        np.asarray(geometry["source_precisions"]),
        strict=True,
    ):
        delta = coordinates - center[None, :]
        distances.append(np.einsum("ni,ij,nj->n", delta, precision, delta))
    return np.min(np.stack(distances, axis=1), axis=1) / coordinates.shape[1]


def score_frame(
    metadata: pd.DataFrame,
    response: np.ndarray,
    geometry: dict[str, object],
) -> pd.DataFrame:
    frame = metadata.reset_index(drop=True).copy()
    frame["S_nyquist_response"] = geometry_score(response, geometry)
    return frame


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred parent mismatch: {path}")


def binary_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame["S_nyquist_response"].to_numpy(np.float64)
    decision = values > threshold
    real, fake = labels == 0, labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    results = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat((real, fake), ignore_index=True)
        labels = pair["label"].astype(str).str.lower().eq("fake").astype(int)
        results[str(generator)] = float(
            roc_auc_score(labels, pair["S_nyquist_response"])
        )
    return {
        "by_generator": results,
        "macro": float(np.mean(list(results.values()))),
        "minimum": float(min(results.values())),
    }


def main() -> None:
    protocol_path = Path("realonly_nyquist_response_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_nyquist_response")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transforms = ns.load_predictor(
        Path(str(protocol["predictor"]["checkpoint"])), device
    )
    real = dmfa.read_real_metadata(Path(str(protocol["data"]["real_metadata"])))
    originals = pd.read_csv(Path(str(protocol["data"]["real_original_features"])))
    reference = ns.stable_subset(
        real.loc[real["role"].eq("reference_fit")].reset_index(drop=True),
        int(protocol["response_geometry"]["fit_images_per_source"]),
        int(protocol["seed"]),
    )
    calibration = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    reference_response = response_array(
        reference, originals, protocol, model, transforms, device, "response-fit real"
    )
    geometry = fit_geometry(reference, reference_response, protocol)
    real_frames = {
        "reference": score_frame(reference, reference_response, geometry),
    }
    for name, metadata in (("calibration", calibration), ("heldout", heldout)):
        response = response_array(
            metadata, originals, protocol, model, transforms, device, f"{name} real"
        )
        real_frames[name] = score_frame(metadata, response, geometry)
    score = "S_nyquist_response"
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], score, threshold)
    gate = protocol["real_only_gate"]
    passed = bool(
        fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    serializable_geometry = {
        key: value if isinstance(value, list) else np.asarray(value).tolist()
        for key, value in geometry.items()
    }
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_images_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "pca_explained_variance": float(
            np.sum(np.asarray(geometry["explained_variance_ratio"]))
        ),
    }
    (output / "geometry.json").write_text(
        json.dumps(serializable_geometry, ensure_ascii=False), encoding="utf-8"
    )
    (output / "real_only_metrics.json").write_text(
        json.dumps(real_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics, indent=2), flush=True)
    if not passed:
        (output / "report.md").write_text(
            "# Real-only Nyquist response\n\nReal gate failed; no fake image was read.\n",
            encoding="utf-8",
        )
        return
    verify_deferred(protocol)
    test_originals = {
        "genimage": pd.read_csv(protocol["data"]["genimage_features"]),
        "chameleon_a": pd.read_csv(protocol["data"]["chameleon_block_a_features"]),
        "chameleon_b": pd.read_csv(protocol["data"]["chameleon_block_b_features"]),
    }
    test_frames = {}
    for name, frame in test_originals.items():
        metadata = frame[[column for column in p3.META_COLUMNS if column in frame]].copy()
        if "source" not in metadata:
            metadata["source"] = name
        if "role" not in metadata:
            metadata["role"] = "strict_zero_shot"
        if "generator" not in metadata:
            metadata["generator"] = np.where(
                metadata["label"].astype(str).str.lower().eq("real"), "real", "fake"
            )
        if "content_id" not in metadata:
            metadata["content_id"] = metadata["path"]
        metadata = metadata[list(p3.META_COLUMNS)]
        response = response_array(
            metadata, frame, protocol, model, transforms, device, name
        )
        test_frames[name] = score_frame(metadata, response, geometry)
        test_frames[name].to_csv(output / f"{name}_scores.csv", index=False)
    combined = pd.concat(
        (test_frames["chameleon_a"], test_frames["chameleon_b"]), ignore_index=True
    )
    gen = generator_metrics(test_frames["genimage"])
    result = {
        "threshold": threshold,
        "heldout_fpr": fpr,
        "genimage": {
            **binary_metrics(test_frames["genimage"], threshold),
            "macro_auroc": gen["macro"],
            "minimum_generator_auroc": gen["minimum"],
            "by_generator_auroc": gen["by_generator"],
        },
        "chameleon_a": binary_metrics(test_frames["chameleon_a"], threshold),
        "chameleon_b": binary_metrics(test_frames["chameleon_b"], threshold),
        "chameleon_combined": binary_metrics(combined, threshold),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = (
        "# Real-only Nyquist-response result\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{gen['macro']:.4f}**, minimum "
        f"**{gen['minimum']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
