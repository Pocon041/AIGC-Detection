from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.pivot import worst_source_quantile
from cyclo_pilot.spectral_dof import (
    spectral_dof_feature_names,
    spectral_dof_features,
)


META_COLUMNS = (
    "path",
    "source",
    "role",
    "label",
    "generator",
    "content_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen CISE-P2 development experiment."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p2_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cise_p2_dev")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        ("real_metadata_source", "real_metadata_source_sha256"),
        (
            "genimage_train_metadata_source",
            "genimage_train_metadata_source_sha256",
        ),
        (
            "genimage_development_metadata_source",
            "genimage_development_metadata_source_sha256",
        ),
        (
            "dda_development_metadata_source",
            "dda_development_metadata_source_sha256",
        ),
        (
            "chameleon_development_metadata_source",
            "chameleon_development_metadata_source_sha256",
        ),
        ("operator_code", "operator_code_sha256"),
        ("codec_code", "codec_code_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        actual = sha256(path).lower()
        expected = str(parent[hash_key]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent hash mismatch: {path}: "
                f"{actual} != {expected}"
            )


def load_metadata(protocol: dict[str, object]) -> dict[str, pd.DataFrame]:
    parent = protocol["parent"]
    mapping = {
        "real_only": "real_metadata_source",
        "genimage_train": "genimage_train_metadata_source",
        "genimage_development": (
            "genimage_development_metadata_source"
        ),
        "dda_development": "dda_development_metadata_source",
        "chameleon_development": (
            "chameleon_development_metadata_source"
        ),
    }
    output = {}
    for name, key in mapping.items():
        header = pd.read_csv(Path(str(parent[key])), nrows=0).columns
        usecols = [column for column in META_COLUMNS if column in header]
        frame = pd.read_csv(Path(str(parent[key])), usecols=usecols)
        missing = {"path", "source", "role", "label", "generator"} - set(
            frame.columns
        )
        if missing:
            raise RuntimeError(f"{name} missing metadata: {sorted(missing)}")
        if "content_id" not in frame:
            frame["content_id"] = frame["path"]
        output[name] = frame[list(META_COLUMNS)].copy()
    return output


def _extract_one(item: tuple[str, int]) -> np.ndarray:
    path, resolution = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return spectral_dof_features(luma)


def extract_group(
    name: str,
    metadata: pd.DataFrame,
    output: Path,
    resolution: int,
    workers: int,
) -> pd.DataFrame:
    cache = output / f"{name}_features.csv"
    if cache.exists():
        print(f"Loading cached CISE-P2 {name}: {cache}", flush=True)
        frame = pd.read_csv(cache)
        if frame["path"].astype(str).tolist() != (
            metadata["path"].astype(str).tolist()
        ):
            raise RuntimeError(f"{name} cached path order changed")
        return frame

    items = [
        (str(path), resolution) for path in metadata["path"].astype(str)
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, row in enumerate(executor.map(_extract_one, items), 1):
            rows.append(row)
            if index % 128 == 0 or index == len(items):
                print(
                    f"  {name}: {index}/{len(items)} spectral DOF rows",
                    flush=True,
                )
    frame = metadata.reset_index(drop=True).copy()
    feature_frame = pd.DataFrame(
        np.stack(rows), columns=spectral_dof_feature_names()
    )
    frame = pd.concat([frame, feature_frame], axis=1)
    frame.to_csv(cache, index=False)
    print(f"Saved CISE-P2 {name}: {cache}", flush=True)
    return frame


def robust_fit(
    values: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(
        np.abs(values - center[None, :]), axis=0
    )
    return center, np.maximum(scale, floor)


def family_indices(
    feature_names: list[str], protocol: dict[str, object]
) -> dict[str, np.ndarray]:
    families = {}
    for family, prefixes in protocol["families"].items():
        indices = [
            index
            for index, name in enumerate(feature_names)
            if name.startswith(tuple(prefixes))
        ]
        if not indices:
            raise RuntimeError(f"No coordinates in family {family}")
        families[family] = np.asarray(indices, dtype=np.int64)
    observed = np.concatenate(list(families.values()))
    if len(observed) != len(feature_names):
        raise RuntimeError("Feature family partition is incomplete")
    if len(np.unique(observed)) != len(observed):
        raise RuntimeError("Feature family partition overlaps")
    return families


def learn_stable_projection(
    real: pd.DataFrame,
    gen_train: pd.DataFrame,
    feature_names: list[str],
    families: dict[str, np.ndarray],
) -> dict[str, object]:
    reference = real[real["role"] == "reference_fit"]
    center, scale = robust_fit(
        reference[feature_names].to_numpy(np.float64)
    )
    source_medians = np.stack(
        [
            np.median(
                group[feature_names].to_numpy(np.float64), axis=0
            )
            for _, group in reference.groupby("source")
        ]
    )
    source_shift = np.max(
        np.abs((source_medians - center[None, :]) / scale[None, :]),
        axis=0,
    )

    train_real = gen_train[gen_train["label"] == "real"]
    real_median = np.median(
        train_real[feature_names].to_numpy(np.float64), axis=0
    )
    effects = np.stack(
        [
            (
                np.median(
                    fake[feature_names].to_numpy(np.float64), axis=0
                )
                - real_median
            )
            / scale
            for _, fake in gen_train[
                gen_train["label"] == "fake"
            ].groupby("generator")
        ]
    )
    if effects.shape[0] != 6:
        raise RuntimeError(
            f"Expected six GenImage training generators, got "
            f"{effects.shape[0]}"
        )
    direction = np.sign(np.median(effects, axis=0))
    consistency = np.mean(
        np.sign(effects) == direction[None, :], axis=0
    )
    minimum_effect = np.min(np.abs(effects), axis=0)
    keep = (
        (source_shift <= 1.0)
        & (consistency == 1.0)
        & (minimum_effect >= 0.1)
        & (direction != 0)
    )

    weights = np.zeros((len(families), len(feature_names)))
    selected = {}
    reference_z = np.clip(
        (
            reference[feature_names].to_numpy(np.float64)
            - center[None, :]
        )
        / scale[None, :],
        -8,
        8,
    )
    family_center = np.zeros(len(families), dtype=np.float64)
    family_scale = np.ones(len(families), dtype=np.float64)
    for family_index, (family, indices) in enumerate(families.items()):
        family_keep = indices[keep[indices]]
        selected[family] = [
            feature_names[index] for index in family_keep
        ]
        if not len(family_keep):
            continue
        raw_weight = (
            direction[family_keep]
            * np.minimum(minimum_effect[family_keep], 1.0)
        )
        raw_weight /= np.sum(np.abs(raw_weight))
        weights[family_index, family_keep] = raw_weight
        raw = reference_z @ weights[family_index]
        fit_center, fit_scale = robust_fit(raw[:, None])
        family_center[family_index] = fit_center[0]
        family_scale[family_index] = fit_scale[0]
    return {
        "center": center,
        "scale": scale,
        "weights": weights,
        "family_center": family_center,
        "family_scale": family_scale,
        "source_shift": source_shift,
        "consistency": consistency,
        "minimum_effect": minimum_effect,
        "selected": selected,
    }


def apply_score(
    frame: pd.DataFrame,
    feature_names: list[str],
    family_names: list[str],
    model: dict[str, object],
) -> pd.DataFrame:
    output = frame.copy()
    z = np.clip(
        (
            frame[feature_names].to_numpy(np.float64)
            - model["center"][None, :]
        )
        / model["scale"][None, :],
        -8,
        8,
    )
    raw = z @ model["weights"].T
    family_scores = (
        raw - model["family_center"][None, :]
    ) / model["family_scale"][None, :]
    for index, family in enumerate(family_names):
        output[f"S_{family}"] = family_scores[:, index]
    output["S_P2"] = np.mean(family_scores, axis=1)
    return output


def evaluate_generators(
    frame: pd.DataFrame,
) -> tuple[dict[str, float], float, float]:
    real = frame[frame["label"] == "real"]["S_P2"].to_numpy()
    by_generator = {
        str(generator): global_v2.auc(
            real, fake["S_P2"].to_numpy()
        )
        for generator, fake in frame[
            frame["label"] == "fake"
        ].groupby("generator")
    }
    values = list(by_generator.values())
    return by_generator, float(np.mean(values)), float(np.min(values))


def auc_for_score(frame: pd.DataFrame, column: str) -> float:
    return global_v2.auc(
        frame[frame["label"] == "real"][column].to_numpy(),
        frame[frame["label"] == "fake"][column].to_numpy(),
    )


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P2 protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(protocol)
    resolution = int(protocol["preprocessing"]["resolution"])
    frames = {
        name: extract_group(
            name,
            frame,
            args.output,
            resolution,
            args.workers,
        )
        for name, frame in metadata.items()
    }

    feature_names = list(spectral_dof_feature_names())
    if len(feature_names) != int(protocol["operator"]["feature_count"]):
        raise RuntimeError("Frozen CISE-P2 feature count changed")
    families = family_indices(feature_names, protocol)
    family_names = list(families)
    model = learn_stable_projection(
        frames["real_only"],
        frames["genimage_train"],
        feature_names,
        families,
    )
    scored = {
        name: apply_score(frame, feature_names, family_names, model)
        for name, frame in frames.items()
    }

    calibration = scored["real_only"][
        scored["real_only"]["role"] == "threshold_calibration"
    ]
    threshold, source_thresholds = worst_source_quantile(
        {
            str(source): group["S_P2"].to_numpy()
            for source, group in calibration.groupby("source")
        },
        0.95,
    )
    heldout = scored["real_only"][
        scored["real_only"]["role"] == "heldout_gate"
    ]
    fpr_by_source = {
        str(source): float(
            np.mean(group["S_P2"].to_numpy() > threshold)
        )
        for source, group in heldout.groupby("source")
    }
    overall_fpr = float(
        np.mean(heldout["S_P2"].to_numpy() > threshold)
    )
    real_gate_config = protocol["real_only_gate"]
    real_gate_passed = (
        overall_fpr
        <= float(real_gate_config["heldout_overall_fpr_at_most"])
        and max(fpr_by_source.values())
        <= float(
            real_gate_config["heldout_each_source_fpr_at_most"]
        )
    )

    gen_by, gen_macro, gen_minimum = evaluate_generators(
        scored["genimage_development"]
    )
    dda_by, dda_macro, dda_minimum = evaluate_generators(
        scored["dda_development"]
    )
    cham_auc = auc_for_score(
        scored["chameleon_development"], "S_P2"
    )
    family_diagnostics = {
        dataset: {
            family: auc_for_score(frame, f"S_{family}")
            for family in family_names
        }
        for dataset, frame in (
            ("dda_development", scored["dda_development"]),
            (
                "chameleon_development",
                scored["chameleon_development"],
            ),
        )
    }
    family_diagnostics["genimage_macro"] = {}
    for family in family_names:
        renamed = scored["genimage_development"].copy()
        renamed["S_P2"] = renamed[f"S_{family}"]
        _, macro, minimum = evaluate_generators(renamed)
        family_diagnostics["genimage_macro"][family] = {
            "macro_auroc": macro,
            "minimum_generator_auroc": minimum,
        }

    requirements = protocol["development_requirements"]
    development_gates = {
        "genimage_macro": gen_macro
        >= float(requirements["genimage_macro_auroc_at_least"]),
        "genimage_minimum": gen_minimum
        >= float(
            requirements[
                "genimage_minimum_generator_auroc_at_least"
            ]
        ),
        "chameleon_development": cham_auc
        >= float(
            requirements[
                "chameleon_development_auroc_at_least"
            ]
        ),
    }
    authorized_to_confirm = (
        real_gate_passed and all(development_gates.values())
    )

    model_path = args.output / "model.npz"
    np.savez_compressed(
        model_path,
        feature_names=np.asarray(feature_names),
        family_names=np.asarray(family_names),
        center=model["center"],
        scale=model["scale"],
        weights=model["weights"],
        family_center=model["family_center"],
        family_scale=model["family_scale"],
        source_shift=model["source_shift"],
        consistency=model["consistency"],
        minimum_effect=model["minimum_effect"],
        fixed_threshold=np.asarray(threshold),
    )
    for name, frame in scored.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)

    metrics = {
        "protocol_sha256": sha256(args.protocol),
        "model_sha256": sha256(model_path),
        "new_chameleon_images_read": 0,
        "authorized_to_create_new_chameleon_confirmation": (
            authorized_to_confirm
        ),
        "selected_feature_count_by_family": {
            family: len(names)
            for family, names in model["selected"].items()
        },
        "selected_features_by_family": model["selected"],
        "real_gate": {
            "passed": real_gate_passed,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "overall_fpr": overall_fpr,
            "fpr_by_source": fpr_by_source,
        },
        "development": {
            "genimage": {
                "by_generator_auroc": gen_by,
                "macro_auroc": gen_macro,
                "minimum_generator_auroc": gen_minimum,
            },
            "dda": {
                "by_generator_auroc": dda_by,
                "macro_auroc": dda_macro,
                "minimum_generator_auroc": dda_minimum,
            },
            "chameleon_auroc": cham_auc,
            "gates": development_gates,
        },
        "family_diagnostics": family_diagnostics,
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = [
        "# CISE-P2 development",
        "",
        f"- Real-only gate: **{real_gate_passed}**",
        f"- Held-out real FPR: **{overall_fpr:.4f}**",
        f"- GenImage Macro-AUROC: **{gen_macro:.4f}**",
        f"- GenImage minimum-generator AUROC: **{gen_minimum:.4f}**",
        f"- DDA Macro-AUROC: **{dda_macro:.4f}**",
        f"- Chameleon development AUROC: **{cham_auc:.4f}**",
        f"- Authorized for new confirmation: "
        f"**{authorized_to_confirm}**",
        "",
        "This development run uses no CISE-P1 confirmation image.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"CISE-P2 development complete: GenImage={gen_macro:.4f}; "
        f"DDA={dda_macro:.4f}; Chameleon={cham_auc:.4f}; "
        f"confirm={authorized_to_confirm}",
        flush=True,
    )


if __name__ == "__main__":
    main()
