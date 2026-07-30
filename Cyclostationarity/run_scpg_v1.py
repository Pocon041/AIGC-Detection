from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import (
    extract_gain_features,
    load_full_predictor,
    reference_from_arrays,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256


PRIMARY_HOLDOUT = ("sdv5_holdout", "wukong_holdout", "adm_holdout")
EXTERNAL = ("vqdm", "glide", "midjourney", "lsun_adm", "chameleon")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen signed conditional prediction gain validation."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("scpg_v1_protocol.json")
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/scpg_v1")
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("signed_geometry_metrics", "signed_geometry_metrics_sha256"),
        ("signed_geometry_features", "signed_geometry_features_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
        ("lsun_manifest", "lsun_manifest_sha256"),
        ("chameleon_manifest", "chameleon_manifest_sha256"),
        ("references", "references_sha256"),
        ("checkpoint", "checkpoint_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def selected_paths(
    protocol: dict[str, object],
) -> dict[str, dict[str, list[Path]]]:
    parent = protocol["parent"]
    genimage = json.loads(
        Path(str(parent["genimage_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    lsun = json.loads(
        Path(str(parent["lsun_manifest"])).read_text(encoding="utf-8")
    )
    chameleon = json.loads(
        Path(str(parent["chameleon_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    output: dict[str, dict[str, list[Path]]] = {}
    for generator in ("sdv5", "wukong", "adm"):
        output[f"{generator}_holdout"] = {
            label: [
                Path(path)
                for path in genimage["generators"][generator][label][
                    64:96
                ]
            ]
            for label in ("real", "fake")
        }
    for generator in ("vqdm", "glide", "midjourney"):
        output[generator] = {
            label: [
                Path(path)
                for path in genimage["generators"][generator][label][
                    :64
                ]
            ]
            for label in ("real", "fake")
        }
    output["lsun_adm"] = {
        label: [Path(path) for path in lsun[label][64:128]]
        for label in ("real", "fake")
    }
    output["chameleon"] = {
        label: [
            Path(path)
            for path in chameleon["labels"][label]["selected"][64:192]
        ]
        for label in ("real", "fake")
    }
    return output


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def macro_bootstrap(
    rows: pd.DataFrame,
    sources: tuple[str, ...],
    replicates: int,
    seed: int,
) -> list[float]:
    arrays = {
        source: {
            label: rows[
                (rows["source"] == source)
                & (rows["label"] == label)
            ]["SCPG"].to_numpy()
            for label in ("real", "fake")
        }
        for source in sources
    }
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        source_aucs = []
        for source in sources:
            real = arrays[source]["real"]
            fake = arrays[source]["fake"]
            source_aucs.append(
                auc(
                    real[
                        rng.integers(0, len(real), size=len(real))
                    ],
                    fake[
                        rng.integers(0, len(fake), size=len(fake))
                    ],
                )
            )
        values[replicate] = float(np.mean(source_aucs))
    return np.quantile(values, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("SCPG protocol is not locked")
    verify_parent(protocol)
    direction = np.asarray(
        protocol["score"]["direction"], dtype=np.float64
    )
    if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-10):
        raise RuntimeError("Frozen SCPG direction is not unit normalized")

    resolution = int(d0["data"]["input_resolution"])
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    parent = protocol["parent"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    reference_file = np.load(Path(str(parent["references"])))
    reference = reference_from_arrays(reference_file, "q75_GM")

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    paths = selected_paths(protocol)
    score_rows: list[dict[str, object]] = []
    expected_subbands = tuple(protocol["score"]["subband_order"])
    for source, source_paths in paths.items():
        for label in ("real", "fake"):
            selected = source_paths[label]
            print(
                f"Scoring SCPG {source} {label}: {len(selected)}",
                flush=True,
            )
            batch = extract_gain_features(
                selected,
                model,
                checkpoint,
                device,
                wavelet_config,
                border,
                luma_loader=q75_loader,
            )
            if tuple(batch.subband_names) != expected_subbands:
                raise RuntimeError("Frozen SCPG subband order mismatch")
            values = batch.gains[:, :, 0]
            signed_z = (
                values - reference.median[None, :, 0]
            ) / reference.scale[None, :, 0]
            signed_z -= reference.location[None, :, 0]
            scores = signed_z @ direction
            for index, path in enumerate(batch.paths):
                row: dict[str, object] = {
                    "source": source,
                    "label": label,
                    "path": path,
                    "SCPG": float(scores[index]),
                }
                for band_index, band_name in enumerate(
                    batch.subband_names
                ):
                    row[f"z_{band_name}"] = float(
                        signed_z[index, band_index]
                    )
                score_rows.append(row)

    scores = pd.DataFrame(score_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output / "scores.csv", index=False)
    source_auc = {}
    for source in paths:
        real = scores[
            (scores["source"] == source)
            & (scores["label"] == "real")
        ]["SCPG"].to_numpy()
        fake = scores[
            (scores["source"] == source)
            & (scores["label"] == "fake")
        ]["SCPG"].to_numpy()
        source_auc[source] = auc(real, fake)
    external_macro = float(
        np.mean([source_auc[source] for source in EXTERNAL])
    )
    ci = macro_bootstrap(
        scores,
        EXTERNAL,
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    external_positive = [
        source for source in EXTERNAL if source_auc[source] > 0.5
    ]
    primary_positive = [
        source
        for source in PRIMARY_HOLDOUT
        if source_auc[source] > 0.5
    ]
    gate = {
        "external_macro_auc_lower_ci_above_0.5": ci[0] > 0.5,
        "at_least_four_of_five_external_source_aucs_above_0.5": (
            len(external_positive) >= 4
        ),
        "lsun_adm_auc_above_0.5": source_auc["lsun_adm"] > 0.5,
        "chameleon_auc_above_0.5": (
            source_auc["chameleon"] > 0.5
        ),
        "at_least_two_of_three_primary_generator_holdout_aucs_above_0.5": (
            len(primary_positive) >= 2
        ),
    }
    gate["scpg_holdout_go"] = all(gate.values())
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "direction_flips_used": False,
        "source_auc": source_auc,
        "external_sources": list(EXTERNAL),
        "external_macro_auc": external_macro,
        "external_macro_auc_ci95": ci,
        "external_sources_above_0.5": external_positive,
        "primary_holdout_sources_above_0.5": primary_positive,
        "gate": gate,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "scores_sha256": sha256(args.output / "scores.csv"),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Signed Conditional Prediction Gain validation",
        "",
        f"- External macro AUROC: {external_macro:.4f} "
        f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})",
        f"- External sources above 0.5: "
        f"{len(external_positive)}/{len(EXTERNAL)}",
        f"- Frozen gate passed: {gate['scpg_holdout_go']}",
        "",
    ]
    report.extend(
        f"- {source}: {source_auc[source]:.4f}"
        for source in paths
    )
    report.extend(
        [
            "",
            "This is a second-stage holdout after source-level exploratory "
            "screening, not a pristine independent confirmation or a "
            "causal Nyquist-mechanism result.",
        ]
    )
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
