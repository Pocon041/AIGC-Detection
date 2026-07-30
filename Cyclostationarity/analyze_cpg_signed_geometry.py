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


MANIFEST_HASHES = {
    "outputs/cpg_codec_v1/manifest.json": (
        "07f8c1cecd4de4092c1c38412503a169c663c4f95a99486b2eb1034237975e63"
    ),
    "outputs/cpg_lsun_target_v1/manifest.json": (
        "96d85442d384eab7fb0f094ba344ebaFC8738213F64584C65F5FCE97DF7DB11C"
    ).lower(),
    "outputs/cpg_chameleon_zeroshot_v1/manifest.json": (
        "003f95c48ec8a40caa8ffde0cd3462e4bdbc94d9b07f68197d68aa6b13b79b89"
    ),
}
SOURCES = ("sdv5", "wukong", "adm", "lsun_adm", "chameleon")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit signed CPG geometry across frozen datasets."
    )
    parser.add_argument("--count-per-label", type=int, default=64)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cpg_signed_geometry"),
    )
    return parser.parse_args()


def load_and_verify(path: Path) -> dict[str, object]:
    expected = MANIFEST_HASHES[str(path).replace("\\", "/")]
    if sha256(path).lower() != expected.lower():
        raise RuntimeError(f"Frozen manifest hash mismatch: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_paths(count: int) -> dict[str, dict[str, list[Path]]]:
    genimage = load_and_verify(
        Path("outputs/cpg_codec_v1/manifest.json")
    )
    lsun = load_and_verify(
        Path("outputs/cpg_lsun_target_v1/manifest.json")
    )
    chameleon = load_and_verify(
        Path("outputs/cpg_chameleon_zeroshot_v1/manifest.json")
    )
    output: dict[str, dict[str, list[Path]]] = {}
    for source in ("sdv5", "wukong", "adm"):
        output[source] = {
            label: [
                Path(path)
                for path in genimage["generators"][source][label][
                    :count
                ]
            ]
            for label in ("real", "fake")
        }
    output["lsun_adm"] = {
        label: [Path(path) for path in lsun[label][:count]]
        for label in ("real", "fake")
    }
    output["chameleon"] = {
        label: [
            Path(path)
            for path in chameleon["labels"][label]["selected"][:count]
        ]
        for label in ("real", "fake")
    }
    return output


def auc(labels: np.ndarray, values: np.ndarray) -> float:
    return float(roc_auc_score(labels, values))


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denominator)


def bootstrap_cosine(
    real: np.ndarray,
    fake: np.ndarray,
    reference_direction: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> list[float]:
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        real_sample = real[
            rng.integers(0, len(real), size=len(real))
        ]
        fake_sample = fake[
            rng.integers(0, len(fake), size=len(fake))
        ]
        delta = np.mean(fake_sample, axis=0) - np.mean(
            real_sample, axis=0
        )
        values[index] = cosine(delta, reference_direction)
    return np.quantile(values, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    d0 = protocol_from_json(Path("d0_protocol_v1.json"))
    parent = protocol_from_json(Path("cpg_codec_v1_protocol.json"))
    checkpoint_path = Path(
        str(parent["parent_predictor"]["checkpoint"])
    )
    if sha256(checkpoint_path).lower() != str(
        parent["parent_predictor"]["checkpoint_sha256"]
    ).lower():
        raise RuntimeError("Frozen checkpoint hash mismatch")
    references_path = Path("outputs/cpg_codec_v1/references.npz")
    expected_references_hash = (
        "1f142667d73b6cbcbd1069deb6f676fcdb53f45e6dc5a7ca033477711a4101a9"
    )
    if sha256(references_path).lower() != expected_references_hash:
        raise RuntimeError("Frozen reference hash mismatch")

    resolution = int(d0["data"]["input_resolution"])
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(checkpoint_path, device)
    reference_file = np.load(references_path)
    reference = reference_from_arrays(reference_file, "q75_GM")

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    paths = frozen_paths(args.count_per_label)
    image_rows: list[dict[str, object]] = []
    arrays: dict[tuple[str, str], np.ndarray] = {}
    subband_names: list[str] | None = None
    for source in SOURCES:
        for label in ("real", "fake"):
            selected = paths[source][label]
            print(
                f"Extracting signed gains {source} {label}: "
                f"{len(selected)}",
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
            subband_names = list(batch.subband_names)
            values = batch.gains[:, :, 0]
            standardized = (
                values - reference.median[None, :, 0]
            ) / reference.scale[None, :, 0]
            standardized -= reference.location[None, :, 0]
            arrays[(source, label)] = standardized
            for image_index, path in enumerate(batch.paths):
                row: dict[str, object] = {
                    "source": source,
                    "label": label,
                    "path": path,
                }
                for band_index, band_name in enumerate(
                    batch.subband_names
                ):
                    row[f"z_{band_name}"] = float(
                        standardized[image_index, band_index]
                    )
                image_rows.append(row)

    centroids = {}
    deltas = {}
    summary = {}
    for source in SOURCES:
        real = arrays[(source, "real")]
        fake = arrays[(source, "fake")]
        real_center = np.mean(real, axis=0)
        fake_center = np.mean(fake, axis=0)
        delta = fake_center - real_center
        centroids[source] = {
            "real": real_center,
            "fake": fake_center,
        }
        deltas[source] = delta
        labels = np.concatenate(
            (
                np.zeros(len(real), dtype=np.int64),
                np.ones(len(fake), dtype=np.int64),
            )
        )
        radial = np.concatenate(
            (
                np.mean(real**2, axis=1),
                np.mean(fake**2, axis=1),
            )
        )
        summary[source] = {
            "real_centroid_norm": float(np.linalg.norm(real_center)),
            "fake_centroid_norm": float(np.linalg.norm(fake_center)),
            "fake_minus_real_norm": float(np.linalg.norm(delta)),
            "radial_auc": auc(labels, radial),
        }

    genimage_direction = np.mean(
        np.stack([deltas[name] for name in ("sdv5", "wukong", "adm")]),
        axis=0,
    )
    genimage_direction /= max(
        float(np.linalg.norm(genimage_direction)), 1e-12
    )
    rng = np.random.default_rng(20260729)
    for source in SOURCES:
        real = arrays[(source, "real")]
        fake = arrays[(source, "fake")]
        labels = np.concatenate(
            (
                np.zeros(len(real), dtype=np.int64),
                np.ones(len(fake), dtype=np.int64),
            )
        )
        projection = np.concatenate((real, fake)) @ genimage_direction
        summary[source]["cosine_to_genimage_direction"] = cosine(
            deltas[source], genimage_direction
        )
        summary[source][
            "cosine_to_genimage_direction_ci95"
        ] = bootstrap_cosine(
            real,
            fake,
            genimage_direction,
            2000,
            rng,
        )
        summary[source]["genimage_direction_auc"] = auc(
            labels, projection
        )

    cosine_matrix = {
        left: {
            right: cosine(deltas[left], deltas[right])
            for right in SOURCES
        }
        for left in SOURCES
    }
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(image_rows).to_csv(
        args.output / "signed_features.csv", index=False
    )
    result = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "count_per_label": args.count_per_label,
        "preprocessing": "common JPEG Q75 4:2:0",
        "reference": "frozen ImageNet q75 GM signed standardized geometry",
        "subbands": subband_names,
        "source_summary": summary,
        "delta_cosine_matrix": cosine_matrix,
        "genimage_direction": genimage_direction.tolist(),
        "interpretation_rule": (
            "A stable mechanism direction requires positive transfer "
            "with confidence intervals excluding zero and AUC above 0.5 "
            "without direction flips. Radial AUC alone measures departure "
            "from the ImageNet-real reference."
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
