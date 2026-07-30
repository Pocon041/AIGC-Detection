from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.crw import (
    load_full_predictor,
    reference_from_arrays,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confirm frozen SCPG-v4 on unused GenImage val images."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_v4_genimage_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_v4_genimage_confirmation"),
    )
    return parser.parse_args()


def verify_hashes(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("references", "references_sha256"),
        ("frozen_model", "frozen_model_sha256"),
        ("development_scores", "development_scores_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    for path_string, expected in protocol["data"][
        "exclude_manifests"
    ].items():
        path = Path(path_string)
        if sha256(path).lower() != str(expected).lower():
            raise RuntimeError(f"Exclusion hash mismatch: {path}")


def build_exclusions(
    protocol: dict[str, object],
) -> tuple[set[str], set[str]]:
    paths: set[str] = set()
    names: set[str] = set()
    for path_string in protocol["data"]["exclude_manifests"]:
        payload = json.loads(
            Path(path_string).read_text(encoding="utf-8")
        )
        global_v2.walk_paths(payload, paths, names)
    return paths, names


def select_paths(
    candidates: list[Path],
    count: int,
    seed: int,
    excluded_paths: set[str],
    excluded_names: set[str],
    resolution: int,
) -> tuple[list[Path], int]:
    eligible = [
        path
        for path in global_v2.eligible(candidates, resolution)
        if str(path.resolve()).lower() not in excluded_paths
        and path.name.lower() not in excluded_names
    ]
    eligible = sorted(eligible)
    random.Random(seed).shuffle(eligible)
    if len(eligible) < count:
        raise RuntimeError(
            f"Only {len(eligible)} unused eligible images for {count}"
        )
    return eligible[:count], len(eligible)


def build_manifest(
    protocol: dict[str, object], protocol_path: Path
) -> dict[str, object]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    split = str(data["disk_split"])
    resolution = int(data["input_resolution"])
    excluded_paths, excluded_names = build_exclusions(protocol)
    real, real_eligible = select_paths(
        image_files(
            root
            / str(data["canonical_real_directory"])
            / split
            / "nature"
        ),
        int(data["real_count"]),
        int(protocol["seed"]) + 1000,
        excluded_paths,
        excluded_names,
        resolution,
    )
    fake: dict[str, list[str]] = {}
    eligible_counts = {"real": real_eligible, "fake": {}}
    for index, (directory, generator) in enumerate(
        data["generators"].items()
    ):
        selected, eligible_count = select_paths(
            image_files(root / directory / split / "ai"),
            int(data["fake_per_generator"]),
            int(protocol["seed"]) + 2000 + index,
            excluded_paths,
            excluded_names,
            resolution,
        )
        fake[str(generator)] = [str(path) for path in selected]
        eligible_counts["fake"][str(generator)] = eligible_count
    all_paths = [str(path) for path in real] + [
        path for paths in fake.values() for path in paths
    ]
    normalized = [str(Path(path).resolve()).lower() for path in all_paths]
    if len(normalized) != len(set(normalized)):
        raise RuntimeError("Confirmation manifest contains duplicates")
    if set(normalized) & excluded_paths:
        raise RuntimeError("Confirmation manifest overlaps prior paths")
    if {
        Path(path).name.lower() for path in all_paths
    } & excluded_names:
        raise RuntimeError("Confirmation manifest overlaps prior basenames")
    return {
        "selection_before_scores": True,
        "protocol_sha256": sha256(protocol_path),
        "resolution": resolution,
        "real": [str(path) for path in real],
        "fake": fake,
        "eligible_after_exclusion": eligible_counts,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Confirmation protocol is not locked")
    verify_hashes(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(protocol, args.protocol)
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "Frozen unused confirmation manifest before score extraction.",
        flush=True,
    )

    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    resolution = int(protocol["data"]["input_resolution"])
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    reference_file = np.load(Path(str(parent["references"])))
    reference_gm = reference_from_arrays(reference_file, "q75_GM")
    reference_gmn = reference_from_arrays(reference_file, "q75_GMN")
    frozen = json.loads(
        Path(str(parent["frozen_model"])).read_text(encoding="utf-8")
    )
    model_data = frozen["global"]["model"]
    detector = global_v2.LinearScore(
        family=str(model_data["family"]),
        coefficient=np.asarray(
            model_data["coefficient"], dtype=np.float64
        ),
        intercept=float(model_data["intercept"]),
    )
    threshold = float(frozen["global"]["threshold"])
    scores = global_v2.extract_rows(
        [Path(path) for path in manifest["real"]],
        {
            generator: [Path(path) for path in paths]
            for generator, paths in manifest["fake"].items()
        },
        predictor,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    scores["SCPG_global"] = detector.score(scores)
    scores_path = args.output / "scores.csv"
    scores.to_csv(scores_path, index=False)
    generators = list(protocol["data"]["generators"].values())
    evaluations = {
        "SCPG_global": global_v2.evaluate_scores(
            scores,
            generators,
            "SCPG_global",
            scores["SCPG_global"].to_numpy(),
            threshold,
        ),
        "T_GM": global_v2.evaluate_scores(
            scores,
            generators,
            "T_GM",
            scores["T_GM"].to_numpy(),
        ),
        "T_GMN": global_v2.evaluate_scores(
            scores,
            generators,
            "T_GMN",
            scores["T_GMN"].to_numpy(),
        ),
    }
    replicates = int(protocol["evaluation"]["bootstrap_replicates"])
    ci = global_v2.bootstrap_macro_auc(
        scores,
        generators,
        scores["SCPG_global"].to_numpy(),
        replicates,
        int(protocol["seed"]) + 90000,
    )
    global_result = evaluations["SCPG_global"]
    minimum_auc = min(
        row["auroc"]
        for row in global_result["per_generator"].values()
    )
    gates = {
        "macro_auc_lower_ci_above_0.75": (
            ci[0]
            > float(
                protocol["evaluation"]["success_gates"][
                    "macro_auc_lower_ci_above"
                ]
            )
        ),
        "minimum_generator_auc_above_0.65": (
            minimum_auc
            > float(
                protocol["evaluation"]["success_gates"][
                    "minimum_generator_auc_above"
                ]
            )
        ),
    }
    gates["confirmation_pass"] = all(gates.values())
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "validation_images_read": len(scores),
        "model_refit": False,
        "direction_flip": False,
        "threshold_changed": False,
        "evaluation": evaluations,
        "SCPG_global_macro_auc_ci95": ci,
        "minimum_generator_auc": minimum_auc,
        "gates": gates,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "scores_sha256": sha256(scores_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    macro = global_result["macro"]
    report = [
        "# SCPG-v4 unused GenImage-Tiny confirmation",
        "",
        (
            "- Confirmation gate: "
            f"**{'PASS' if gates['confirmation_pass'] else 'FAIL'}**"
        ),
        (
            f"- Macro AUROC: {macro['auroc']:.4f} "
            f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})"
        ),
        f"- Macro AP: {macro['average_precision']:.4f}",
        f"- Macro balanced accuracy: {macro['balanced_accuracy']:.4f}",
        f"- Minimum generator AUROC: {minimum_auc:.4f}",
        "",
        "No refit, direction flip, threshold change, or validation-based "
        "model selection was performed.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
