from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the CRPT D1 COCO-train real-only splits."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d1_real_gate/real_manifest.json"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("e0_protocol", "e0_protocol_sha256"),
        ("e0_real_metrics", "e0_real_metrics_sha256"),
        ("e0_reference", "e0_reference_sha256"),
        ("e0_frozen_reference", "e0_frozen_reference_sha256"),
        ("e0_chameleon_manifest", "e0_chameleon_manifest_sha256"),
        ("e0_chameleon_metrics", "e0_chameleon_metrics_sha256"),
        ("checkpoint", "checkpoint_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
        ("imagenet_split", "imagenet_split_sha256"),
        ("lsun_split", "lsun_split_sha256"),
        ("baseline_references", "baseline_references_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def prior_paths_and_names(
    protocol: dict[str, object],
) -> tuple[set[str], set[str]]:
    parent = protocol["parent"]
    paths: set[str] = set()
    names: set[str] = set()
    for key in (
        "imagenet_split",
        "lsun_split",
        "genimage_manifest",
        "e0_chameleon_manifest",
    ):
        payload = json.loads(
            Path(str(parent[key])).read_text(encoding="utf-8")
        )
        global_v2.walk_paths(payload, paths, names)
    return paths, names


def eligible_real(
    root: Path,
    resolution: int,
    forbidden_paths: set[str],
    forbidden_names: set[str],
) -> tuple[list[Path], dict[str, int]]:
    output: list[Path] = []
    rejected_path = 0
    rejected_name = 0
    rejected_size = 0
    unreadable = 0
    for path in sorted(image_files(root)):
        normalized = str(path.resolve()).lower()
        if normalized in forbidden_paths:
            rejected_path += 1
            continue
        if path.name.lower() in forbidden_names:
            rejected_name += 1
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width < resolution or height < resolution:
                rejected_size += 1
                continue
        except (OSError, ValueError):
            unreadable += 1
            continue
        output.append(path)
    return output, {
        "rejected_exact_prior_path": rejected_path,
        "rejected_prior_basename": rejected_name,
        "rejected_too_small": rejected_size,
        "unreadable": unreadable,
    }


def choose_unique(
    paths: list[Path], count: int, seed: int
) -> tuple[list[dict[str, object]], int]:
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    selected: list[dict[str, object]] = []
    selected_hashes: set[str] = set()
    duplicate_count = 0
    for path in shuffled:
        digest = sha256(path).lower()
        if digest in selected_hashes:
            duplicate_count += 1
            continue
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
        selected_hashes.add(digest)
        selected.append(
            {
                "path": str(path.resolve()),
                "width": int(width),
                "height": int(height),
                "mode": str(mode),
                "sha256": digest,
            }
        )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(
            f"Requested {count} COCO real images, got {len(selected)}"
        )
    return selected, duplicate_count


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRPT D1 protocol is not locked")
    verify_parents(protocol)
    forbidden_paths, forbidden_names = prior_paths_and_names(protocol)
    resolution = int(protocol["preprocessing"]["input_resolution"])
    eligible, eligibility_audit = eligible_real(
        Path(str(protocol["data"]["coco_train_real_root"])),
        resolution,
        forbidden_paths,
        forbidden_names,
    )
    counts = protocol["data"]["coco_real_only_counts"]
    total = sum(int(value) for value in counts.values())
    selected, duplicate_count = choose_unique(
        eligible, total, int(protocol["seed"]) + 1000
    )
    offset = 0
    splits: dict[str, list[dict[str, object]]] = {}
    for role in (
        "reference_fit",
        "threshold_calibration",
        "heldout_gate",
    ):
        count = int(counts[role])
        splits[role] = selected[offset : offset + count]
        offset += count
    manifest = {
        "selection_before_scores": True,
        "real_images_only": True,
        "fake_images_read": 0,
        "protocol_sha256": sha256(args.protocol),
        "eligible_count": len(eligible),
        **splits,
        "audit": {
            **eligibility_audit,
            "forbidden_prior_path_count": len(forbidden_paths),
            "forbidden_prior_basename_count": len(forbidden_names),
            "selected_internal_duplicate_count": duplicate_count,
            "selected_unique_content_count": len(selected),
            "parent_exact_content_audit_deferred_until_after_gate": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "manifest_sha256": sha256(args.output),
                "eligible_count": len(eligible),
                "selected_counts": {
                    role: len(splits[role]) for role in splits
                },
                "fake_images_read": 0,
                "audit": manifest["audit"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
