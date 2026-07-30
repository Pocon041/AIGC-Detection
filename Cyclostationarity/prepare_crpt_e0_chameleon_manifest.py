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
        description=(
            "Freeze the score-blind CRPT E0 Chameleon holdout after the "
            "real-only gate passes."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_e0_protocol.json"),
    )
    parser.add_argument(
        "--real-gate",
        type=Path,
        default=Path("outputs/crpt_e0_real_gate"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_e0_chameleon/manifest.json"),
    )
    return parser.parse_args()


def verify_protocol_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        ("checkpoint", "checkpoint_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
        ("imagenet_split", "imagenet_split_sha256"),
        ("lsun_split", "lsun_split_sha256"),
        ("baseline_references", "baseline_references_sha256"),
        ("genimage_manifest", "genimage_manifest_sha256"),
        ("prior_chameleon_manifest", "prior_chameleon_manifest_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def verify_real_gate(
    protocol_path: Path, gate_directory: Path
) -> dict[str, str]:
    metrics_path = gate_directory / "metrics.json"
    reference_path = gate_directory / "reference.npz"
    frozen_path = gate_directory / "frozen_reference.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    protocol_hash = sha256(protocol_path)
    if metrics["protocol_sha256"] != protocol_hash:
        raise RuntimeError("Real gate and CRPT protocol differ")
    if metrics["reference_sha256"] != sha256(reference_path):
        raise RuntimeError("Real-gate reference hash mismatch")
    if metrics["frozen_reference_sha256"] != sha256(frozen_path):
        raise RuntimeError("Frozen-reference hash mismatch")
    if not metrics["gate"]["real_pivot_established"]:
        raise RuntimeError(
            "Real-only pivot gate failed; fake holdout is not authorized"
        )
    if not frozen["real_pivot_established"]:
        raise RuntimeError("Frozen real pivot is not established")
    if int(metrics["fake_images_read"]) != 0:
        raise RuntimeError("Real gate reports fake image access")
    return {
        "metrics": sha256(metrics_path),
        "reference": sha256(reference_path),
        "frozen_reference": sha256(frozen_path),
    }


def eligible_records(
    directory: Path, resolution: int
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in sorted(image_files(directory)):
        try:
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            if width >= resolution and height >= resolution:
                records.append(
                    {
                        "path": str(path.resolve()),
                        "width": int(width),
                        "height": int(height),
                        "mode": str(mode),
                    }
                )
        except (OSError, ValueError):
            continue
    return records


def collect_prior_images(
    protocol: dict[str, object],
) -> tuple[set[str], set[str], dict[str, int]]:
    parent = protocol["parent"]
    manifest_paths = {
        "imagenet_split": Path(str(parent["imagenet_split"])),
        "lsun_split": Path(str(parent["lsun_split"])),
        "genimage_manifest": Path(str(parent["genimage_manifest"])),
        "prior_chameleon_manifest": Path(
            str(parent["prior_chameleon_manifest"])
        ),
    }
    path_strings: set[str] = set()
    names: set[str] = set()
    counts: dict[str, int] = {}
    prior_chameleon = json.loads(
        manifest_paths["prior_chameleon_manifest"].read_text(
            encoding="utf-8"
        )
    )
    stored_hashes = {
        str(row["sha256"]).lower()
        for key in ("real_calibration", "real_test", "fake_test")
        for row in prior_chameleon[key]
    }
    for name, manifest_path in manifest_paths.items():
        before = len(path_strings)
        payload = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        global_v2.walk_paths(payload, path_strings, names)
        counts[name] = len(path_strings) - before

    content_hashes = set(stored_hashes)
    sorted_paths = sorted(path_strings)
    for index, path_string in enumerate(sorted_paths):
        path = Path(path_string)
        if path.exists() and path.is_file():
            content_hashes.add(sha256(path).lower())
        if (index + 1) % 512 == 0:
            print(
                f"  hashed parent images {index + 1}/"
                f"{len(sorted_paths)}",
                flush=True,
            )
    return path_strings, content_hashes, counts


def choose_unique(
    records: list[dict[str, object]],
    count: int,
    seed: int,
    forbidden_paths: set[str],
    forbidden_hashes: set[str],
    selected_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    selected: list[dict[str, object]] = []
    rejected_path = 0
    rejected_content = 0
    rejected_duplicate = 0
    for record in shuffled:
        path = Path(str(record["path"]))
        normalized = str(path.resolve()).lower()
        if normalized in forbidden_paths:
            rejected_path += 1
            continue
        digest = sha256(path).lower()
        if digest in forbidden_hashes:
            rejected_content += 1
            continue
        if digest in selected_hashes:
            rejected_duplicate += 1
            continue
        selected_hashes.add(digest)
        selected.append({**record, "sha256": digest})
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(
            f"Requested {count} unique images, selected {len(selected)}"
        )
    return selected, {
        "rejected_exact_prior_path": rejected_path,
        "rejected_exact_prior_content": rejected_content,
        "rejected_internal_duplicate": rejected_duplicate,
    }


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRPT E0 protocol is not locked")
    verify_protocol_parents(protocol)
    gate_hashes = verify_real_gate(args.protocol, args.real_gate)

    external = protocol["external_test"]
    root = Path(str(external["root"]))
    resolution = int(protocol["preprocessing"]["input_resolution"])
    print("Collecting and hashing frozen parent image use...", flush=True)
    forbidden_paths, forbidden_hashes, parent_counts = (
        collect_prior_images(protocol)
    )
    print("Scanning eligible Chameleon images...", flush=True)
    real_eligible = eligible_records(
        root / str(external["real_directory"]), resolution
    )
    fake_eligible = eligible_records(
        root / str(external["fake_directory"]), resolution
    )
    selected_hashes: set[str] = set()
    seed = int(protocol["seed"])
    selected_real, real_audit = choose_unique(
        records=real_eligible,
        count=int(external["real_count"]),
        seed=seed + 3100,
        forbidden_paths=forbidden_paths,
        forbidden_hashes=forbidden_hashes,
        selected_hashes=selected_hashes,
    )
    selected_fake, fake_audit = choose_unique(
        records=fake_eligible,
        count=int(external["fake_count"]),
        seed=seed + 4100,
        forbidden_paths=forbidden_paths,
        forbidden_hashes=forbidden_hashes,
        selected_hashes=selected_hashes,
    )
    manifest = {
        "selection_before_scores": True,
        "selection_uses_labels_only_for_stratified_counts": True,
        "protocol_sha256": sha256(args.protocol),
        "real_gate_hashes": gate_hashes,
        "eligible_counts": {
            "real": len(real_eligible),
            "fake": len(fake_eligible),
        },
        "real_test": selected_real,
        "fake_test": selected_fake,
        "audit": {
            "parent_manifest_path_counts": parent_counts,
            "forbidden_path_count": len(forbidden_paths),
            "forbidden_content_hash_count": len(forbidden_hashes),
            "selected_unique_content_hash_count": len(selected_hashes),
            "real": real_audit,
            "fake": fake_audit,
            "cross_label_exact_duplicate_count": 0,
            "scores_read_during_selection": 0,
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
                "selected_real": len(selected_real),
                "selected_fake": len(selected_fake),
                "audit": manifest["audit"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
