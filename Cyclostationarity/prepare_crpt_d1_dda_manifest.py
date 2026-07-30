from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the paired DDA-COCO holdout after the CRPT D1 "
            "real-only gate passes."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d1_protocol.json"),
    )
    parser.add_argument(
        "--real-manifest",
        type=Path,
        default=Path(
            "outputs/crpt_d1_real_gate/real_manifest.json"
        ),
    )
    parser.add_argument(
        "--real-gate",
        type=Path,
        default=Path("outputs/crpt_d1_real_gate"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d1_dda/manifest.json"),
    )
    return parser.parse_args()


def verify_real_gate(
    protocol_path: Path,
    real_manifest_path: Path,
    real_gate: Path,
) -> dict[str, str]:
    metrics_path = real_gate / "metrics.json"
    reference_path = real_gate / "reference.npz"
    frozen_path = real_gate / "frozen_reference.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    protocol_hash = sha256(protocol_path)
    manifest_hash = sha256(real_manifest_path)
    if metrics["protocol_sha256"] != protocol_hash:
        raise RuntimeError("D1 real gate and protocol differ")
    if metrics["real_manifest_sha256"] != manifest_hash:
        raise RuntimeError("D1 real gate and real manifest differ")
    if metrics["reference_sha256"] != sha256(reference_path):
        raise RuntimeError("D1 reference hash mismatch")
    if metrics["frozen_reference_sha256"] != sha256(frozen_path):
        raise RuntimeError("D1 frozen-reference hash mismatch")
    if not metrics["gate"]["real_pivot_established"]:
        raise RuntimeError("D1 real-only gate failed")
    if not frozen["real_pivot_established"]:
        raise RuntimeError("D1 frozen pivot is not established")
    if int(metrics["fake_images_read"]) != 0:
        raise RuntimeError("D1 real gate reports fake image access")
    return {
        "real_manifest": manifest_hash,
        "metrics": sha256(metrics_path),
        "reference": sha256(reference_path),
        "frozen_reference": sha256(frozen_path),
    }


def collect_manifest_paths(
    manifest_paths: list[Path],
) -> tuple[set[str], set[str]]:
    paths: set[str] = set()
    names: set[str] = set()
    for manifest_path in manifest_paths:
        payload = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        global_v2.walk_paths(payload, paths, names)
    return paths, names


def stored_record_hashes(manifest_path: Path) -> set[str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    output: set[str] = set()

    def walk(value: object) -> None:
        if isinstance(value, dict):
            digest = value.get("sha256")
            if isinstance(digest, str) and len(digest) == 64:
                output.add(digest.lower())
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(payload)
    return output


def prior_content(
    protocol: dict[str, object],
) -> tuple[set[str], set[str], dict[str, int]]:
    parent = protocol["parent"]
    e0 = protocol_from_json(Path(str(parent["e0_protocol"])))
    old_chameleon = Path(
        str(e0["parent"]["prior_chameleon_manifest"])
    )
    manifest_paths = [
        Path(str(parent["imagenet_split"])),
        Path(str(parent["lsun_split"])),
        Path(str(parent["genimage_manifest"])),
        old_chameleon,
        Path(str(parent["e0_chameleon_manifest"])),
    ]
    paths, _ = collect_manifest_paths(manifest_paths)
    content_hashes = stored_record_hashes(old_chameleon)
    content_hashes.update(
        stored_record_hashes(
            Path(str(parent["e0_chameleon_manifest"]))
        )
    )
    existing_count = 0
    for index, path_string in enumerate(sorted(paths)):
        path = Path(path_string)
        if path.exists() and path.is_file():
            content_hashes.add(sha256(path).lower())
            existing_count += 1
        if (index + 1) % 512 == 0:
            print(
                f"  hashed E0 parent images {index + 1}/{len(paths)}",
                flush=True,
            )
    return paths, content_hashes, {
        "parent_path_count": len(paths),
        "existing_parent_file_count": existing_count,
        "parent_content_hash_count": len(content_hashes),
    }


def verify_new_real_no_overlap(
    real_manifest_path: Path,
    forbidden_paths: set[str],
    forbidden_hashes: set[str],
) -> set[str]:
    payload = json.loads(
        real_manifest_path.read_text(encoding="utf-8")
    )
    selected_hashes: set[str] = set()
    for role in (
        "reference_fit",
        "threshold_calibration",
        "heldout_gate",
    ):
        for row in payload[role]:
            path = Path(str(row["path"]))
            normalized = str(path.resolve()).lower()
            digest = sha256(path).lower()
            if digest != str(row["sha256"]).lower():
                raise RuntimeError(f"D1 selected real changed: {path}")
            if normalized in forbidden_paths:
                raise RuntimeError(
                    f"D1 COCO real has prior exact-path overlap: {path}"
                )
            if digest in forbidden_hashes:
                raise RuntimeError(
                    f"D1 COCO real has prior exact-content overlap: {path}"
                )
            if digest in selected_hashes:
                raise RuntimeError("Duplicate D1 COCO real content")
            selected_hashes.add(digest)
    return selected_hashes


def image_record(path: Path, resolution: int) -> dict[str, object]:
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
    if width < resolution or height < resolution:
        raise ValueError("image is too small")
    return {
        "path": str(path.resolve()),
        "width": int(width),
        "height": int(height),
        "mode": str(mode),
        "sha256": sha256(path).lower(),
    }


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CRPT D1 protocol is not locked")
    gate_hashes = verify_real_gate(
        args.protocol, args.real_manifest, args.real_gate
    )
    print("Hashing frozen E0 parent content...", flush=True)
    forbidden_paths, forbidden_hashes, parent_audit = prior_content(
        protocol
    )
    selected_hashes = verify_new_real_no_overlap(
        args.real_manifest, forbidden_paths, forbidden_hashes
    )

    data = protocol["data"]
    real_root = Path(str(data["coco_val_real_root"]))
    dda_root = Path(str(data["dda_coco_root"]))
    generators = [str(value) for value in data["dda_generators"]]
    name_sets = [
        {path.name for path in real_root.iterdir() if path.is_file()}
    ]
    name_sets.extend(
        {
            path.name
            for path in (dda_root / generator / "val2017").iterdir()
            if path.is_file()
        }
        for generator in generators
    )
    common_names = sorted(set.intersection(*name_sets))
    random.Random(int(protocol["seed"]) + 2000).shuffle(common_names)
    resolution = int(protocol["preprocessing"]["input_resolution"])
    count = int(data["dda_paired_count_per_group"])
    pairs: list[dict[str, object]] = []
    rejected_prior_path = 0
    rejected_prior_content = 0
    rejected_duplicate = 0
    rejected_size_or_read = 0
    for name in common_names:
        paths = {
            "real": real_root / name,
            **{
                generator: dda_root / generator / "val2017" / name
                for generator in generators
            },
        }
        normalized = {
            key: str(path.resolve()).lower()
            for key, path in paths.items()
        }
        if any(path in forbidden_paths for path in normalized.values()):
            rejected_prior_path += 1
            continue
        try:
            records = {
                key: image_record(path, resolution)
                for key, path in paths.items()
            }
        except (OSError, ValueError):
            rejected_size_or_read += 1
            continue
        hashes = [
            str(record["sha256"]) for record in records.values()
        ]
        if any(digest in forbidden_hashes for digest in hashes):
            rejected_prior_content += 1
            continue
        if (
            len(set(hashes)) != len(hashes)
            or any(digest in selected_hashes for digest in hashes)
        ):
            rejected_duplicate += 1
            continue
        selected_hashes.update(hashes)
        pairs.append(
            {
                "name": name,
                "real": records["real"],
                "fake": {
                    generator: records[generator]
                    for generator in generators
                },
            }
        )
        if len(pairs) == count:
            break
    if len(pairs) != count:
        raise RuntimeError(
            f"Requested {count} DDA pairs, selected {len(pairs)}"
        )
    manifest = {
        "selection_before_scores": True,
        "score_blind": True,
        "protocol_sha256": sha256(args.protocol),
        "real_gate_hashes": gate_hashes,
        "common_eligible_filename_count": len(common_names),
        "generators": generators,
        "pairs": pairs,
        "audit": {
            **parent_audit,
            "d1_real_content_count": 384,
            "selected_pair_count": len(pairs),
            "selected_image_count": len(pairs) * (1 + len(generators)),
            "selected_unique_content_count_including_d1_real": len(
                selected_hashes
            ),
            "rejected_prior_path": rejected_prior_path,
            "rejected_prior_content": rejected_prior_content,
            "rejected_duplicate": rejected_duplicate,
            "rejected_size_or_read": rejected_size_or_read,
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
                "pairs": len(pairs),
                "generators": generators,
                "audit": manifest["audit"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
