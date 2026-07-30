from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image

import run_scpg_v2_genimage as global_v2
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


PROTOCOL = Path("scpg_v4_chameleon_zero_shot_protocol.json")
OUTPUT = Path("outputs/scpg_v4_chameleon_zero_shot/manifest.json")


def verify_prior_manifests(protocol: dict[str, object]) -> None:
    for path_string, expected in protocol["data"][
        "prior_manifests"
    ].items():
        path = Path(path_string)
        if sha256(path).lower() != str(expected).lower():
            raise RuntimeError(f"Prior manifest hash mismatch: {path}")


def prior_content_hashes(protocol: dict[str, object]) -> set[str]:
    paths: set[str] = set()
    names: set[str] = set()
    for path_string in protocol["data"]["prior_manifests"]:
        payload = json.loads(
            Path(path_string).read_text(encoding="utf-8")
        )
        global_v2.walk_paths(payload, paths, names)
    output: set[str] = set()
    for index, path_string in enumerate(sorted(paths)):
        path = Path(path_string)
        if path.exists() and path.is_file():
            output.add(sha256(path))
        if (index + 1) % 512 == 0:
            print(
                f"  hashed prior images {index + 1}/{len(paths)}",
                flush=True,
            )
    return output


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
                        "path": str(path),
                        "width": int(width),
                        "height": int(height),
                        "mode": str(mode),
                    }
                )
        except (OSError, ValueError):
            continue
    return records


def choose_unique(
    records: list[dict[str, object]],
    count: int,
    seed: int,
    forbidden_hashes: set[str],
    selected_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    selected: list[dict[str, object]] = []
    rejected_prior = 0
    rejected_duplicate = 0
    for record in shuffled:
        path = Path(str(record["path"]))
        digest = sha256(path)
        if digest in forbidden_hashes:
            rejected_prior += 1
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
            f"Need {count} unique images, selected {len(selected)}"
        )
    return selected, {
        "rejected_exact_prior_overlap": rejected_prior,
        "rejected_exact_internal_duplicate": rejected_duplicate,
    }


def main() -> None:
    protocol = protocol_from_json(PROTOCOL)
    if not protocol.get("locked"):
        raise RuntimeError("Chameleon protocol is not locked")
    verify_prior_manifests(protocol)
    data = protocol["data"]
    root = Path(str(data["root"]))
    resolution = int(data["input_resolution"])
    print("Hashing frozen GenImage samples for exact-overlap audit...")
    forbidden_hashes = prior_content_hashes(protocol)
    print("Scanning Chameleon dimensions...", flush=True)
    real_eligible = eligible_records(
        root / str(data["real_directory"]), resolution
    )
    fake_eligible = eligible_records(
        root / str(data["fake_directory"]), resolution
    )
    selected_hashes: set[str] = set()
    real_total = int(data["external_real_calibration_count"]) + int(
        data["zero_shot_real_test_count"]
    )
    selected_real, real_audit = choose_unique(
        real_eligible,
        real_total,
        int(protocol["seed"]) + 1000,
        forbidden_hashes,
        selected_hashes,
    )
    selected_fake, fake_audit = choose_unique(
        fake_eligible,
        int(data["zero_shot_fake_test_count"]),
        int(protocol["seed"]) + 2000,
        forbidden_hashes,
        selected_hashes,
    )
    calibration_count = int(data["external_real_calibration_count"])
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(PROTOCOL),
        "eligible_counts": {
            "real": len(real_eligible),
            "fake": len(fake_eligible),
        },
        "real_calibration": selected_real[:calibration_count],
        "real_test": selected_real[calibration_count:],
        "fake_test": selected_fake,
        "audit": {
            "prior_image_content_hash_count": len(forbidden_hashes),
            "selected_unique_content_hash_count": len(selected_hashes),
            "real": real_audit,
            "fake": fake_audit,
            "cross_label_exact_duplicate_count": 0,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "output": str(OUTPUT),
        "eligible_counts": manifest["eligible_counts"],
        "selected_counts": {
            "real_calibration": len(manifest["real_calibration"]),
            "real_test": len(manifest["real_test"]),
            "fake_test": len(manifest["fake_test"]),
        },
        "audit": manifest["audit"],
        "manifest_sha256": sha256(OUTPUT),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
