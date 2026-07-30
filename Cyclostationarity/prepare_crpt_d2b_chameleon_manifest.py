from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the new D2b Chameleon transfer holdout."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d2b_chameleon_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/crpt_d2b_chameleon/manifest.json"
        ),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("d2b_protocol", "d2b_protocol_sha256"),
        ("d2b_confirmation_metrics", "d2b_confirmation_metrics_sha256"),
        ("d2b_model", "d2b_model_sha256"),
        ("d2b_genimage_metrics", "d2b_genimage_metrics_sha256"),
        ("old_chameleon_manifest", "old_chameleon_manifest_sha256"),
        ("e0_chameleon_manifest", "e0_chameleon_manifest_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def prior_chameleon(
    protocol: dict[str, object],
) -> tuple[set[str], set[str]]:
    paths: set[str] = set()
    hashes: set[str] = set()
    for key in (
        "old_chameleon_manifest",
        "e0_chameleon_manifest",
    ):
        payload = json.loads(
            Path(str(protocol["parent"][key])).read_text(
                encoding="utf-8"
            )
        )
        for role in ("real_calibration", "real_test", "fake_test"):
            for row in payload.get(role, []):
                paths.add(str(Path(str(row["path"])).resolve()).lower())
                hashes.add(str(row["sha256"]).lower())
    return paths, hashes


def candidate_files(directory: Path) -> list[Path]:
    return sorted(image_files(directory))


def choose(
    paths: list[Path],
    count: int,
    seed: int,
    forbidden_paths: set[str],
    forbidden_hashes: set[str],
    selected_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    selected: list[dict[str, object]] = []
    rejected_path = 0
    rejected_content = 0
    rejected_duplicate = 0
    rejected_size_or_read = 0
    for path in shuffled:
        normalized = str(path.resolve()).lower()
        if normalized in forbidden_paths:
            rejected_path += 1
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            if width < 256 or height < 256:
                rejected_size_or_read += 1
                continue
        except (OSError, ValueError):
            rejected_size_or_read += 1
            continue
        digest = sha256(path).lower()
        if digest in forbidden_hashes:
            rejected_content += 1
            continue
        if digest in selected_hashes:
            rejected_duplicate += 1
            continue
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
        raise RuntimeError(f"Requested {count}, selected {len(selected)}")
    return selected, {
        "rejected_prior_path": rejected_path,
        "rejected_prior_content": rejected_content,
        "rejected_internal_duplicate": rejected_duplicate,
        "rejected_size_or_read": rejected_size_or_read,
    }


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("D2b Chameleon protocol is not locked")
    verify_parents(protocol)
    forbidden_paths, forbidden_hashes = prior_chameleon(protocol)
    data = protocol["data"]
    root = Path(str(data["root"]))
    real_candidates = candidate_files(
        root / str(data["real_directory"])
    )
    fake_candidates = candidate_files(
        root / str(data["fake_directory"])
    )
    selected_hashes: set[str] = set()
    real, real_audit = choose(
        real_candidates,
        int(data["real_count"]),
        int(protocol["seed"]) + 1000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
    )
    fake, fake_audit = choose(
        fake_candidates,
        int(data["fake_count"]),
        int(protocol["seed"]) + 2000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
    )
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(args.protocol),
        "candidate_file_counts": {
            "real": len(real_candidates),
            "fake": len(fake_candidates),
        },
        "real_test": real,
        "fake_test": fake,
        "audit": {
            "prior_path_count": len(forbidden_paths),
            "prior_content_hash_count": len(forbidden_hashes),
            "selected_unique_content_count": len(selected_hashes),
            "real": real_audit,
            "fake": fake_audit,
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
                "real": len(real),
                "fake": len(fake),
                "audit": manifest["audit"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
