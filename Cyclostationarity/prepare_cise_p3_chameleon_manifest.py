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
        description="Create score-blind CISE-P3 confirmation manifest."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cise_p3_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/cise_p3_confirmation/chameleon_manifest.json"
        ),
    )
    return parser.parse_args()


def prior_items(value: object):
    if isinstance(value, dict):
        if "path" in value:
            yield str(value["path"]), value.get("sha256")
        for child in value.values():
            yield from prior_items(child)
    elif isinstance(value, list):
        for child in value:
            yield from prior_items(child)
    elif isinstance(value, str) and "chameleon" in value.lower():
        yield value, None


def choose(
    candidates: list[Path],
    count: int,
    seed: int,
    forbidden_paths: set[str],
    forbidden_hashes: set[str],
    selected_hashes: set[str],
    minimum_width: int,
    minimum_height: int,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)
    selected = []
    audit = {
        "rejected_prior_path": 0,
        "rejected_prior_content": 0,
        "rejected_internal_duplicate": 0,
        "rejected_size_or_read": 0,
    }
    for path in shuffled:
        normalized = str(path.resolve()).lower()
        if normalized in forbidden_paths:
            audit["rejected_prior_path"] += 1
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            if width < minimum_width or height < minimum_height:
                audit["rejected_size_or_read"] += 1
                continue
        except (OSError, ValueError):
            audit["rejected_size_or_read"] += 1
            continue
        digest = sha256(path).lower()
        if digest in forbidden_hashes:
            audit["rejected_prior_content"] += 1
            continue
        if digest in selected_hashes:
            audit["rejected_internal_duplicate"] += 1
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
    return selected, audit


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p3_protocol", "p3_protocol_sha256"),
        (
            "p3_development_metrics",
            "p3_development_metrics_sha256",
        ),
        (
            "p3_conditional_predictor",
            "p3_conditional_predictor_sha256",
        ),
        ("p3_projection", "p3_projection_sha256"),
        ("p1_protocol", "p1_protocol_sha256"),
        ("p1_metrics", "p1_metrics_sha256"),
        ("p1_model", "p1_model_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")
    metrics = json.loads(
        Path(str(parent["p3_development_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    if not metrics[
        "authorized_to_create_new_chameleon_confirmation"
    ]:
        raise RuntimeError("P3 development did not authorize confirmation")
    if metrics["new_chameleon_images_read"] != 0:
        raise RuntimeError("P3 development already read new Chameleon")


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P3 confirmation protocol is not locked")
    verify_parent(protocol)
    config = protocol["data"]
    forbidden_paths: set[str] = set()
    forbidden_hashes: set[str] = set()
    for name, expected in config["prior_manifests"].items():
        path = Path(str(name))
        if sha256(path).lower() != str(expected).lower():
            raise RuntimeError(f"Prior manifest changed: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for path_string, digest in prior_items(payload):
            candidate = Path(path_string)
            if "chameleon" not in str(candidate).lower():
                continue
            forbidden_paths.add(str(candidate.resolve()).lower())
            if digest:
                forbidden_hashes.add(str(digest).lower())
            elif candidate.is_file():
                forbidden_hashes.add(sha256(candidate).lower())

    root = Path(str(config["root"]))
    real_candidates = sorted(
        image_files(root / str(config["real_directory"]))
    )
    fake_candidates = sorted(
        image_files(root / str(config["fake_directory"]))
    )
    selected_hashes: set[str] = set()
    real, real_audit = choose(
        real_candidates,
        int(config["real_count"]),
        int(protocol["seed"]) + 1000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    fake, fake_audit = choose(
        fake_candidates,
        int(config["fake_count"]),
        int(protocol["seed"]) + 2000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(args.protocol),
        "frozen_parent_hashes": protocol["parent"],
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
        json.dumps(manifest, indent=2), encoding="utf-8"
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
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
