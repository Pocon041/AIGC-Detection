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
        description="Freeze the untouched CISE-P1 Chameleon holdout."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("cise_p1_protocol.json")
    )
    parser.add_argument(
        "--frozen", type=Path, default=Path("outputs/cise_p1")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p1/chameleon_manifest.json"),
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
    paths: list[Path],
    count: int,
    seed: int,
    forbidden_paths: set[str],
    forbidden_hashes: set[str],
    selected_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    shuffled = list(paths)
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
            if width < 256 or height < 256:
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


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("CISE-P1 protocol is not locked")
    metrics_path = args.frozen / "metrics.json"
    model_path = args.frozen / "model.npz"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Frozen P1 model and protocol differ")
    if metrics["model_sha256"] != sha256(model_path):
        raise RuntimeError("Frozen P1 model changed")
    if not metrics["frozen_before_new_chameleon"]:
        raise RuntimeError("P1 was not frozen before selection")

    config = protocol["new_chameleon_confirmation"]
    forbidden_paths: set[str] = set()
    forbidden_hashes: set[str] = set()
    for manifest_name, expected_hash in config[
        "prior_manifests"
    ].items():
        manifest_path = Path(str(manifest_name))
        if sha256(manifest_path).lower() != str(expected_hash).lower():
            raise RuntimeError(
                f"Prior Chameleon manifest changed: {manifest_path}"
            )
        payload = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        for path_string, digest in prior_items(payload):
            path = Path(path_string)
            if "chameleon" not in str(path).lower():
                continue
            forbidden_paths.add(str(path.resolve()).lower())
            if digest:
                forbidden_hashes.add(str(digest).lower())
            elif path.is_file():
                forbidden_hashes.add(sha256(path).lower())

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
    )
    fake, fake_audit = choose(
        fake_candidates,
        int(config["fake_count"]),
        int(protocol["seed"]) + 2000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
    )
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(args.protocol),
        "frozen_metrics_sha256": sha256(metrics_path),
        "frozen_model_sha256": sha256(model_path),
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
