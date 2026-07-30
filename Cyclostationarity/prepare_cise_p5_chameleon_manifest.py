from __future__ import annotations

import argparse
import json
from pathlib import Path

import prepare_cise_p3_chameleon_manifest as common
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create score-blind P5 Chameleon manifest."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cise_p5_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cise_p5/chameleon_manifest.json"),
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("p5_protocol", "p5_protocol_sha256"),
        ("p5_metrics", "p5_metrics_sha256"),
        ("p5_projection", "p5_projection_sha256"),
        (
            "p5_residual_calibrator",
            "p5_residual_calibrator_sha256",
        ),
        ("p5_predictor", "p5_predictor_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen P5 parent changed: {path}")
    metrics = json.loads(
        Path(str(parent["p5_metrics"])).read_text(encoding="utf-8")
    )
    if not metrics["frozen_before_confirmation"]:
        raise RuntimeError("P5 was not frozen before confirmation")
    if metrics["new_chameleon_images_read"] != 0:
        raise RuntimeError("P5 already read new Chameleon images")


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("P5 confirmation protocol is not locked")
    verify_parent(protocol)
    config = protocol["data"]
    forbidden_paths: set[str] = set()
    forbidden_hashes: set[str] = set()
    for name, expected in config["prior_manifests"].items():
        path = Path(str(name))
        if sha256(path).lower() != str(expected).lower():
            raise RuntimeError(f"Prior manifest changed: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for path_string, digest in common.prior_items(payload):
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
    real, real_audit = common.choose(
        real_candidates,
        int(config["real_count"]),
        int(protocol["seed"]) + 1000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    fake, fake_audit = common.choose(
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
