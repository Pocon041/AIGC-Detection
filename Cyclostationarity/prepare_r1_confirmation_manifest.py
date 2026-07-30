from __future__ import annotations

import argparse
import json
from pathlib import Path

import prepare_cise_p3_chameleon_manifest as common
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("r1_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/r1_confirmation/manifest.json"),
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("r1_protocol", "r1_protocol_sha256"),
        ("r1_checkpoint", "r1_checkpoint_sha256"),
        ("r1_training_metrics", "r1_training_metrics_sha256"),
        ("r1_development_metrics", "r1_development_metrics_sha256"),
        ("r1_train_manifest", "r1_train_manifest_sha256"),
        ("r1_registered_real_scores", "r1_registered_real_scores_sha256"),
        ("r1_old_chameleon_scores", "r1_old_chameleon_scores_sha256"),
        (
            "prior_exclusion_registry",
            "prior_exclusion_registry_sha256",
        ),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")
    metrics = json.loads(
        Path(str(parent["r1_development_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    if not metrics["gate_passed"]:
        raise RuntimeError("R1 development gate failed")


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("R1 confirmation protocol is not locked")
    verify(protocol)
    registry = json.loads(
        Path(
            str(protocol["parent"]["prior_exclusion_registry"])
        ).read_text(encoding="utf-8")
    )
    forbidden_paths = {
        str(row["path"]).lower() for row in registry["records"]
    }
    forbidden_hashes = {
        str(row["sha256"]).lower() for row in registry["records"]
    }
    config = protocol["data"]
    root = Path(str(config["root"]))
    selected_hashes: set[str] = set()
    real, real_audit = common.choose(
        sorted(image_files(root / str(config["real_directory"]))),
        int(config["real_count"]),
        int(protocol["seed"]) + 1000,
        forbidden_paths,
        forbidden_hashes,
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    fake, fake_audit = common.choose(
        sorted(image_files(root / str(config["fake_directory"]))),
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
                "sha256": sha256(args.output),
                "audit": manifest["audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
