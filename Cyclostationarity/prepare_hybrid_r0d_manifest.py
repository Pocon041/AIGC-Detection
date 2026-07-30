from __future__ import annotations

import argparse
import json
from pathlib import Path

import prepare_cise_p3_chameleon_manifest as common
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare score-blind hybrid R0-D2b confirmation."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("hybrid_r0d_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/hybrid_r0d_confirmation/manifest.json"
        ),
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        ("r0_protocol", "r0_protocol_sha256"),
        ("r0_checkpoint", "r0_checkpoint_sha256"),
        ("r0_training_metrics", "r0_training_metrics_sha256"),
        ("r0_development_metrics", "r0_development_metrics_sha256"),
        ("r0_registered_real_scores", "r0_registered_real_scores_sha256"),
        ("r0_old_chameleon_scores", "r0_old_chameleon_scores_sha256"),
        ("bank_v1_protocol", "bank_v1_protocol_sha256"),
        (
            "expert_calibration_paths_and_d2b",
            "expert_calibration_paths_and_d2b_sha256",
        ),
        (
            "fusion_calibration_paths_and_d2b",
            "fusion_calibration_paths_and_d2b_sha256",
        ),
        ("codec_code", "codec_code_sha256"),
        (
            "prior_exclusion_registry",
            "prior_exclusion_registry_sha256",
        ),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Hybrid confirmation protocol is not locked")
    verify(protocol)
    registry = json.loads(
        Path(
            str(protocol["parent"]["prior_exclusion_registry"])
        ).read_text(encoding="utf-8")
    )
    if not registry["built_before_new_confirmation_scores"]:
        raise RuntimeError("Exclusion registry was not pre-score")
    forbidden_paths = {
        str(row["path"]).lower() for row in registry["records"]
    }
    forbidden_hashes = {
        str(row["sha256"]).lower() for row in registry["records"]
    }
    config = protocol["data"]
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
    args.output.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "sha256": sha256(args.output),
                "real": len(real),
                "fake": len(fake),
                "audit": manifest["audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
