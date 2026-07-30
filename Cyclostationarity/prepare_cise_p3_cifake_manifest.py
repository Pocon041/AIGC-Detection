from __future__ import annotations

import json
from pathlib import Path

import prepare_cise_p3_chameleon_manifest as common
from cyclo_pilot.csd import protocol_from_json, sha256
from cyclo_pilot.data import image_files


PROTOCOL = Path("cise_p3_cifake_protocol.json")
OUTPUT = Path("outputs/cise_p3_cifake/manifest.json")


def main() -> None:
    protocol = protocol_from_json(PROTOCOL)
    if not protocol.get("locked"):
        raise RuntimeError("CIFAKE P3 protocol is not locked")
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
            raise RuntimeError(f"Frozen P3 parent changed: {path}")
    config = protocol["data"]
    root = Path(str(config["root"]))
    real_candidates = sorted(
        image_files(root / str(config["real_directory"]))
    )
    fake_candidates = sorted(
        image_files(root / str(config["fake_directory"]))
    )
    if len(real_candidates) != int(config["available_real"]):
        raise RuntimeError("CIFAKE real file count changed")
    if len(fake_candidates) != int(config["available_fake"]):
        raise RuntimeError("CIFAKE fake file count changed")
    selected_hashes: set[str] = set()
    real, real_audit = common.choose(
        real_candidates,
        int(config["selected_real"]),
        int(protocol["seed"]) + 1000,
        set(),
        set(),
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    fake, fake_audit = common.choose(
        fake_candidates,
        int(config["selected_fake"]),
        int(protocol["seed"]) + 2000,
        set(),
        set(),
        selected_hashes,
        int(config["minimum_width"]),
        int(config["minimum_height"]),
    )
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(PROTOCOL),
        "real_test": real,
        "fake_test": fake,
        "audit": {
            "selected_unique_content_count": len(selected_hashes),
            "real": real_audit,
            "fake": fake_audit,
            "scores_read_during_selection": 0,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "manifest": str(OUTPUT),
                "sha256": sha256(OUTPUT),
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
