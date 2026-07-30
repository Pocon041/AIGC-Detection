from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from cyclo_pilot.csd import protocol_from_json, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze new D2b augmentation and confirmation pairs."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("crpt_d2b_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/crpt_d2b/manifest.json"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("d1_protocol", "d1_protocol_sha256"),
        ("d1_dda_manifest", "d1_dda_manifest_sha256"),
        ("d2_development_metrics", "d2_development_metrics_sha256"),
        ("d2_development_scores", "d2_development_scores_sha256"),
        ("d2_development_model", "d2_development_model_sha256"),
        ("d2_genimage_metrics", "d2_genimage_metrics_sha256"),
        ("detailed_feature_code", "detailed_feature_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def old_names_and_hashes(
    manifest_path: Path,
) -> tuple[set[str], set[str]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    hashes: set[str] = set()
    for pair in payload["pairs"]:
        names.add(str(pair["name"]))
        hashes.add(str(pair["real"]["sha256"]).lower())
        hashes.update(
            str(row["sha256"]).lower()
            for row in pair["fake"].values()
        )
    return names, hashes


def image_record(path: Path) -> dict[str, object]:
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
    if width < 256 or height < 256:
        raise ValueError("image too small")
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
        raise RuntimeError("CRPT D2b protocol is not locked")
    verify_parents(protocol)
    parent = protocol["parent"]
    old_names, old_hashes = old_names_and_hashes(
        Path(str(parent["d1_dda_manifest"]))
    )
    data = protocol["data"]
    real_root = Path(str(data["coco_val_real_root"]))
    dda_root = Path(str(data["dda_coco_root"]))
    generators = [str(value) for value in data["generators"]]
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
    common = sorted(set.intersection(*name_sets) - old_names)
    random.Random(int(protocol["seed"]) + 1000).shuffle(common)
    augmentation_count = int(
        data["new_augmentation_train_pair_count"]
    )
    confirmation_count = int(data["new_confirmation_pair_count"])
    total = augmentation_count + confirmation_count
    selected_hashes = set(old_hashes)
    selected: list[dict[str, object]] = []
    rejected_duplicate = 0
    rejected_size_or_read = 0
    for name in common:
        paths = {
            "real": real_root / name,
            **{
                generator: dda_root / generator / "val2017" / name
                for generator in generators
            },
        }
        try:
            records = {
                key: image_record(path) for key, path in paths.items()
            }
        except (OSError, ValueError):
            rejected_size_or_read += 1
            continue
        hashes = [
            str(record["sha256"]) for record in records.values()
        ]
        if (
            len(set(hashes)) != len(hashes)
            or any(value in selected_hashes for value in hashes)
        ):
            rejected_duplicate += 1
            continue
        selected_hashes.update(hashes)
        selected.append(
            {
                "name": name,
                "real": records["real"],
                "fake": {
                    generator: records[generator]
                    for generator in generators
                },
            }
        )
        if len(selected) == total:
            break
    if len(selected) != total:
        raise RuntimeError(
            f"Requested {total} new pairs, selected {len(selected)}"
        )
    manifest = {
        "selection_before_scores": True,
        "protocol_sha256": sha256(args.protocol),
        "excluded_d1_development_name_count": len(old_names),
        "common_names_after_exclusion": len(common),
        "generators": generators,
        "augmentation_train": selected[:augmentation_count],
        "confirmation_test": selected[augmentation_count:],
        "audit": {
            "scores_read_during_selection": 0,
            "augmentation_pair_count": augmentation_count,
            "confirmation_pair_count": confirmation_count,
            "selected_image_count": total * (len(generators) + 1),
            "rejected_duplicate": rejected_duplicate,
            "rejected_size_or_read": rejected_size_or_read,
            "cross_split_name_overlap": 0,
            "cross_split_exact_content_overlap": 0,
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
                "augmentation_pairs": augmentation_count,
                "confirmation_pairs": confirmation_count,
                "audit": manifest["audit"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
