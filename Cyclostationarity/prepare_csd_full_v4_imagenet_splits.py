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
        description="Prepare detector-disjoint ImageNet-real V4 splits."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("csd_full_v4_imagenet_1k_protocol.json"),
    )
    return parser.parse_args()


def eligible(paths: list[Path], resolution: int) -> list[Path]:
    output = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                output.append(path)
        except OSError:
            continue
    return output


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("V4 protocol is not locked")
    data = protocol["data"]
    detector_manifest_path = Path(
        str(data["exclude_detector_manifest"])
    )
    if sha256(detector_manifest_path).lower() != str(
        data["exclude_detector_manifest_sha256"]
    ).lower():
        raise RuntimeError("Detector manifest hash mismatch")
    detector_manifest = json.loads(
        detector_manifest_path.read_text(encoding="utf-8")
    )
    excluded_names = {
        Path(path).name.lower()
        for split in ("train", "validation")
        for path in detector_manifest[split]["real"]
    }
    resolution = int(protocol["representation"]["input_resolution"])
    candidates = [
        path
        for path in eligible(
            image_files(Path(str(data["root"]))), resolution
        )
        if path.name.lower() not in excluded_names
    ]
    random.Random(int(protocol["seed"])).shuffle(candidates)
    counts = {
        "pred_train": int(data["pred_train_prefix_count"]),
        "pred_validation": int(data["pred_validation_count"]),
        "white": int(data["white_count"]),
        "calibration": int(data["calibration_count"]),
        "test_real": int(data["test_real_count"]),
    }
    needed = sum(counts.values())
    if len(candidates) < needed:
        raise RuntimeError(
            f"Need {needed} real images, only {len(candidates)} eligible"
        )
    manifest: dict[str, object] = {
        "protocol_sha256": sha256(args.protocol),
        "eligible_after_exclusion": len(candidates),
        "excluded_detector_real_basenames": len(excluded_names),
    }
    offset = 0
    for split, count in counts.items():
        selected = candidates[offset : offset + count]
        manifest[split] = [str(path) for path in selected]
        offset += count
    selected_paths = [
        path
        for split in counts
        for path in manifest[split]
    ]
    if len(selected_paths) != len(set(selected_paths)):
        raise RuntimeError("V4 split overlap detected")
    selected_names = {Path(path).name.lower() for path in selected_paths}
    if selected_names & excluded_names:
        raise RuntimeError("Detector real basename leaked into V4 split")
    output = Path(str(data["split_manifest"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "eligible_after_exclusion": len(candidates),
                "counts": counts,
                "manifest_sha256": sha256(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
