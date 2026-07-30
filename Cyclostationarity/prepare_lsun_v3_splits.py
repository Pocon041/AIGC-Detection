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
        description="Prepare frozen real-only LSUN V3 splits."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("csd_full_v3_lsun_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/csd_full_v3_lsun_real/split_manifest.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("LSUN V3 protocol is not locked")
    data = protocol["data"]
    resolution = int(protocol["representation"]["input_resolution"])
    required = sum(
        (
            int(data["pred_train_prefix_count"]),
            int(data["pred_validation_count"]),
            int(data["white_count"]),
            int(data["calibration_count"]),
        )
    )
    paths = image_files(Path(str(data["source"])))
    random.Random(int(protocol["seed"])).shuffle(paths)
    eligible = []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
            if width >= resolution and height >= resolution:
                eligible.append(path)
                if len(eligible) >= required:
                    break
        except OSError:
            continue
    counts = {
        "pred_train": int(data["pred_train_prefix_count"]),
        "pred_validation": int(data["pred_validation_count"]),
        "white": int(data["white_count"]),
        "calibration": int(data["calibration_count"]),
    }
    if len(eligible) < sum(counts.values()):
        raise ValueError("Not enough eligible LSUN real images")
    manifest: dict[str, object] = {
        "protocol_sha256": sha256(args.protocol),
        "source": str(data["source"]),
    }
    cursor = 0
    for name, count in counts.items():
        manifest[name] = [
            str(path) for path in eligible[cursor:cursor + count]
        ]
        cursor += count
    flattened = [
        path
        for name in counts
        for path in manifest[name]
    ]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("LSUN real-only split overlap")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "eligible": len(eligible),
                "selected": len(flattened),
                "manifest": str(args.output.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
