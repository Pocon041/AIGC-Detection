from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare an expanded, score-blind, real-only visual OC manifest."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_visual_oc_expanded/real_manifest.csv")
    )
    parser.add_argument("--seed", type=int, default=20261441)
    return parser.parse_args()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.width >= 256 and image.height >= 256
    except Exception:
        return False


def ordered_files(root: Path, seed: int, source: str) -> list[Path]:
    paths = [
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]
    return sorted(
        paths,
        key=lambda path: hashlib.sha256(
            f"{seed}|{source}|{str(path).lower()}".encode()
        ).hexdigest(),
    )


def main() -> None:
    args = parse_args()
    roots = {
        "imagenet": Path(r"D:\Genimage-Tiny\imagenet_ai_0419_biggan\train\nature"),
        "coco_train": Path(r"D:\COCO\train2017"),
        "lsun": Path(r"D:\DIRE\data\train\lsun_bedroom\real"),
    }
    counts = {
        "reference_fit": 640,
        "threshold_calibration": 256,
        "heldout_gate": 128,
    }
    exclusion = set()
    development = pd.read_csv(
        "outputs/cise_p2_dev/genimage_development_features.csv",
        usecols=["path", "label"],
    )
    exclusion.update(
        development.loc[development["label"].eq("real"), "path"]
        .astype(str)
        .str.lower()
    )
    rows = []
    used_hashes = set()
    audit = {"seed": args.seed, "sources": {}, "excluded_development_real_paths": len(exclusion)}
    needed = sum(counts.values())
    for source, root in roots.items():
        selected = []
        invalid = 0
        duplicates = 0
        for path in ordered_files(root, args.seed, source):
            if str(path).lower() in exclusion:
                continue
            if not valid_image(path):
                invalid += 1
                continue
            content_hash = file_hash(path)
            if content_hash in used_hashes:
                duplicates += 1
                continue
            used_hashes.add(content_hash)
            selected.append((path, content_hash))
            if len(selected) == needed:
                break
        if len(selected) != needed:
            raise RuntimeError(f"Only {len(selected)} valid unique {source} images; need {needed}")
        offset = 0
        role_counts = {}
        for role, count in counts.items():
            for path, content_hash in selected[offset : offset + count]:
                rows.append(
                    {
                        "path": str(path),
                        "source": source,
                        "role": role,
                        "label": "real",
                        "generator": "real",
                        "content_id": content_hash,
                    }
                )
            role_counts[role] = count
            offset += count
        audit["sources"][source] = {
            "root": str(root),
            "selected": len(selected),
            "invalid_before_completion": invalid,
            "duplicate_content_before_completion": duplicates,
            "roles": role_counts,
        }
    frame = pd.DataFrame(rows)
    if frame["path"].str.lower().duplicated().any() or frame["content_id"].duplicated().any():
        raise RuntimeError("Expanded real manifest is not path/content disjoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    (args.output.parent / "manifest_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(frame.groupby(["source", "role"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
