"""Build the score-blind LPICS P0b GenImage v1 evaluation manifest.

Only ``path``, ``label``, and ``generator`` are loaded from the frozen parent
CSV.  No precomputed feature or score column is materialized or used.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "outputs" / "cise_p3_dev" / "genimage_development_features.csv"
OUTPUT_DIR = ROOT / "outputs" / "lpics_p0b_genimage_v1"
MANIFEST = OUTPUT_DIR / "manifest.csv"
AUDIT = OUTPUT_DIR / "manifest_audit.json"

EXPECTED_PARENT_SHA256 = (
    "0f8e4fe1a913c57b7b4c8a3678c7b72082bfba7d87e00638a8ae2e0fb24e0bc2"
)
EXPECTED_ROWS = 896
FAKE_GENERATORS = ("adm", "glide", "midjourney", "sdv5", "vqdm", "wukong")
OUTPUT_COLUMNS = (
    "row_index",
    "path",
    "label",
    "generator",
    "content_sha256",
    "file_size_bytes",
    "source_format",
    "suffix",
    "oriented_width",
    "oriented_height",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    atomic_write_bytes(path, payload)


def load_parent() -> pd.DataFrame:
    observed_hash = sha256_file(PARENT)
    if observed_hash != EXPECTED_PARENT_SHA256:
        raise RuntimeError(
            "frozen parent SHA256 mismatch: "
            f"expected {EXPECTED_PARENT_SHA256}, observed {observed_hash}"
        )
    # The explicit usecols boundary is security/scientific hygiene: feature
    # columns are not loaded into the DataFrame and cannot influence selection.
    frame = pd.read_csv(
        PARENT,
        usecols=["path", "label", "generator"],
        dtype={"path": "string", "label": "string", "generator": "string"},
        keep_default_na=False,
    )
    if list(frame.columns) != ["path", "label", "generator"]:
        frame = frame.loc[:, ["path", "label", "generator"]]
    return frame


def validate_parent(frame: pd.DataFrame) -> dict[str, Any]:
    if len(frame) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS} rows, observed {len(frame)}")
    if frame.isna().any().any() or (frame == "").any().any():
        raise RuntimeError("path, label, and generator must be non-empty")

    label_counts = Counter(frame["label"].astype(str))
    if label_counts != {"real": 128, "fake": 768}:
        raise RuntimeError(f"unexpected label counts: {dict(label_counts)}")

    real = frame.loc[frame["label"].eq("real")]
    fake = frame.loc[frame["label"].eq("fake")]
    real_generator_counts = Counter(real["generator"].astype(str))
    if real_generator_counts != {"real": 128}:
        raise RuntimeError(
            f"unexpected real generator counts: {dict(real_generator_counts)}"
        )
    fake_generator_counts = Counter(fake["generator"].astype(str))
    expected_fake = {generator: 128 for generator in FAKE_GENERATORS}
    if fake_generator_counts != expected_fake:
        raise RuntimeError(
            f"unexpected fake generator counts: {dict(fake_generator_counts)}"
        )
    if any("chameleon" in str(path).casefold() for path in frame["path"]):
        raise RuntimeError("hard deny: frozen parent contains a Chameleon path")

    return {
        "total": int(len(frame)),
        "by_label": dict(sorted(label_counts.items())),
        "real_by_generator": dict(sorted(real_generator_counts.items())),
        "fake_by_generator": dict(sorted(fake_generator_counts.items())),
    }


def inspect_image(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    if not path.is_absolute():
        raise RuntimeError(f"path is not absolute: {path_text}")
    if not path.is_file():
        raise RuntimeError(f"image does not exist: {path_text}")

    file_size = path.stat().st_size
    content_hash = sha256_file(path)
    with Image.open(path) as image:
        source_format = image.format
        if not source_format:
            raise RuntimeError(f"Pillow could not identify source format: {path_text}")
        oriented = ImageOps.exif_transpose(image)
        width, height = oriented.size
        oriented.load()
    if width < 256 or height < 256:
        raise RuntimeError(
            f"EXIF-oriented dimensions are below 256: {path_text} ({width}x{height})"
        )
    return {
        "content_sha256": content_hash,
        "file_size_bytes": int(file_size),
        "source_format": str(source_format),
        "suffix": path.suffix,
        "oriented_width": int(width),
        "oriented_height": int(height),
    }


def build_manifest(frame: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    normalized_paths: set[str] = set()
    content_hashes: set[str] = set()
    for row_index, row in frame.iterrows():
        path_text = str(row["path"])
        normalized_path = os.path.normcase(os.path.abspath(path_text))
        if normalized_path in normalized_paths:
            raise RuntimeError(f"duplicate absolute path: {path_text}")
        normalized_paths.add(normalized_path)

        identity = inspect_image(path_text)
        content_hash = str(identity["content_sha256"])
        if content_hash in content_hashes:
            raise RuntimeError(f"duplicate content SHA256: {path_text}")
        content_hashes.add(content_hash)
        output.append(
            {
                "row_index": int(row_index),
                "path": path_text,
                "label": str(row["label"]),
                "generator": str(row["generator"]),
                **identity,
            }
        )
    if [row["row_index"] for row in output] != list(range(EXPECTED_ROWS)):
        raise RuntimeError("parent row order/index was not preserved")
    return output


def manifest_semantic_sha256(rows: list[dict[str, Any]]) -> str:
    # Canonical JSON separates semantic identity from CSV quoting/newlines.
    canonical = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(canonical)


def main() -> None:
    frame = load_parent()
    counts = validate_parent(frame)
    rows = build_manifest(frame)

    csv_payload = pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(
        None, index=False, lineterminator="\n"
    ).encode("utf-8")
    atomic_write_bytes(MANIFEST, csv_payload)
    manifest_hash = sha256_file(MANIFEST)
    semantic_hash = manifest_semantic_sha256(rows)

    formats = Counter(str(row["source_format"]) for row in rows)
    suffixes = Counter(str(row["suffix"]) for row in rows)
    audit: dict[str, Any] = {
        "schema_version": "lpics_p0b_genimage_manifest_v1",
        "parent_path": str(PARENT),
        "parent_sha256": EXPECTED_PARENT_SHA256,
        "manifest_path": str(MANIFEST),
        "manifest_sha256": manifest_hash,
        "manifest_semantic_sha256": semantic_hash,
        "row_order": "identical_to_parent",
        "columns_loaded_from_parent": ["path", "label", "generator"],
        "feature_columns_ignored": True,
        "no_score_computed": True,
        "counts": counts,
        "path_count": len(rows),
        "unique_normalized_path_count": len(
            {os.path.normcase(os.path.abspath(str(row["path"]))) for row in rows}
        ),
        "unique_content_sha256_count": len(
            {str(row["content_sha256"]) for row in rows}
        ),
        "source_format_counts": dict(sorted(formats.items())),
        "suffix_counts": dict(sorted(suffixes.items())),
        "minimum_oriented_width": min(int(row["oriented_width"]) for row in rows),
        "minimum_oriented_height": min(int(row["oriented_height"]) for row in rows),
        "chameleon_filesystem_access_count": 0,
    }
    atomic_write_json(AUDIT, audit)

    print(f"rows={len(rows)}")
    print(f"parent_sha256={EXPECTED_PARENT_SHA256}")
    print(f"manifest_sha256={manifest_hash}")
    print(f"manifest_semantic_sha256={semantic_hash}")
    print(f"audit_sha256={sha256_file(AUDIT)}")


if __name__ == "__main__":
    main()
