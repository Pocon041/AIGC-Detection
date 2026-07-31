"""Build the metadata-only PATCH-MIL P0 preflight manifest.

This program is intentionally forbidden from opening image paths.  It reads one
historical score CSV, deterministically selects rows, and writes only CSV/JSON
metadata artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "outputs" / "cise_p3_dev" / "genimage_development_scores.csv"
OUTPUT = ROOT / "outputs" / "patch_mil_p0"
MANIFEST = OUTPUT / "manifest.csv"
AUDIT = OUTPUT / "manifest_audit.json"
SEED = 2026073104
GENERATORS = ("adm", "glide", "midjourney", "sdv5", "vqdm", "wukong")
N_PER_CLASS_PER_GROUP = 20
EXPECTED_PARENT_SHA256 = "c8c0acf0c80c8bcd2e38c6d0ad66ee03e1acd6352eed322c3b5dfd77830ee47a"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_hash(path: str) -> str:
    # The path is hashed exactly as stored in the parent CSV: no normalization.
    return sha256_bytes(f"{SEED}|{path}".encode("utf-8"))


def load_parent_rows() -> list[dict[str, str]]:
    with INPUT.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "path",
        "source",
        "role",
        "label",
        "generator",
        "content_id",
        "S_P3",
    }
    missing = required.difference(rows[0] if rows else ())
    if missing:
        raise ValueError(f"parent CSV is missing required columns: {sorted(missing)}")
    return rows


def validate_parent(rows: list[dict[str, str]]) -> None:
    if len(rows) != 896:
        raise ValueError(f"expected 896 parent rows, found {len(rows)}")
    if any("chameleon" in row["path"].casefold() for row in rows):
        raise ValueError("hard deny: parent CSV contains a Chameleon path")
    paths = [row["path"].casefold() for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("parent paths are not unique under case-folding")
    real = [row for row in rows if row["label"] == "real"]
    fake = [row for row in rows if row["label"] == "fake"]
    if len(real) != 128 or len(fake) != 768:
        raise ValueError("expected exactly 128 real and 768 fake parent rows")
    counts = Counter(row["generator"] for row in fake)
    expected = {generator: 128 for generator in GENERATORS}
    if counts != expected:
        raise ValueError(f"unexpected fake-generator counts: {dict(counts)}")
    if any(row["generator"] != "real" for row in real):
        raise ValueError("all real rows must have generator=real")
    if any(
        not Path(row["path"]).name.casefold().startswith("ilsvrc2012_val_")
        or Path(row["path"]).suffix.casefold() != ".jpeg"
        for row in real
    ):
        raise ValueError("all real rows must be ILSVRC2012_val_*.JPEG")
    if any(not math.isfinite(float(row["S_P3"])) for row in rows):
        raise ValueError("all parent S_P3 values must be finite")
    if {row["source"] for row in rows} != {"genimage"}:
        raise ValueError("parent source must be exactly genimage")
    if {row["role"] for row in rows} != {"development_test"}:
        raise ValueError("parent role must be exactly development_test")
    content_ids = [row["content_id"].casefold() for row in rows]
    if len(content_ids) != len(set(content_ids)):
        raise ValueError("parent content_id values are not unique under case-folding")


def ordered(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: (selection_hash(row["path"]), row["path"]))


def build_manifest(rows: list[dict[str, str]]) -> list[dict[str, str | int]]:
    real_selected = ordered([row for row in rows if row["label"] == "real"])[:120]
    fake_selected = {
        generator: ordered(
            [
                row
                for row in rows
                if row["label"] == "fake" and row["generator"] == generator
            ]
        )[:N_PER_CLASS_PER_GROUP]
        for generator in GENERATORS
    }

    output: list[dict[str, str | int]] = []
    for fold_index, generator in enumerate(GENERATORS):
        group_id = f"g{fold_index}_{generator}"
        fold_id = f"fold{fold_index}_holdout_{generator}"
        real_chunk = real_selected[
            fold_index * N_PER_CLASS_PER_GROUP : (fold_index + 1)
            * N_PER_CLASS_PER_GROUP
        ]
        for row in [*real_chunk, *fake_selected[generator]]:
            output.append(
                {
                    "manifest_row_id": len(output),
                    "fold_id": fold_id,
                    "group_id": group_id,
                    "path": row["path"],
                    "source": row["source"],
                    "role": row["role"],
                    "label": row["label"],
                    "generator": row["generator"],
                    "paired_generator": generator,
                    "content_id": row["content_id"],
                    "selection_sha256": selection_hash(row["path"]),
                    "S_P3": row["S_P3"],
                }
            )
    return output


def validate_manifest(rows: list[dict[str, str | int]]) -> dict[str, object]:
    paths = [str(row["path"]) for row in rows]
    labels = Counter(str(row["label"]) for row in rows)
    groups = Counter(str(row["group_id"]) for row in rows)
    generator_counts = Counter(
        str(row["generator"]) for row in rows if row["label"] == "fake"
    )
    if len(rows) != 240:
        raise ValueError(f"expected 240 selected rows, found {len(rows)}")
    if len(set(path.casefold() for path in paths)) != 240:
        raise ValueError("selected paths are not unique under case-folding")
    content_ids = [str(row["content_id"]).casefold() for row in rows]
    if len(set(content_ids)) != 240:
        raise ValueError("selected content_id values are not unique under case-folding")
    if any("chameleon" in path.casefold() for path in paths):
        raise ValueError("hard deny: selected manifest contains a Chameleon path")
    if labels != {"real": 120, "fake": 120}:
        raise ValueError(f"unexpected manifest labels: {dict(labels)}")
    if generator_counts != {generator: 20 for generator in GENERATORS}:
        raise ValueError(f"unexpected selected fake counts: {dict(generator_counts)}")
    if set(groups.values()) != {40} or len(groups) != 6:
        raise ValueError(f"each of six groups must contain 40 rows: {dict(groups)}")
    for generator in GENERATORS:
        group_rows = [row for row in rows if row["paired_generator"] == generator]
        group_labels = Counter(str(row["label"]) for row in group_rows)
        if group_labels != {"real": 20, "fake": 20}:
            raise ValueError(f"unbalanced paired group for {generator}: {group_labels}")
        if any(
            row["generator"] != generator
            for row in group_rows
            if row["label"] == "fake"
        ):
            raise ValueError(f"wrong fake generator in group {generator}")
    extension_by_label = {
        label: dict(sorted(Counter(
            Path(str(row["path"])).suffix.casefold()
            for row in rows if row["label"] == label
        ).items()))
        for label in ("real", "fake")
    }
    directory_by_label = {
        label: dict(sorted(Counter(
            "nature" if "\\nature\\" in str(row["path"]).casefold()
            else "ai" if "\\ai\\" in str(row["path"]).casefold()
            else "other"
            for row in rows if row["label"] == label
        ).items()))
        for label in ("real", "fake")
    }
    expected_extensions = {"real": {".jpeg": 120}, "fake": {".png": 120}}
    expected_directories = {"real": {"nature": 120}, "fake": {"ai": 120}}
    real_basename_count = sum(
        row["label"] == "real"
        and Path(str(row["path"])).name.casefold().startswith("ilsvrc2012_val_")
        and Path(str(row["path"])).suffix.casefold() == ".jpeg"
        for row in rows
    )
    if extension_by_label != expected_extensions:
        raise ValueError(f"registered extension confound changed: {extension_by_label}")
    if directory_by_label != expected_directories:
        raise ValueError(f"registered directory confound changed: {directory_by_label}")
    if real_basename_count != 120:
        raise ValueError(f"expected 120 ILSVRC2012_val real basenames, found {real_basename_count}")
    return {
        "row_count": len(rows),
        "unique_path_count_casefold": len(set(path.casefold() for path in paths)),
        "unique_content_id_count_casefold": len(set(content_ids)),
        "label_counts": dict(sorted(labels.items())),
        "fake_generator_counts": dict(sorted(generator_counts.items())),
        "group_counts": dict(sorted(groups.items())),
        "chameleon_path_count": sum("chameleon" in path.casefold() for path in paths),
        "finite_p3_count": sum(math.isfinite(float(row["S_P3"])) for row in rows),
        "source_counts": dict(sorted(Counter(str(row["source"]) for row in rows).items())),
        "role_counts": dict(sorted(Counter(str(row["role"]) for row in rows).items())),
        "path_extension_by_label": extension_by_label,
        "directory_role_marker_by_label": directory_by_label,
        "extension_perfectly_predicts_label": extension_by_label == expected_extensions,
        "directory_marker_perfectly_predicts_label": directory_by_label == expected_directories,
        "real_ilsvrc2012_val_basename_count": real_basename_count,
        "known_provenance_confound": "extension and nature/ai directory marker each perfectly separate labels in this development manifest; neither may enter a model",
        "pretraining_provenance_limitation": "ResNet50 public weights are ImageNet-train pretrained; standard train/val split implies no claimed exact overlap, but local weights cannot prove training membership and semantic control cannot prove absence of overlap",
    }


def write_bytes_if_absent_or_identical(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"refusing to overwrite a different locked preflight artifact: {path}")
        return
    path.write_bytes(payload)


def main() -> None:
    observed_parent_hash = sha256_file(INPUT)
    if observed_parent_hash != EXPECTED_PARENT_SHA256:
        raise ValueError(
            f"parent CSV hash drift: {observed_parent_hash} != {EXPECTED_PARENT_SHA256}"
        )
    parent = load_parent_rows()
    validate_parent(parent)
    rows = build_manifest(parent)
    selected_audit = validate_manifest(rows)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    import io

    manifest_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(manifest_buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    manifest_bytes = manifest_buffer.getvalue().encode("utf-8")
    write_bytes_if_absent_or_identical(MANIFEST, manifest_bytes)

    audit = {
        "status": "preflight_metadata_only",
        "protocol_locked": False,
        "seed": SEED,
        "selection_key": "sha256(utf8(decimal_seed + '|' + exact_parent_csv_path))",
        "generator_order": list(GENERATORS),
        "parent_csv": str(INPUT.relative_to(ROOT)).replace("\\", "/"),
        "parent_csv_sha256": observed_parent_hash,
        "parent_row_count": len(parent),
        "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "manifest_sha256": sha256_file(MANIFEST),
        "selected": selected_audit,
        "preflight_access": {
            "parent_csv_reads": 1,
            "image_files_opened": 0,
            "image_files_decoded": 0,
            "image_files_hashed": 0,
            "model_forwards": 0,
            "chameleon_rows_read": 0,
            "chameleon_paths_selected": 0,
        },
        "scope": "historical GenImage development reuse; not confirmation",
    }
    audit_bytes = (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    write_bytes_if_absent_or_identical(AUDIT, audit_bytes)


if __name__ == "__main__":
    main()
