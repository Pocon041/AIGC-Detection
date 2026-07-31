from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


SEED = 2026073001
PHASH_DISTANCE = 2
EXPECTED_PER_SOURCE = 384
ROLES = OrderedDict(
    [
        ("predictor_gate", 32),
        ("density_reference", 160),
        ("patch_calibration", 80),
        ("threshold_calibration", 56),
        ("heldout_gate", 56),
    ]
)
IMAGENET_ALLOWED_SPLITS = ("white", "calibration", "test_real")
CHECKPOINT_FIT_SPLITS = ("pred_train", "pred_validation")
EXPANDED_SOURCES = (
    "coco_train",
    "lsun",
    "flickr2k_hr",
    "div2k_train_hr",
)
ALL_SOURCES = ("imagenet", *EXPANDED_SOURCES)
EXPECTED_PARENT_HASHES = {
    "checkpoint": "534bef3e5597ff6bdc101b9fc085146c737ee8be2b9119ba615fb1bf78aed142",
    "split_manifest": "7d66e871772c3d2139a1deede477a6731d8e03130513d973d2734989daa89e33",
    "expanded_manifest": "3549316972cd5120a5b937596903f753b601821b073177af40d34b9b2f85b123",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_path(value: str | Path) -> str:
    return str(Path(value).resolve()).replace("/", "\\").casefold()


def seeded_key(*parts: object) -> str:
    payload = "|".join((str(SEED), *(str(part) for part in parts)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def phash64(path: Path) -> int:
    """Return the conventional 8x8 DCT perceptual hash as an unsigned integer."""
    with Image.open(path) as image:
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float64)
    n = 32
    positions = np.arange(n, dtype=np.float64)
    frequencies = np.arange(8, dtype=np.float64)[:, None]
    basis = np.cos(np.pi * (positions[None, :] + 0.5) * frequencies / n)
    basis *= np.sqrt(2.0 / n)
    basis[0] *= 1.0 / np.sqrt(2.0)
    low = (basis @ pixels @ basis.T).reshape(-1)
    threshold = float(np.median(low[1:]))
    result = 0
    for bit in low >= threshold:
        result = (result << 1) | int(bit)
    return result


def validate_parent(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen {name}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(
            f"Frozen {name} hash changed: expected {expected}, observed {observed}"
        )


def image_identity(path: Path) -> tuple[str, int]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.width < 256 or image.height < 256:
            raise RuntimeError(f"Image is smaller than 256x256: {path}")
    return sha256_file(path), phash64(path)


def connected_components(phashes: list[int]) -> list[list[int]]:
    parent = list(range(len(phashes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left in range(len(phashes)):
        for right in range(left + 1, len(phashes)):
            if (phashes[left] ^ phashes[right]).bit_count() <= PHASH_DISTANCE:
                union(left, right)
    groups: dict[int, list[int]] = {}
    for index in range(len(phashes)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def assign_imagenet_roles(rows: list[dict[str, object]]) -> None:
    """Keep every frozen candidate while putting each near-duplicate component in one role."""
    components = connected_components([int(row["phash_int"]) for row in rows])
    components.sort(
        key=lambda component: (
            -len(component),
            min(seeded_key("imagenet-component", rows[index]["path"]) for index in component),
        )
    )
    multi = [component for component in components if len(component) > 1]
    singles = [component[0] for component in components if len(component) == 1]
    capacities = tuple(ROLES.values())
    role_names = tuple(ROLES)
    memo: set[tuple[int, tuple[int, ...]]] = set()

    def place(position: int, remaining: tuple[int, ...]) -> list[int] | None:
        state = (position, remaining)
        if state in memo:
            return None
        if position == len(multi):
            return [] if sum(remaining) == len(singles) else None
        size = len(multi[position])
        choices = sorted(
            (index for index, capacity in enumerate(remaining) if capacity >= size),
            key=lambda index: (-remaining[index], role_names[index]),
        )
        for role_index in choices:
            updated = list(remaining)
            updated[role_index] -= size
            suffix = place(position + 1, tuple(updated))
            if suffix is not None:
                return [role_index, *suffix]
        memo.add(state)
        return None

    placement = place(0, capacities)
    if placement is None:
        sizes = sorted((len(component) for component in components), reverse=True)
        raise RuntimeError(f"Cannot assign ImageNet pHash components to frozen roles: {sizes}")
    remaining = list(capacities)
    for component, role_index in zip(multi, placement, strict=True):
        role = role_names[role_index]
        for index in component:
            rows[index]["role"] = role
        remaining[role_index] -= len(component)
    singles.sort(key=lambda index: seeded_key("imagenet-single", rows[index]["path"]))
    cursor = 0
    for role_index, count in enumerate(remaining):
        for index in singles[cursor : cursor + count]:
            rows[index]["role"] = role_names[role_index]
        cursor += count
    if cursor != len(singles) or any("role" not in row for row in rows):
        raise AssertionError("Incomplete deterministic ImageNet role assignment")


def read_imagenet_rows(split_path: Path) -> tuple[list[dict[str, object]], dict[str, int]]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    missing = set((*IMAGENET_ALLOWED_SPLITS, *CHECKPOINT_FIT_SPLITS)) - set(split)
    if missing:
        raise RuntimeError(f"Checkpoint split manifest is missing keys: {sorted(missing)}")
    excluded = {
        normalized_path(path)
        for key in CHECKPOINT_FIT_SPLITS
        for path in split[key]
    }
    candidates: list[tuple[str, str]] = []
    split_counts = {}
    for key in IMAGENET_ALLOWED_SPLITS:
        paths = [str(path) for path in split[key]]
        split_counts[key] = len(paths)
        candidates.extend((key, path) for path in paths)
    if len(candidates) != EXPECTED_PER_SOURCE:
        raise RuntimeError(
            f"ImageNet frozen candidate count is {len(candidates)}, expected {EXPECTED_PER_SOURCE}"
        )
    candidate_paths = [normalized_path(path) for _, path in candidates]
    if len(candidate_paths) != len(set(candidate_paths)):
        raise RuntimeError("Duplicate path among ImageNet allowed splits")
    overlap = set(candidate_paths) & excluded
    if overlap:
        raise RuntimeError(
            "ImageNet allowed splits overlap checkpoint predictor fitting/validation paths"
        )
    ordered = sorted(candidates, key=lambda item: seeded_key("imagenet", item[0], item[1]))
    rows: list[dict[str, object]] = []
    seen_content: set[str] = set()
    for source_split, value in ordered:
        path = Path(value)
        content_hash, perceptual_hash = image_identity(path)
        if content_hash in seen_content:
            raise RuntimeError("Exact-content duplicate among the 384 ImageNet candidates")
        seen_content.add(content_hash)
        rows.append(
            {
                "path": str(path),
                "source": "imagenet",
                "source_parent": "full_map_split_manifest",
                "source_split": source_split,
                "content_sha256": content_hash,
                "phash64": f"{perceptual_hash:016x}",
                "phash_int": perceptual_hash,
            }
        )
    assign_imagenet_roles(rows)
    return rows, split_counts


def read_expanded_candidates(path: Path) -> dict[str, list[dict[str, object]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "source", "content_sha256", "phash64", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError(f"Expanded manifest must contain {sorted(required)}")
        grouped = {source: [] for source in EXPANDED_SOURCES}
        for row in reader:
            source = str(row["source"])
            if source not in grouped:
                continue
            if str(row["label"]).strip().casefold() != "real":
                raise RuntimeError(f"Non-real row in required source {source}")
            content_hash = str(row["content_sha256"]).strip().casefold()
            phash_text = str(row["phash64"]).strip().casefold()
            if len(content_hash) != 64 or len(phash_text) != 16:
                raise RuntimeError(f"Malformed identity fields for {row['path']}")
            grouped[source].append(
                {
                    "path": str(row["path"]),
                    "source": source,
                    "source_parent": "realonly_expanded_predictor_manifest",
                    "source_split": "registered_real",
                    "content_sha256": content_hash,
                    "phash64": phash_text,
                    "phash_int": int(phash_text, 16),
                }
            )
    for source, rows in grouped.items():
        if len(rows) < EXPECTED_PER_SOURCE:
            raise RuntimeError(f"Only {len(rows)} candidates for {source}")
    return grouped


def conflicts_across_roles(
    perceptual_hash: int,
    role: str,
    selected: Iterable[dict[str, object]],
) -> bool:
    return any(
        str(prior["role"]) != role
        and (perceptual_hash ^ int(prior["phash_int"])).bit_count() <= PHASH_DISTANCE
        for prior in selected
    )


def select_expanded_source(
    source: str,
    candidates: list[dict[str, object]],
    selected: list[dict[str, object]],
    used_paths: set[str],
    used_content: set[str],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    ordered = sorted(candidates, key=lambda row: seeded_key(source, row["path"]))
    chosen: list[dict[str, object]] = []
    skipped = {"path_or_content_duplicate": 0, "cross_role_near_duplicate": 0}
    for role, needed in ROLES.items():
        role_rows = []
        for candidate in ordered:
            if candidate.get("selected"):
                continue
            path_key = normalized_path(str(candidate["path"]))
            content_hash = str(candidate["content_sha256"])
            if path_key in used_paths or content_hash in used_content:
                skipped["path_or_content_duplicate"] += 1
                continue
            perceptual_hash = int(candidate["phash_int"])
            if conflicts_across_roles(perceptual_hash, role, (*selected, *chosen)):
                skipped["cross_role_near_duplicate"] += 1
                continue
            candidate["selected"] = True
            row = dict(candidate)
            row["role"] = role
            role_rows.append(row)
            used_paths.add(path_key)
            used_content.add(content_hash)
            if len(role_rows) == needed:
                break
        if len(role_rows) != needed:
            raise RuntimeError(
                f"Only {len(role_rows)} eligible rows for {source}/{role}; need {needed}"
            )
        chosen.extend(role_rows)
    return chosen, skipped


def audit_rows(rows: list[dict[str, object]]) -> None:
    if len(rows) != len(ALL_SOURCES) * EXPECTED_PER_SOURCE:
        raise RuntimeError("Unexpected total manifest size")
    paths = [normalized_path(str(row["path"])) for row in rows]
    hashes = [str(row["content_sha256"]) for row in rows]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Duplicate path in final manifest")
    if len(hashes) != len(set(hashes)):
        raise RuntimeError("Exact-content duplicate in final manifest")
    for source in ALL_SOURCES:
        source_rows = [row for row in rows if row["source"] == source]
        for role, expected in ROLES.items():
            observed = sum(row["role"] == role for row in source_rows)
            if observed != expected:
                raise RuntimeError(f"Count mismatch for {source}/{role}: {observed}")
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            if rows[left]["role"] == rows[right]["role"]:
                continue
            distance = (
                int(rows[left]["phash_int"]) ^ int(rows[right]["phash_int"])
            ).bit_count()
            if distance <= PHASH_DISTANCE:
                raise RuntimeError(
                    "Cross-role pHash overlap remained after selection: "
                    f"distance={distance}, {rows[left]['path']} vs {rows[right]['path']}"
                )


def write_outputs(
    rows: list[dict[str, object]],
    output: Path,
    audit_path: Path,
    parent_paths: dict[str, Path],
    split_counts: dict[str, int],
    source_skips: dict[str, dict[str, int]],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            ALL_SOURCES.index(str(row["source"])),
            tuple(ROLES).index(str(row["role"])),
            seeded_key("output", row["source"], row["role"], row["path"]),
        ),
    )
    fields = (
        "path",
        "source",
        "source_parent",
        "source_split",
        "role",
        "label",
        "content_sha256",
        "phash64",
        "selection_seed",
        "selection_order",
    )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(ordered_rows):
            writer.writerow(
                {
                    **{field: row.get(field, "") for field in fields},
                    "label": "real",
                    "selection_seed": SEED,
                    "selection_order": index,
                }
            )
    audit = {
        "seed": SEED,
        "manifest_sha256": sha256_file(output),
        "parents": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in parent_paths.items()
        },
        "counts_per_source_role": {
            source: {
                role: sum(
                    row["source"] == source and row["role"] == role for row in rows
                )
                for role in ROLES
            }
            for source in ALL_SOURCES
        },
        "imagenet_allowed_split_counts": split_counts,
        "imagenet_overlap_with_checkpoint_fit_splits": 0,
        "cross_role_exact_content_overlap": 0,
        "cross_role_phash_distance_at_most_2_overlap": 0,
        "expanded_source_skips": source_skips,
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")


def build(project_root: Path, output: Path, audit_path: Path) -> None:
    checkpoint = project_root / "outputs/csd_full_v4_imagenet_1k/full_map_predictor_checkpoint.pt"
    split_manifest = project_root / "outputs/csd_full_v4_imagenet_1k/split_manifest.json"
    expanded_manifest = project_root / "outputs/realonly_expanded_predictor/real_manifest.csv"
    parent_paths = {
        "checkpoint": checkpoint,
        "split_manifest": split_manifest,
        "expanded_manifest": expanded_manifest,
    }
    for name, path in parent_paths.items():
        validate_parent(path, EXPECTED_PARENT_HASHES[name], name)
    rows, split_counts = read_imagenet_rows(split_manifest)
    used_paths = {normalized_path(str(row["path"])) for row in rows}
    used_content = {str(row["content_sha256"]) for row in rows}
    expanded = read_expanded_candidates(expanded_manifest)
    source_skips = {}
    for source in EXPANDED_SOURCES:
        chosen, skipped = select_expanded_source(
            source, expanded[source], rows, used_paths, used_content
        )
        rows.extend(chosen)
        source_skips[source] = skipped
    audit_rows(rows)
    write_outputs(rows, output, audit_path, parent_paths, split_counts, source_skips)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the frozen source-balanced real-only CITS manifest."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/realonly_cits/real_manifest.csv"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("outputs/realonly_cits/manifest_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output = args.output if args.output.is_absolute() else project_root / args.output
    audit_path = args.audit if args.audit.is_absolute() else project_root / args.audit
    build(project_root, output, audit_path)
    print(f"Wrote {output}")
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
