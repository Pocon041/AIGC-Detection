"""Prepare the fresh-real manifest for the formal SRN-CPL ECG D0 gate.

The builder is deliberately closed over two frozen real-only CSV parents.  It
does not enumerate image roots, decode images, or expose a dataset argument.
Selection is based only on identity metadata already present in the parents.

This file may be imported and tested before the one-shot ``main`` is run.  The
formal output is not created merely by importing the module.
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


ROOT = Path(__file__).resolve().parent
PARENT_MANIFEST = (
    ROOT / "outputs" / "realonly_expanded_predictor" / "real_manifest.csv"
)
EXCLUSION_CROSSWALK = (
    ROOT / "outputs" / "realonly_lpics_p0" / "real_crosswalk.csv"
)
OUTPUT_DIR = ROOT / "outputs" / "realonly_srn_cpl_ecg_d0"
OUTPUT_MANIFEST = OUTPUT_DIR / "fresh_real_manifest.csv"
OUTPUT_AUDIT = OUTPUT_DIR / "manifest_audit.json"

EXPECTED_PARENT_SHA256 = (
    "3549316972cd5120a5b937596903f753b601821b073177af40d34b9b2f85b123"
)
EXPECTED_CROSSWALK_SHA256 = (
    "64a076aecd148d5b0f3fb1d1d62b1ed493ceff69430079716495d34c4c48f6de"
)
EXPECTED_PARENT_ROWS = 4100
EXPECTED_CROSSWALK_ROWS = 720

SELECTION_SEED = 2026073107
PHASH_HAMMING_EXCLUSION_RADIUS = 8
INTERNAL_SOURCES = (
    "imagenet",
    "coco_train",
    "lsun",
    "flickr2k_hr",
    "div2k_train_hr",
)
EXTERNAL_SOURCE = "div2k_valid_hr"
EXTERNAL_ROLE = "external_real_heldout"
EXTERNAL_ROWS = 100
ROLE_COUNTS = (
    ("model_train", 64),
    ("conditional_gate", 32),
    ("score_fit", 64),
    ("threshold_calibration", 64),
    ("internal_heldout", 64),
)
INTERNAL_ROWS_PER_SOURCE = sum(count for _, count in ROLE_COUNTS)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
PHASH64_PATTERN = re.compile(r"[0-9a-f]{16}")

OUTPUT_COLUMNS = (
    "row_index",
    "path",
    "normalized_path",
    "source",
    "role",
    "label",
    "content_sha256",
    "phash64",
    "selection_seed",
    "selection_order_within_source",
    "role_order_within_source",
    "parent_row_index",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_path(value: object) -> str:
    """Return a stable case-insensitive Windows path identity.

    The manifests contain absolute Windows paths.  ``ntpath`` is used
    explicitly so this identity rule remains reproducible when unit tests run
    from a non-Windows host.
    """

    text = str(value).strip().replace("/", "\\")
    if not text:
        raise ValueError("empty path")
    return ntpath.normpath(text).casefold()


def normalize_sha256(value: object) -> str:
    text = str(value).strip().casefold()
    if not SHA256_PATTERN.fullmatch(text):
        raise ValueError(f"invalid SHA-256 identity: {value!r}")
    return text


def parse_phash64(value: object) -> int:
    text = str(value).strip().casefold()
    if text.startswith("0x"):
        text = text[2:]
    if not PHASH64_PATTERN.fullmatch(text):
        raise ValueError(f"invalid 64-bit perceptual hash: {value!r}")
    return int(text, 16)


def format_phash64(value: int) -> str:
    if value < 0 or value >= 2**64:
        raise ValueError("pHash value is outside unsigned 64-bit range")
    return f"{value:016x}"


def hamming64(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def selection_key(path: str, source: str, digest: str, seed: int) -> str:
    payload = f"{seed}|{source}|{normalize_path(path)}|{digest}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_csv_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=list(columns),
        dtype={column: "string" for column in columns},
        keep_default_na=False,
    )
    return frame.loc[:, list(columns)]


def load_frozen_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    parent_hash = sha256_file(PARENT_MANIFEST)
    if parent_hash != EXPECTED_PARENT_SHA256:
        raise RuntimeError(
            "expanded-real parent SHA-256 mismatch: "
            f"expected {EXPECTED_PARENT_SHA256}, observed {parent_hash}"
        )
    crosswalk_hash = sha256_file(EXCLUSION_CROSSWALK)
    if crosswalk_hash != EXPECTED_CROSSWALK_SHA256:
        raise RuntimeError(
            "historical crosswalk SHA-256 mismatch: "
            f"expected {EXPECTED_CROSSWALK_SHA256}, observed {crosswalk_hash}"
        )

    parent = _read_csv_columns(
        PARENT_MANIFEST,
        ("path", "source", "content_sha256", "phash64", "label"),
    )
    crosswalk = _read_csv_columns(
        EXCLUSION_CROSSWALK,
        ("path", "source", "content_sha256", "phash64", "label"),
    )
    if len(parent) != EXPECTED_PARENT_ROWS:
        raise RuntimeError(
            f"expected {EXPECTED_PARENT_ROWS} parent rows, observed {len(parent)}"
        )
    if len(crosswalk) != EXPECTED_CROSSWALK_ROWS:
        raise RuntimeError(
            "expected "
            f"{EXPECTED_CROSSWALK_ROWS} crosswalk rows, observed {len(crosswalk)}"
        )
    return parent, crosswalk


def _validate_real_only(frame: pd.DataFrame, name: str) -> None:
    if frame.isna().any().any():
        raise RuntimeError(f"{name} contains missing identity metadata")
    if not frame["label"].astype(str).eq("real").all():
        raise RuntimeError(f"{name} is not real-only")


def canonicalize_identity_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    required = {"path", "source", "content_sha256", "phash64", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"{name} is missing columns: {sorted(missing)}")
    _validate_real_only(frame, name)
    output = frame.loc[:, ["path", "source", "content_sha256", "phash64", "label"]].copy()
    output["path"] = output["path"].astype(str)
    output["source"] = output["source"].astype(str)
    output["label"] = output["label"].astype(str)
    output["_normalized_path"] = output["path"].map(normalize_path)
    output["_sha256"] = output["content_sha256"].map(normalize_sha256)
    output["_phash_int"] = output["phash64"].map(parse_phash64)
    output["content_sha256"] = output["_sha256"]
    output["phash64"] = output["_phash_int"].map(format_phash64)
    output["_parent_row_index"] = list(range(len(output)))
    return output


def validate_parent_inventory(parent: pd.DataFrame) -> dict[str, int]:
    allowed = set(INTERNAL_SOURCES) | {EXTERNAL_SOURCE}
    observed = set(parent["source"].astype(str))
    if observed != allowed:
        raise RuntimeError(
            f"unexpected expanded-real sources: {sorted(observed)}; "
            f"expected {sorted(allowed)}"
        )
    counts = Counter(parent["source"].astype(str))
    expected = {source: 800 for source in INTERNAL_SOURCES}
    expected[EXTERNAL_SOURCE] = EXTERNAL_ROWS
    if dict(counts) != expected:
        raise RuntimeError(
            f"unexpected expanded-real source counts: {dict(counts)}; expected {expected}"
        )
    if parent["_normalized_path"].duplicated().any():
        raise RuntimeError("expanded-real parent contains duplicate normalized paths")
    if parent["_sha256"].duplicated().any():
        raise RuntimeError("expanded-real parent contains duplicate content SHA-256")
    return dict(counts)


def make_exclusion_registry(crosswalk: pd.DataFrame) -> dict[str, Any]:
    return {
        "normalized_paths": frozenset(crosswalk["_normalized_path"].astype(str)),
        "sha256": frozenset(crosswalk["_sha256"].astype(str)),
        "phash64": tuple(int(value) for value in crosswalk["_phash_int"]),
    }


def exclusion_reasons(row: Mapping[str, Any], registry: Mapping[str, Any]) -> tuple[str, ...]:
    reasons: list[str] = []
    if str(row["_normalized_path"]) in registry["normalized_paths"]:
        reasons.append("normalized_path")
    if str(row["_sha256"]) in registry["sha256"]:
        reasons.append("content_sha256")
    phash = int(row["_phash_int"])
    if any(
        hamming64(phash, int(prior)) <= PHASH_HAMMING_EXCLUSION_RADIUS
        for prior in registry["phash64"]
    ):
        reasons.append("phash_hamming_le_8")
    return tuple(reasons)


def filter_historical_overlap(
    parent: pd.DataFrame,
    registry: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    keep_indices: list[int] = []
    reason_counts: Counter[str] = Counter()
    union_by_source: Counter[str] = Counter()
    modality_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    for index, row in parent.iterrows():
        reasons = exclusion_reasons(row, registry)
        if not reasons:
            keep_indices.append(index)
            continue
        source = str(row["source"])
        union_by_source[source] += 1
        for reason in reasons:
            reason_counts[reason] += 1
            modality_by_source[source][reason] += 1
    filtered = parent.loc[keep_indices].copy().reset_index(drop=True)
    return filtered, {
        "excluded_union": int(len(parent) - len(filtered)),
        "reason_counts_nonexclusive": dict(sorted(reason_counts.items())),
        "excluded_union_by_source": dict(sorted(union_by_source.items())),
        "reason_counts_nonexclusive_by_source": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(modality_by_source.items())
        },
        "remaining_by_source": {
            str(source): int(count)
            for source, count in filtered.groupby("source", sort=True).size().items()
        },
    }


def _minimum_hamming(phash: int, prior: Iterable[int]) -> int:
    distances = [hamming64(phash, int(other)) for other in prior]
    return min(distances) if distances else 64


def _validate_fixed_external(external: pd.DataFrame) -> None:
    if len(external) != EXTERNAL_ROWS:
        raise RuntimeError(
            f"fixed external real holdout must retain all {EXTERNAL_ROWS} rows; "
            f"observed {len(external)} after historical exclusion"
        )
    rows = external.to_dict("records")
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            if hamming64(
                int(rows[left]["_phash_int"]), int(rows[right]["_phash_int"])
            ) <= PHASH_HAMMING_EXCLUSION_RADIUS:
                raise RuntimeError(
                    "fixed external real holdout contains a pHash Hamming<=8 pair"
                )


def _materialize_row(
    row: Mapping[str, Any],
    role: str,
    source_order: int,
    role_order: int,
) -> dict[str, Any]:
    return {
        "path": str(row["path"]),
        "normalized_path": str(row["_normalized_path"]),
        "source": str(row["source"]),
        "role": role,
        "label": "real",
        "content_sha256": str(row["_sha256"]),
        "phash64": format_phash64(int(row["_phash_int"])),
        "selection_seed": int(SELECTION_SEED),
        "selection_order_within_source": int(source_order),
        "role_order_within_source": int(role_order),
        "parent_row_index": int(row["_parent_row_index"]),
    }


def select_fresh_roles(
    filtered: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select all frozen roles after historical overlap has been removed.

    Each internal source receives its own fixed-seed ordering.  A global
    pHash<=8 guard prevents leakage between newly selected roles and sources.
    The fixed 100-image external holdout is reserved first and never subsampled.
    """

    external = filtered.loc[filtered["source"].eq(EXTERNAL_SOURCE)].copy()
    external = external.sort_values("_parent_row_index", kind="stable")
    _validate_fixed_external(external)

    output: list[dict[str, Any]] = []
    selected_paths: set[str] = set()
    selected_sha: set[str] = set()
    selected_phashes: list[int] = []
    for order, row in enumerate(external.to_dict("records")):
        output.append(_materialize_row(row, EXTERNAL_ROLE, order, order))
        selected_paths.add(str(row["_normalized_path"]))
        selected_sha.add(str(row["_sha256"]))
        selected_phashes.append(int(row["_phash_int"]))

    selection_audit: dict[str, Any] = {"sources": {}}
    for source in INTERNAL_SOURCES:
        group = filtered.loc[filtered["source"].eq(source)].copy()
        group["_selection_key"] = [
            selection_key(
                str(row["path"]), source, str(row["_sha256"]), SELECTION_SEED
            )
            for row in group.to_dict("records")
        ]
        group = group.sort_values(
            ["_selection_key", "_normalized_path", "_sha256"], kind="stable"
        )
        chosen: list[dict[str, Any]] = []
        near_duplicate_skips = 0
        exact_identity_skips = 0
        for row in group.to_dict("records"):
            normalized = str(row["_normalized_path"])
            digest = str(row["_sha256"])
            phash = int(row["_phash_int"])
            if normalized in selected_paths or digest in selected_sha:
                exact_identity_skips += 1
                continue
            if _minimum_hamming(phash, selected_phashes) <= PHASH_HAMMING_EXCLUSION_RADIUS:
                near_duplicate_skips += 1
                continue
            chosen.append(row)
            selected_paths.add(normalized)
            selected_sha.add(digest)
            selected_phashes.append(phash)
            if len(chosen) == INTERNAL_ROWS_PER_SOURCE:
                break
        if len(chosen) != INTERNAL_ROWS_PER_SOURCE:
            raise RuntimeError(
                f"source {source} has only {len(chosen)} mutually fresh rows; "
                f"need {INTERNAL_ROWS_PER_SOURCE}"
            )

        offset = 0
        for role, count in ROLE_COUNTS:
            for role_order, row in enumerate(chosen[offset : offset + count]):
                output.append(
                    _materialize_row(row, role, offset + role_order, role_order)
                )
            offset += count
        selection_audit["sources"][source] = {
            "available_after_historical_exclusion": int(len(group)),
            "selected": int(len(chosen)),
            "exact_identity_skips_against_prior_selected": exact_identity_skips,
            "phash_hamming_le_8_skips_against_prior_selected": near_duplicate_skips,
        }

    result = pd.DataFrame(output)
    result.insert(0, "row_index", range(len(result)))
    result = result.loc[:, list(OUTPUT_COLUMNS)]
    selection_audit["sources"][EXTERNAL_SOURCE] = {
        "available_after_historical_exclusion": int(len(external)),
        "selected": int(len(external)),
        "selection": "all parent rows retained in parent order",
    }
    return result, selection_audit


def minimum_pairwise_hamming(values: Sequence[int]) -> int:
    minimum = 64
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            minimum = min(minimum, hamming64(int(values[left]), int(values[right])))
    return minimum


def audit_selected_manifest(
    selected: pd.DataFrame,
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    expected_total = len(INTERNAL_SOURCES) * INTERNAL_ROWS_PER_SOURCE + EXTERNAL_ROWS
    if len(selected) != expected_total:
        raise RuntimeError(
            f"selected manifest has {len(selected)} rows; expected {expected_total}"
        )
    if selected["normalized_path"].duplicated().any():
        raise RuntimeError("selected manifest has duplicate normalized paths")
    if selected["content_sha256"].duplicated().any():
        raise RuntimeError("selected manifest has duplicate content SHA-256")
    if not selected["label"].eq("real").all():
        raise RuntimeError("selected manifest is not real-only")

    overlap_counts: Counter[str] = Counter()
    selected_phashes = selected["phash64"].map(parse_phash64).tolist()
    for row in selected.to_dict("records"):
        canonical = {
            "_normalized_path": str(row["normalized_path"]),
            "_sha256": normalize_sha256(row["content_sha256"]),
            "_phash_int": parse_phash64(row["phash64"]),
        }
        overlap_counts.update(exclusion_reasons(canonical, registry))
    if overlap_counts:
        raise RuntimeError(
            f"selected manifest overlaps historical crosswalk: {dict(overlap_counts)}"
        )

    minimum_selected_distance = minimum_pairwise_hamming(selected_phashes)
    if minimum_selected_distance <= PHASH_HAMMING_EXCLUSION_RADIUS:
        raise RuntimeError(
            "selected manifest contains pHash Hamming<=8 leakage between roles/sources"
        )
    minimum_crosswalk_distance = min(
        _minimum_hamming(value, registry["phash64"]) for value in selected_phashes
    )
    if minimum_crosswalk_distance <= PHASH_HAMMING_EXCLUSION_RADIUS:
        raise RuntimeError("selected manifest pHash-overlaps the historical crosswalk")

    observed_counts = selected.groupby(["source", "role"], sort=True).size()
    expected_counts: dict[tuple[str, str], int] = {
        (source, role): count
        for source in INTERNAL_SOURCES
        for role, count in ROLE_COUNTS
    }
    expected_counts[(EXTERNAL_SOURCE, EXTERNAL_ROLE)] = EXTERNAL_ROWS
    observed_dict = {
        (str(source), str(role)): int(count)
        for (source, role), count in observed_counts.items()
    }
    if observed_dict != expected_counts:
        raise RuntimeError(
            f"source-role counts changed: observed {observed_dict}, "
            f"expected {expected_counts}"
        )

    return {
        "passed": True,
        "rows": int(len(selected)),
        "unique_normalized_paths": int(selected["normalized_path"].nunique()),
        "unique_content_sha256": int(selected["content_sha256"].nunique()),
        "minimum_selected_pairwise_phash_hamming": int(minimum_selected_distance),
        "minimum_selected_to_historical_phash_hamming": int(
            minimum_crosswalk_distance
        ),
        "historical_overlap_counts": {},
        "source_role_counts": {
            f"{source}/{role}": count
            for (source, role), count in sorted(observed_dict.items())
        },
        "role_identity_disjointness": True,
        "all_labels_real": True,
    }


def manifest_semantic_sha256(frame: pd.DataFrame) -> str:
    records = frame.loc[:, list(OUTPUT_COLUMNS)].to_dict("records")
    payload = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest_and_audit() -> tuple[pd.DataFrame, dict[str, Any]]:
    parent_raw, crosswalk_raw = load_frozen_inputs()
    parent = canonicalize_identity_frame(parent_raw, "expanded-real parent")
    crosswalk = canonicalize_identity_frame(crosswalk_raw, "historical crosswalk")
    parent_counts = validate_parent_inventory(parent)
    registry = make_exclusion_registry(crosswalk)
    filtered, exclusion_audit = filter_historical_overlap(parent, registry)
    selected, selection_audit = select_fresh_roles(filtered)
    integrity = audit_selected_manifest(selected, registry)
    audit: dict[str, Any] = {
        "schema_version": "srn_cpl_ecg_d0_fresh_real_manifest_v1",
        "status": "formal_fresh_real_manifest_preflight_passed",
        "selection_seed": SELECTION_SEED,
        "phash_hamming_exclusion_radius_inclusive": PHASH_HAMMING_EXCLUSION_RADIUS,
        "parents": {
            "expanded_real_manifest": {
                "path": str(PARENT_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
                "sha256": EXPECTED_PARENT_SHA256,
                "rows": EXPECTED_PARENT_ROWS,
            },
            "historical_real_crosswalk": {
                "path": str(EXCLUSION_CROSSWALK.relative_to(ROOT)).replace("\\", "/"),
                "sha256": EXPECTED_CROSSWALK_SHA256,
                "rows": EXPECTED_CROSSWALK_ROWS,
            },
        },
        "parent_source_counts": parent_counts,
        "roles_per_internal_source": dict(ROLE_COUNTS),
        "external_holdout": {
            "source": EXTERNAL_SOURCE,
            "role": EXTERNAL_ROLE,
            "rows": EXTERNAL_ROWS,
            "selection": "fixed all 100 parent rows",
        },
        "historical_exclusion": exclusion_audit,
        "selection": selection_audit,
        "integrity": integrity,
        "manifest_semantic_sha256": manifest_semantic_sha256(selected),
        "implementation_sha256": sha256_file(Path(__file__)),
        "image_decode_count": 0,
        "image_root_enumeration_count": 0,
        "non_real_metadata_read_count": 0,
        "external_target_metadata_read_count": 0,
    }
    return selected, audit


def _atomic_write(path: Path, payload: bytes) -> None:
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


def write_one_shot_outputs(selected: pd.DataFrame, audit: dict[str, Any]) -> None:
    if OUTPUT_MANIFEST.exists() or OUTPUT_AUDIT.exists():
        raise RuntimeError(
            "formal fresh-real manifest output already exists; overwrite is forbidden"
        )
    csv_payload = selected.to_csv(None, index=False, lineterminator="\n").encode(
        "utf-8"
    )
    _atomic_write(OUTPUT_MANIFEST, csv_payload)
    audit = dict(audit)
    audit["manifest_path"] = str(OUTPUT_MANIFEST.relative_to(ROOT)).replace("\\", "/")
    audit["manifest_sha256"] = sha256_file(OUTPUT_MANIFEST)
    json_payload = (
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _atomic_write(OUTPUT_AUDIT, json_payload)


def main() -> None:
    selected, audit = build_manifest_and_audit()
    write_one_shot_outputs(selected, audit)
    print(f"rows={len(selected)}")
    print(f"manifest_sha256={sha256_file(OUTPUT_MANIFEST)}")
    print(f"manifest_semantic_sha256={audit['manifest_semantic_sha256']}")
    print(f"audit_sha256={sha256_file(OUTPUT_AUDIT)}")


if __name__ == "__main__":
    main()
