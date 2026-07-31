"""Prepare the exact P3 development subset for the stage-25 fusion runner.

The v1 runner correctly requires a one-to-one score merge, but its visual
development parent contains 6,403 rows while the frozen P3 development block
contains 896 rows.  This implementation-only adapter selects the P3 paths from
the visual parent in the exact P3 order, verifies labels and identities, and
writes a successor protocol.  It does not inspect any Chameleon file or score.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OLD_PROTOCOL = ROOT / "stage25_p3_fusion_protocol.json"
VISUAL = ROOT / "outputs" / "strict_zs_full_v1" / "stage_25_genimage.csv"
P3 = ROOT / "outputs" / "cise_p3_dev" / "genimage_development_scores.csv"
ALIGNED = (
    ROOT
    / "outputs"
    / "strict_zs_full_v1"
    / "stage_25_genimage_p3_subset.csv"
)
AUDIT = ALIGNED.with_suffix(".audit.json")
NEW_PROTOCOL = ROOT / "stage25_p3_fusion_protocol_v1_1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_key(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False).str.lower()


def main() -> None:
    visual = pd.read_csv(VISUAL)
    p3 = pd.read_csv(P3)
    required_visual = {"path", "label", "generator", "score"}
    required_p3 = {"path", "label", "generator"}
    if required_visual - set(visual) or required_p3 - set(p3):
        raise RuntimeError("Stage-25 or P3 development schema changed")

    visual = visual.copy()
    p3 = p3.copy()
    visual["_key"] = path_key(visual["path"])
    p3["_key"] = path_key(p3["path"])
    if visual["_key"].duplicated().any() or p3["_key"].duplicated().any():
        raise RuntimeError("A development parent contains duplicate paths")
    lookup = visual.set_index("_key", drop=False)
    missing = [key for key in p3["_key"] if key not in lookup.index]
    if missing:
        raise RuntimeError(f"P3 path is absent from visual parent: {missing[0]}")

    aligned = lookup.loc[p3["_key"].tolist()].reset_index(drop=True)
    visual_labels = aligned["label"].astype(int).to_numpy()
    p3_labels = p3["label"].astype(str).str.casefold().map(
        {"real": 0, "fake": 1}
    )
    if p3_labels.isna().any() or not (visual_labels == p3_labels.to_numpy()).all():
        raise RuntimeError("Stage-25 and P3 labels disagree on the fixed subset")
    if path_key(aligned["path"]).tolist() != p3["_key"].tolist():
        raise AssertionError("Aligned visual subset did not preserve P3 order")

    output = aligned[["path", "label", "generator", "score"]].copy()
    ALIGNED.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(ALIGNED, index=False)
    audit = {
        "status": "implementation_only_subset_alignment",
        "chameleon_paths_or_scores_read": 0,
        "visual_parent_rows": int(len(visual)),
        "p3_fixed_rows": int(len(p3)),
        "aligned_rows": int(len(output)),
        "p3_missing_from_visual": 0,
        "duplicate_path_keys": 0,
        "label_mismatches": 0,
        "selection_rule": "exact P3 path set and order; no score or label selection",
        "visual_parent_sha256": sha256(VISUAL),
        "p3_parent_sha256": sha256(P3),
        "aligned_sha256": sha256(ALIGNED),
    }
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    protocol = json.loads(OLD_PROTOCOL.read_text(encoding="utf-8"))
    protocol["name"] = "Strict stage-25 visual + P3 fusion development v1.1"
    protocol["version"] = "1.1-implementation-correction"
    protocol["implementation_correction"] = {
        "reason": (
            "v1 passed the full 6403-row visual development table to a strict "
            "one-to-one merge with the frozen 896-row P3 block"
        ),
        "correction": (
            "select the exact P3 path set from the visual parent before the "
            "unchanged strict one-to-one merge"
        ),
        "method_labels_threshold_candidates_changed": False,
        "chameleon_accessed_to_make_correction": False,
    }
    protocol["data"]["visual_genimage_development"] = str(
        ALIGNED.relative_to(ROOT)
    ).replace("\\", "/")
    protocol["parents"].extend(
        [
            {
                "path": str(OLD_PROTOCOL.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(OLD_PROTOCOL),
            },
            {
                "path": str(Path(__file__).relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(Path(__file__)),
            },
            {
                "path": str(ALIGNED.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(ALIGNED),
            },
            {
                "path": str(AUDIT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(AUDIT),
            },
        ]
    )
    NEW_PROTOCOL.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
