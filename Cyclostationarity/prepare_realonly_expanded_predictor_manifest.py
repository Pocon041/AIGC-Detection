from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn


SEED = 20261471
OUTPUT = Path("outputs/realonly_expanded_predictor/real_manifest.csv")
OLD_MANIFEST = Path("outputs/realonly_visual_oc_expanded/real_manifest.csv")
OLD_MANIFEST_SHA256 = "794ecc38891f0de373ed354b3cb97fc7f82174130a88691accf7071ce8db9110"
ROLES = {
    "predictor_fit": 400,
    "predictor_validation": 100,
    "surrogate_validation": 100,
    "threshold_calibration": 100,
    "heldout_gate": 100,
}
NEW_ROOTS = {
    "flickr2k_hr": Path(r"D:\Flickr2K\Flickr2K_HR"),
    "div2k_train_hr": Path(r"D:\PNG_Dataset\DIV2K_train_HR"),
}
EXTERNAL_ROOT = Path(r"D:\PNG_Dataset\DIV2K_valid_HR")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PHASH_DISTANCE = 2


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def order_key(path: str, source: str) -> str:
    return hashlib.sha256(
        f"{SEED}|{source}|{path.lower()}".encode()
    ).hexdigest()


def valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.width >= 256 and image.height >= 256
    except Exception:
        return False


def perceptual_hash(path: Path) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        values = np.asarray(gray, dtype=np.float64)
    low = dctn(values, type=2, norm="ortho")[:8, :8].reshape(-1)
    threshold = float(np.median(low[1:]))
    result = 0
    for bit in low >= threshold:
        result = (result << 1) | int(bit)
    return result


def enumerate_paths(root: Path) -> list[Path]:
    return [
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]


def select_new_source(
    source: str,
    root: Path,
    needed: int,
    used_hashes: set[str],
    used_phashes: list[int],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    ordered = sorted(
        enumerate_paths(root), key=lambda path: order_key(str(path), source)
    )
    selected = []
    invalid = duplicate = near_duplicate = 0
    for path in ordered:
        if not valid_image(path):
            invalid += 1
            continue
        digest = file_hash(path)
        if digest in used_hashes:
            duplicate += 1
            continue
        phash = perceptual_hash(path)
        if any((phash ^ prior).bit_count() <= PHASH_DISTANCE for prior in used_phashes):
            near_duplicate += 1
            continue
        used_hashes.add(digest)
        used_phashes.append(phash)
        selected.append(
            {
                "path": str(path),
                "source": source,
                "content_sha256": digest,
                "phash64": f"{phash:016x}",
            }
        )
        if len(selected) == needed:
            break
    if len(selected) != needed:
        raise RuntimeError(f"Only {len(selected)} usable images for {source}; need {needed}")
    return selected, {
        "invalid": invalid,
        "exact_duplicates": duplicate,
        "near_duplicates_skipped": near_duplicate,
    }


def assign_roles(rows: list[dict[str, object]]) -> None:
    offset = 0
    for role, count in ROLES.items():
        for index, row in enumerate(rows[offset : offset + count]):
            row["role"] = role
            row["surrogate_fit"] = bool(role == "predictor_fit" and index < 100)
        offset += count


def near_duplicate_audit(frame: pd.DataFrame) -> list[dict[str, object]]:
    hashes = frame["phash64"].map(lambda value: int(str(value), 16)).tolist()
    roles = frame["role"].astype(str).tolist()
    pairs = []
    for left in range(len(frame)):
        for right in range(left + 1, len(frame)):
            distance = (hashes[left] ^ hashes[right]).bit_count()
            if distance <= PHASH_DISTANCE and roles[left] != roles[right]:
                pairs.append(
                    {
                        "distance": distance,
                        "left_path": str(frame.iloc[left]["path"]),
                        "left_source": str(frame.iloc[left]["source"]),
                        "left_role": roles[left],
                        "right_path": str(frame.iloc[right]["path"]),
                        "right_source": str(frame.iloc[right]["source"]),
                        "right_role": roles[right],
                    }
                )
    return pairs


def main() -> None:
    if file_hash(OLD_MANIFEST).lower() != OLD_MANIFEST_SHA256:
        raise RuntimeError("Frozen registered-real parent hash changed")
    old = pd.read_csv(OLD_MANIFEST)
    required_old = {"path", "source", "content_id"}
    if not required_old.issubset(old.columns):
        raise RuntimeError("Old registered-real manifest schema changed")
    old = old.rename(columns={"content_id": "content_sha256"})
    used_hashes: set[str] = set()
    used_phashes: list[int] = []
    all_rows: list[dict[str, object]] = []
    audit: dict[str, object] = {
        "seed": SEED,
        "code_sha256": file_hash(Path(__file__)),
        "registered_real_parent_sha256": OLD_MANIFEST_SHA256,
        "roles_per_internal_source": ROLES,
        "phash_hamming_threshold": PHASH_DISTANCE,
        "sources": {},
        "fake_metadata_read": 0,
        "chameleon_metadata_read": 0,
        "dda_coco_metadata_read": 0,
    }

    needed = sum(ROLES.values())
    for source, group in old.groupby("source", sort=True):
        group = group.copy()
        group["_order"] = group["path"].astype(str).map(
            lambda path: order_key(path, str(source))
        )
        rows = []
        near_duplicate = 0
        for row in group.sort_values("_order").to_dict("records"):
            digest = str(row["content_sha256"])
            if digest in used_hashes:
                continue
            phash = perceptual_hash(Path(str(row["path"])))
            if any((phash ^ prior).bit_count() <= PHASH_DISTANCE for prior in used_phashes):
                near_duplicate += 1
                continue
            used_hashes.add(digest)
            used_phashes.append(phash)
            rows.append(
                {
                    "path": str(row["path"]),
                    "source": str(source),
                    "content_sha256": digest,
                    "phash64": f"{phash:016x}",
                }
            )
            if len(rows) == needed:
                break
        if len(rows) != needed:
            raise RuntimeError(f"Old source {source} has only {len(rows)} unique candidates")
        assign_roles(rows)
        all_rows.extend(rows)
        audit["sources"][str(source)] = {
            "origin": str(OLD_MANIFEST),
            "selected": len(rows),
            "near_duplicates_skipped": near_duplicate,
        }

    for source, root in NEW_ROOTS.items():
        rows, source_audit = select_new_source(
            source, root, needed, used_hashes, used_phashes
        )
        assign_roles(rows)
        all_rows.extend(rows)
        audit["sources"][source] = {
            "origin": str(root),
            "selected": len(rows),
            **source_audit,
        }

    external_rows, external_audit = select_new_source(
        "div2k_valid_hr", EXTERNAL_ROOT, 100, used_hashes, used_phashes
    )
    for row in external_rows:
        row["role"] = "external_heldout_gate"
        row["surrogate_fit"] = False
    all_rows.extend(external_rows)
    audit["sources"]["div2k_valid_hr"] = {
        "origin": str(EXTERNAL_ROOT),
        "selected": len(external_rows),
        **external_audit,
    }

    frame = pd.DataFrame(all_rows)
    if frame["path"].astype(str).str.lower().duplicated().any():
        raise RuntimeError("Path duplicate in expanded predictor manifest")
    if frame["content_sha256"].duplicated().any():
        raise RuntimeError("Content duplicate in expanded predictor manifest")
    near_pairs = near_duplicate_audit(frame)
    audit["cross_role_near_duplicate_pairs"] = len(near_pairs)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame["label"] = "real"
    frame["generator"] = "real"
    frame["content_id"] = frame["content_sha256"]
    frame.to_csv(OUTPUT, index=False)
    (OUTPUT.parent / "manifest_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (OUTPUT.parent / "near_duplicate_pairs.json").write_text(
        json.dumps(near_pairs, indent=2), encoding="utf-8"
    )
    print(frame.groupby(["source", "role"]).size().to_string(), flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    if near_pairs:
        raise RuntimeError(
            "Frozen cross-role pHash audit found near duplicates; inspect before training"
        )


if __name__ == "__main__":
    main()
