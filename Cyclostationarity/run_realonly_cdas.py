"""Run the real-only Conditional DCT Attenuation Surrogate (CDAS) pilot.

The default invocation is deliberately real-only.  It learns a detection
direction from original/attenuated pairs of real images, validates that
direction on an independent real split, calibrates a fixed threshold on a
second independent real split, evaluates untouched held-out real images, and
then stops.  Deferred GenImage and Chameleon CSVs are inaccessible until a
later process is invoked explicitly with ``--unlock-downstream`` and a valid
pre-existing PASS checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.fft import dctn
from sklearn.metrics import average_precision_score, roc_auc_score

import run_cise_p3_dev as p3
from conditional_dct_attenuation import (
    conditional_spectral_attenuation_controls,
)
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral import (
    ConditionalSpectralMLP,
    conditional_context_names,
    conditional_residual_feature_names,
    conditional_spectral_tokens,
    conditional_target_names,
)


BASE_DIR = Path(__file__).resolve().parent
FEATURES = list(conditional_residual_feature_names())
SCORE_COLUMN = "S_CDAS"
CHECKPOINT_NAME = "real_only_pass_checkpoint.json"


class ProtocolError(RuntimeError):
    """Raised when a frozen protocol or parent identity is invalid."""


class RealOnlyGateFailure(RuntimeError):
    """Raised when downstream access is requested without a valid real gate."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen real-only CDAS pilot."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("realonly_cdas_protocol.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_cdas")
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--unlock-downstream",
        action="store_true",
        help=(
            "Read deferred GenImage/Chameleon features only after a prior "
            "default run wrote a valid real-only PASS checkpoint."
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_path(value: str) -> str:
    absolute = str(Path(str(value)).resolve(strict=False))
    return unicodedata.normalize("NFC", absolute).replace("\\", "/").casefold()


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def resolve_cli_path(value: Path) -> Path:
    if value.is_absolute() or value.exists():
        return value.resolve()
    return (BASE_DIR / value).resolve()


def read_protocol(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if protocol.get("locked") is not True:
        raise ProtocolError("CDAS protocol must be locked before execution")
    lambdas = tuple(float(v) for v in protocol["attenuation"]["lambdas"])
    if lambdas != (0.5, 1.0):
        raise ProtocolError("CDAS lambdas must be frozen as [0.5, 1.0]")
    split = protocol["data_split"]
    if int(split["direction_fit_images_per_source"]) != 256:
        raise ProtocolError("CDAS direction fit must use 256 images/source")
    if int(split["surrogate_gate_images_per_source"]) != 64:
        raise ProtocolError("CDAS independent surrogate gate must use 64/source")
    if int(split["threshold_images_per_source"]) != 64:
        raise ProtocolError("CDAS threshold split must use 64/source")
    if protocol["downstream"]["manual_unlock_required_after_pass"] is not True:
        raise ProtocolError("CDAS downstream must require a manual unlock")
    if int(protocol["boundaries"]["fake_images_used_for_fit_or_calibration"]) != 0:
        raise ProtocolError("CDAS must not use fake images for fit or calibration")
    return protocol


def _parent_entries(protocol: dict[str, Any], deferred: bool) -> list[dict[str, str]]:
    key = "deferred_test_parents" if deferred else "parents"
    entries = protocol.get(key)
    if not isinstance(entries, list) or not entries:
        raise ProtocolError(f"Protocol requires a non-empty {key} list")
    return entries


def verify_parents(protocol: dict[str, Any], deferred: bool = False) -> None:
    """Verify one parent class without touching the other class."""

    for parent in _parent_entries(protocol, deferred=deferred):
        path = resolve_project_path(str(parent["path"]))
        actual = sha256(path).lower()
        expected = str(parent["sha256"]).lower()
        if actual != expected:
            kind = "deferred" if deferred else "real-only"
            raise ProtocolError(
                f"Frozen {kind} parent mismatch: {path}: "
                f"{actual} != {expected}"
            )


def robust_fit(
    values: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float64)
    center = np.median(array, axis=0)
    scale = 1.4826 * np.median(
        np.abs(array - center[None, :]), axis=0
    )
    return center, np.maximum(scale, floor)


def load_real_features(protocol: dict[str, Any]) -> pd.DataFrame:
    path = resolve_project_path(protocol["data"]["real_features"])
    frame = pd.read_csv(path)
    required = {"path", "source", "role", "label", *FEATURES}
    missing = required - set(frame.columns)
    if missing:
        raise ProtocolError(f"Real feature CSV misses {sorted(missing)}")
    if not frame["label"].astype(str).str.lower().eq("real").all():
        raise ProtocolError("The real-only feature CSV contains a non-real row")
    if frame["path"].astype(str).map(canonical_path).duplicated().any():
        raise ProtocolError("The real-only feature CSV contains duplicate paths")
    expected_sources = set(protocol["data_split"]["sources"])
    if set(frame["source"].astype(str)) != expected_sources:
        raise ProtocolError("Real source set differs from the frozen protocol")
    return frame.reset_index(drop=True)


def _file_hash_one(path: str) -> tuple[str, str]:
    value = str(path)
    return value, sha256(Path(value))


def old_p3_content_hashes(
    old_pool: pd.DataFrame,
    output: Path,
    workers: int,
    identity: dict[str, str],
) -> pd.DataFrame:
    """Hash the complete old P3 real pool, with a parent-bound cache."""

    cache_path = output / "old_p3_real_content_hashes.csv"
    identity_path = output / "old_p3_real_content_hashes_identity.json"
    expected_paths = old_pool["path"].astype(str).map(canonical_path).tolist()
    if cache_path.exists() and identity_path.exists():
        cached_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if cached_identity == identity:
            cached = pd.read_csv(cache_path)
            if (
                cached["path"].astype(str).map(canonical_path).tolist()
                != expected_paths
            ):
                raise ProtocolError("Old-P3 hash cache path order changed")
            return cached
    rows: list[tuple[str, str]] = []
    paths = old_pool["path"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for index, result in enumerate(executor.map(_file_hash_one, paths), 1):
            rows.append(result)
            if index % 128 == 0 or index == len(paths):
                print(
                    f"  old-P3 content hashes: {index}/{len(paths)}",
                    flush=True,
                )
    cached = pd.DataFrame(rows, columns=("path", "content_sha256"))
    cached.to_csv(cache_path, index=False)
    identity_path.write_text(
        json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8"
    )
    return cached


def exclude_old_p3_overlap(
    expanded: pd.DataFrame,
    old_pool: pd.DataFrame,
    output: Path,
    workers: int,
    old_pool_identity: dict[str, str],
    exclusion_config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact paths and byte-identical content used anywhere in old P3."""

    if not old_pool["label"].astype(str).str.lower().eq("real").all():
        raise ProtocolError("Old P3 exclusion pool contains a non-real row")
    hashes = old_p3_content_hashes(
        old_pool, output, workers, old_pool_identity
    )
    old_paths = set(old_pool["path"].astype(str).map(canonical_path))
    old_hashes = set(hashes["content_sha256"].astype(str).str.lower())
    exact_path_overlap = expanded["path"].astype(str).map(canonical_path).isin(old_paths)
    content_overlap = expanded["content_id"].astype(str).str.lower().isin(old_hashes)
    remove = exact_path_overlap | content_overlap
    remaining = expanded.loc[~remove].reset_index(drop=True)

    def counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
        return {
            str(source): {
                str(role): int(len(role_group))
                for role, role_group in source_group.groupby("role", sort=True)
            }
            for source, source_group in frame.groupby("source", sort=True)
        }

    old_set_hash = hashlib.sha256(
        "\n".join(sorted(old_hashes)).encode("utf-8")
    ).hexdigest()
    audit = {
        "old_p3_pool_count": int(len(old_pool)),
        "expanded_count_before": int(len(expanded)),
        "exact_path_overlap_count": int(np.sum(exact_path_overlap)),
        "content_overlap_count": int(np.sum(content_overlap)),
        "union_overlap_count": int(np.sum(remove)),
        "expanded_count_after": int(len(remaining)),
        "counts_before": counts(expanded),
        "counts_after": counts(remaining),
        "old_content_hash_set_sha256": old_set_hash,
    }
    if old_set_hash != str(
        exclusion_config["old_p3_content_hash_set_sha256"]
    ).lower():
        raise ProtocolError("Old-P3 content-hash set identity changed")
    if int(np.sum(remove)) != int(exclusion_config["expected_excluded_count"]):
        raise ProtocolError("Old-P3 overlap exclusion count changed")
    expected_counts = exclusion_config["expected_remaining_counts"]
    if audit["counts_after"] != expected_counts:
        raise ProtocolError(
            "Post-exclusion source/role counts differ from the frozen audit"
        )
    return remaining, audit


def hash_sorted_take(
    frame: pd.DataFrame, count: int, purpose: str
) -> pd.DataFrame:
    groups: list[pd.DataFrame] = []
    for source, group in frame.groupby("source", sort=True):
        if len(group) < count:
            raise ProtocolError(f"Too few {purpose} images for {source}")
        ordered = group.copy()
        ordered["_path_hash"] = ordered["path"].astype(str).map(
            lambda value: hashlib.sha256(
                canonical_path(value).encode("utf-8")
            ).hexdigest()
        )
        groups.append(
            ordered.sort_values(["_path_hash", "path"], kind="mergesort")
            .head(count)
            .drop(columns="_path_hash")
        )
    return pd.concat(groups, ignore_index=True)


def split_threshold_calibration(
    calibration: pd.DataFrame,
    gate_count: int = 64,
    threshold_count: int = 64,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Unseeded hash-sort each source, then take gate/threshold blocks."""

    gate_groups: list[pd.DataFrame] = []
    threshold_groups: list[pd.DataFrame] = []
    audit: dict[str, Any] = {"hash_rule": "sha256(lower_windows_path)"}
    for source, group in calibration.groupby("source", sort=True):
        ordered = group.copy()
        ordered["_path_hash"] = ordered["path"].astype(str).map(
            lambda value: hashlib.sha256(
                canonical_path(value).encode("utf-8")
            ).hexdigest()
        )
        ordered = ordered.sort_values(
            ["_path_hash", "path"], kind="mergesort"
        ).reset_index(drop=True)
        if len(ordered) < gate_count + threshold_count:
            raise ProtocolError(f"Too few post-exclusion calibration rows for {source}")
        gate = ordered.iloc[:gate_count].drop(columns="_path_hash")
        threshold = ordered.iloc[
            gate_count : gate_count + threshold_count
        ].drop(columns="_path_hash")
        gate_groups.append(gate)
        threshold_groups.append(threshold)
        audit[str(source)] = {
            "surrogate_gate_count": int(len(gate)),
            "threshold_count": int(len(threshold)),
            "unused_count": int(len(ordered) - gate_count - threshold_count),
            "surrogate_gate_paths_sha256": hashlib.sha256(
                "\n".join(
                    gate["path"].astype(str).map(canonical_path).tolist()
                ).encode("utf-8")
            ).hexdigest(),
            "threshold_paths_sha256": hashlib.sha256(
                "\n".join(
                    threshold["path"].astype(str).map(canonical_path).tolist()
                ).encode("utf-8")
            ).hexdigest(),
        }
    return (
        pd.concat(gate_groups, ignore_index=True),
        pd.concat(threshold_groups, ignore_index=True),
        audit,
    )


def build_role_manifest(
    remaining: pd.DataFrame, protocol: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    config = protocol["data_split"]
    direction = hash_sorted_take(
        remaining.loc[remaining["role"].eq("reference_fit")],
        int(config["direction_fit_images_per_source"]),
        "direction_fit",
    )
    gate, threshold, split_audit = split_threshold_calibration(
        remaining.loc[remaining["role"].eq("threshold_calibration")],
        int(config["surrogate_gate_images_per_source"]),
        int(config["threshold_images_per_source"]),
    )
    heldout = remaining.loc[remaining["role"].eq("heldout_gate")].copy()
    blocks = []
    for role, block in (
        ("direction_fit", direction),
        ("surrogate_gate", gate),
        ("threshold_calibration", threshold),
        ("heldout_gate", heldout),
    ):
        item = block.copy()
        item["original_role"] = item["role"]
        item["cdas_role"] = role
        item["path_hash"] = item["path"].astype(str).map(
            lambda value: hashlib.sha256(
                canonical_path(value).encode("utf-8")
            ).hexdigest()
        )
        blocks.append(item)
    manifest = pd.concat(blocks, ignore_index=True)
    if manifest["path"].astype(str).map(canonical_path).duplicated().any():
        raise ProtocolError("A path occurs in multiple CDAS roles")
    role_counts = {
        str(source): {
            str(role): int(len(group))
            for role, group in source_group.groupby("cdas_role", sort=True)
        }
        for source, source_group in manifest.groupby("source", sort=True)
    }
    exact_cross_role: list[dict[str, Any]] = []
    for content_id, group in manifest.groupby("content_id", sort=False):
        roles = sorted(group["cdas_role"].astype(str).unique())
        if len(roles) > 1:
            exact_cross_role.append(
                {
                    "content_id": str(content_id),
                    "roles": roles,
                    "paths": group["path"].astype(str).tolist(),
                }
            )
    audit = {
        "canonical_path_rule": (
            "absolute Windows path, slash separators, Unicode NFC, casefold"
        ),
        "sort_key": "sha256(canonical_path UTF-8), unseeded",
        "role_counts": role_counts,
        "threshold_hash_split": split_audit,
        "exact_cross_role_duplicate_count": int(len(exact_cross_role)),
        "exact_cross_role_duplicates": exact_cross_role,
    }
    return manifest, audit


def _phash_one(path: str) -> int:
    with Image.open(path) as image:
        grayscale = image.convert("L").resize(
            (32, 32), Image.Resampling.LANCZOS
        )
        values = np.asarray(grayscale, dtype=np.float64)
    low = dctn(values, norm="ortho")[:8, :8].reshape(-1)
    threshold = float(np.median(low[1:]))
    bits = low[1:] > threshold
    code = 0
    for index, bit in enumerate(bits):
        if bool(bit):
            code |= 1 << index
    return code


def audit_role_near_duplicates(
    manifest: pd.DataFrame, workers: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    paths = manifest["path"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        phashes = list(executor.map(_phash_one, paths))
    output = manifest.copy()
    output["phash8x8_hex"] = [f"{value:016x}" for value in phashes]
    roles = output["cdas_role"].astype(str).tolist()
    near: list[dict[str, Any]] = []
    for first in range(len(output)):
        for second in range(first + 1, len(output)):
            if roles[first] == roles[second]:
                continue
            distance = int((phashes[first] ^ phashes[second]).bit_count())
            if distance <= 2:
                near.append(
                    {
                        "first_index": first,
                        "second_index": second,
                        "first_role": roles[first],
                        "second_role": roles[second],
                        "first_path": paths[first],
                        "second_path": paths[second],
                        "hamming_distance": distance,
                    }
                )
    audit = {
        "definition": (
            "32x32 grayscale Lanczos, ortho DCT, top-left 8x8, "
            "DC excluded, median threshold"
        ),
        "cross_role_hamming_at_most_2_count": int(len(near)),
        "cross_role_near_duplicates": near,
        "passed": len(near) == 0,
    }
    return output, audit


def load_predictor(
    checkpoint_path: Path, device: torch.device
) -> tuple[ConditionalSpectralMLP, dict[str, np.ndarray]]:
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if tuple(checkpoint["context_names"]) != conditional_context_names():
        raise ProtocolError("Predictor context schema changed")
    if tuple(checkpoint["target_names"]) != conditional_target_names():
        raise ProtocolError("Predictor target schema changed")
    model = ConditionalSpectralMLP(
        context_dim=len(conditional_context_names()),
        hidden_dim=64,
        target_dim=len(conditional_target_names()),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in checkpoint["transforms"].items()
    }
    return model, transforms


def _surrogate_one(
    item: tuple[str, int, tuple[float, ...]],
) -> tuple[
    dict[
        str,
        dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    ],
    dict[float, dict[str, float | int]],
]:
    path, resolution, lambdas = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return conditional_spectral_attenuation_controls(luma, lambdas)


def extract_surrogate_features(
    metadata: pd.DataFrame,
    lambdas: tuple[float, ...],
    resolution: int,
    workers: int,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[
    dict[str, dict[float, pd.DataFrame]],
    list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    dict[str, Any],
]:
    """Read every real image once and create both frozen lambda variants."""

    items = [
        (str(path), int(resolution), lambdas)
        for path in metadata["path"].astype(str)
    ]
    tokens: dict[
        str,
        dict[float, list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]],
    ] = {
        kind: {value: [] for value in lambdas}
        for kind in ("shaped", "flat")
    }
    original_tokens: list[
        tuple[np.ndarray, np.ndarray, tuple[int, int]]
    ] = []
    flat_audit_rows: dict[float, list[dict[str, float | int]]] = {
        value: [] for value in lambdas
    }
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for index, result in enumerate(executor.map(_surrogate_one, items), 1):
            variants, image_audit = result
            original_tokens.append(variants["original"][0.0])
            for kind in ("shaped", "flat"):
                for value in lambdas:
                    tokens[kind][value].append(variants[kind][value])
                    if kind == "flat":
                        flat_audit_rows[value].append(image_audit[value])
            if index % 64 == 0 or index == len(items):
                print(
                    f"  CDAS real surrogates: {index}/{len(items)} images",
                    flush=True,
                )
    frames: dict[str, dict[float, pd.DataFrame]] = {
        "shaped": {},
        "flat": {},
    }
    for kind in ("shaped", "flat"):
        for value in lambdas:
            feature_values = p3.tokens_to_image_features(
                tokens[kind][value], model, transforms, device
            )
            frames[kind][value] = metadata.reset_index(drop=True).copy()
            frames[kind][value].loc[:, FEATURES] = feature_values
            frames[kind][value]["attenuation_kind"] = kind
            frames[kind][value]["attenuation_lambda"] = value
    flat_audit = {
        str(value): {
            "patch_count": int(
                sum(int(row["patch_count"]) for row in flat_audit_rows[value])
            ),
            "degenerate_patch_count": int(
                sum(
                    int(row["degenerate_patch_count"])
                    for row in flat_audit_rows[value]
                )
            ),
            "degenerate_patch_fraction": float(
                sum(
                    int(row["degenerate_patch_count"])
                    for row in flat_audit_rows[value]
                )
                / max(
                    1,
                    sum(
                        int(row["patch_count"])
                        for row in flat_audit_rows[value]
                    ),
                )
            ),
            "maximum_non_degenerate_relative_energy_error": float(
                max(
                    float(row["maximum_non_degenerate_relative_energy_error"])
                    for row in flat_audit_rows[value]
                )
            ),
        }
        for value in lambdas
    }
    return frames, original_tokens, flat_audit


def _cache_stem(value: float) -> str:
    return str(value).replace(".", "p")


def extract_or_load_surrogate_features(
    metadata: pd.DataFrame,
    lambdas: tuple[float, ...],
    resolution: int,
    workers: int,
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    output: Path,
    cache_identity: dict[str, str],
) -> tuple[
    dict[str, dict[float, pd.DataFrame]],
    list[tuple[np.ndarray, np.ndarray, tuple[int, int]]] | None,
    dict[str, Any],
]:
    manifest_path = output / "surrogate_cache_identity.json"
    flat_audit_path = output / "matched_flat_energy_audit.json"
    cache_paths = {
        kind: {
            value: output
            / f"real_surrogate_{kind}_lambda_{_cache_stem(value)}_features.csv"
            for value in lambdas
        }
        for kind in ("shaped", "flat")
    }
    all_cache_paths = [
        path for mapping in cache_paths.values() for path in mapping.values()
    ]
    if (
        manifest_path.exists()
        and flat_audit_path.exists()
        and all(path.exists() for path in all_cache_paths)
    ):
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing == cache_identity:
            frames = {
                kind: {
                    value: pd.read_csv(path)
                    for value, path in mapping.items()
                }
                for kind, mapping in cache_paths.items()
            }
            expected_paths = metadata["path"].astype(str).map(canonical_path).tolist()
            for kind, mapping in frames.items():
                for value, frame in mapping.items():
                    actual_paths = (
                        frame["path"].astype(str).map(canonical_path).tolist()
                    )
                    if actual_paths != expected_paths:
                        raise ProtocolError(
                            f"Cached {kind} lambda-{value} path order changed"
                        )
                    if not frame["attenuation_kind"].astype(str).eq(kind).all():
                        raise ProtocolError(f"Cached {kind} kind label changed")
                    if not np.allclose(frame["attenuation_lambda"], value):
                        raise ProtocolError(
                            f"Cached {kind} lambda-{value} label changed"
                        )
                    if not set(FEATURES).issubset(frame.columns):
                        raise ProtocolError(
                            f"Cached {kind} lambda-{value} schema changed"
                        )
            print("Loading hash-bound CDAS real-surrogate cache", flush=True)
            return (
                frames,
                None,
                json.loads(flat_audit_path.read_text(encoding="utf-8")),
            )

    frames, original_tokens, flat_audit = extract_surrogate_features(
        metadata,
        lambdas,
        resolution,
        workers,
        model,
        transforms,
        device,
    )
    for kind, mapping in frames.items():
        for value, frame in mapping.items():
            frame.to_csv(cache_paths[kind][value], index=False)
    manifest_path.write_text(
        json.dumps(cache_identity, indent=2, sort_keys=True), encoding="utf-8"
    )
    flat_audit_path.write_text(
        json.dumps(flat_audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    return frames, original_tokens, flat_audit


def _original_token_one(
    item: tuple[str, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution = item
    return conditional_spectral_tokens(
        common_jpeg_luma(Path(path), resolution, 75, 2)
    )


def extract_original_tokens(
    metadata: pd.DataFrame, resolution: int, workers: int
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    items = [
        (str(path), int(resolution))
        for path in metadata["path"].astype(str)
    ]
    output: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for index, token in enumerate(executor.map(_original_token_one, items), 1):
            output.append(token)
            if index % 64 == 0 or index == len(items):
                print(
                    f"  fresh-backbone original tokens: {index}/{len(items)}",
                    flush=True,
                )
    return output


def fresh_backbone_gate(
    metadata: pd.DataFrame,
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    model: ConditionalSpectralMLP,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    if len(metadata) != len(tokens):
        raise ProtocolError("Fresh-backbone token count does not match metadata")
    config = protocol["fresh_backbone_gate"]
    by_source: dict[str, Any] = {}
    all_passed = True
    for source, indices in metadata.groupby("source", sort=True).groups.items():
        positions = [int(index) for index in indices]
        source_tokens = [tokens[index] for index in positions]
        context = np.concatenate([item[0] for item in source_tokens])
        target = np.concatenate([item[1] for item in source_tokens])
        _, target_z, prediction = p3.standardized_residual(
            context, target, model, transforms, device
        )
        conditional_mse = np.mean((target_z - prediction) ** 2, axis=0)
        unconditional_mse = np.mean(target_z**2, axis=0)
        improved = conditional_mse < unconditional_mse
        aggregate_conditional = float(np.mean(conditional_mse))
        aggregate_unconditional = float(np.mean(unconditional_mse))
        passed = bool(
            aggregate_conditional < aggregate_unconditional
            and int(np.sum(improved))
            >= int(config["targets_improved_at_least"])
        )
        all_passed = all_passed and passed
        by_source[str(source)] = {
            "passed": passed,
            "image_count": int(len(source_tokens)),
            "aggregate_conditional_mse": aggregate_conditional,
            "aggregate_unconditional_mse": aggregate_unconditional,
            "aggregate_relative_mse_improvement": float(
                1.0 - aggregate_conditional / aggregate_unconditional
            ),
            "conditional_mse_by_target": conditional_mse.tolist(),
            "unconditional_mse_by_target": unconditional_mse.tolist(),
            "target_improved": improved.tolist(),
            "targets_improved": int(np.sum(improved)),
        }
    return {
        "passed": bool(all_passed),
        "evaluation_role": "independent surrogate_gate original images",
        "target_names": list(conditional_target_names()),
        "by_source": by_source,
    }


def _aligned_values(
    original: pd.DataFrame, surrogate: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    original_keys = original["path"].astype(str).map(canonical_path).tolist()
    surrogate_keys = surrogate["path"].astype(str).map(canonical_path).tolist()
    if original_keys != surrogate_keys:
        raise ProtocolError("Original/surrogate path order is not paired")
    return (
        original[FEATURES].to_numpy(np.float64),
        surrogate[FEATURES].to_numpy(np.float64),
    )


def learn_projection(
    reference: pd.DataFrame,
    reference_variants: dict[float, pd.DataFrame],
    protocol: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit the direction using real original/surrogate pairs only."""

    center, scale = robust_fit(reference[FEATURES].to_numpy(np.float64))
    effect_rows: list[np.ndarray] = []
    effect_groups: list[str] = []
    for value in sorted(reference_variants):
        variant = reference_variants[value]
        for source in sorted(reference["source"].astype(str).unique()):
            original_source = reference.loc[
                reference["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            surrogate_source = variant.loc[
                variant["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            original_values, surrogate_values = _aligned_values(
                original_source, surrogate_source
            )
            effect_rows.append(
                np.median(
                    (surrogate_values - original_values) / scale[None, :],
                    axis=0,
                )
            )
            effect_groups.append(f"{source}|lambda={value:g}")
    effects = np.stack(effect_rows)
    signs = np.sign(effects)
    consistent = np.all(signs == signs[0:1], axis=0) & (signs[0] != 0.0)
    minimum_effect = np.min(np.abs(effects), axis=0)
    source_medians = np.stack(
        [
            np.median(group[FEATURES].to_numpy(np.float64), axis=0)
            for _, group in reference.groupby("source", sort=True)
        ]
    )
    source_shift = np.max(
        np.abs((source_medians - center[None, :]) / scale[None, :]), axis=0
    )
    config = protocol["projection"]
    selected = (
        consistent
        & (minimum_effect >= float(config["minimum_stable_effect"]))
        & (source_shift <= float(config["maximum_real_source_shift"]))
    )
    weight = np.zeros(len(FEATURES), dtype=np.float64)
    weight[selected] = signs[0, selected] * np.minimum(
        minimum_effect[selected], float(config["effect_cap"])
    )
    norm = float(np.sum(np.abs(weight)))
    if norm > 0.0:
        weight /= norm

    projection = {
        "center": center,
        "scale": scale,
        "weight": weight,
        "selected": selected.astype(np.int8),
        "minimum_effect": minimum_effect,
        "source_shift": source_shift,
        "effect_matrix": effects,
    }
    selected_effects = effects[:, selected]
    pairwise_cosines: dict[str, float] = {}
    for first in range(len(effect_groups)):
        for second in range(first + 1, len(effect_groups)):
            left = selected_effects[first]
            right = selected_effects[second]
            denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
            cosine = float(np.dot(left, right) / denominator) if denominator else 0.0
            pairwise_cosines[
                f"{effect_groups[first]}__{effect_groups[second]}"
            ] = cosine
    minimum_cosine = (
        float(min(pairwise_cosines.values())) if pairwise_cosines else 0.0
    )
    audit = {
        "effect_definition": (
            "median((surrogate-original)/pooled_reference_original_MAD)"
        ),
        "effect_groups": effect_groups,
        "effect_matrix": effects.tolist(),
        "selected_count": int(np.sum(selected)),
        "selected_features": [
            FEATURES[index] for index in np.flatnonzero(selected)
        ],
        "selected_minimum_effects": {
            FEATURES[index]: float(minimum_effect[index])
            for index in np.flatnonzero(selected)
        },
        "selected_source_shifts": {
            FEATURES[index]: float(source_shift[index])
            for index in np.flatnonzero(selected)
        },
        "direction_stability": {
            "coordinate_space": "selected robust-standardized 45D effects",
            "pairwise_cosines": pairwise_cosines,
            "minimum_pairwise_cosine": minimum_cosine,
            "audit_only_not_a_gate": True,
        },
    }
    return projection, audit


def raw_score(frame: pd.DataFrame, projection: dict[str, np.ndarray]) -> np.ndarray:
    z = np.clip(
        (frame[FEATURES].to_numpy(np.float64) - projection["center"][None, :])
        / projection["scale"][None, :],
        -8.0,
        8.0,
    )
    return z @ projection["weight"]


def add_score(
    frame: pd.DataFrame,
    projection: dict[str, np.ndarray],
    score_center: float,
    score_scale: float,
) -> pd.DataFrame:
    output = frame.copy()
    output[SCORE_COLUMN] = (
        raw_score(frame, projection) - float(score_center)
    ) / float(score_scale)
    return output


def pair_auc(original: np.ndarray, surrogate: np.ndarray) -> float:
    labels = np.concatenate(
        (np.zeros(len(original), dtype=np.int8), np.ones(len(surrogate), dtype=np.int8))
    )
    scores = np.concatenate((original, surrogate))
    return float(roc_auc_score(labels, scores))


def independent_surrogate_gate(
    original_gate: pd.DataFrame,
    gate_variants: dict[float, pd.DataFrame],
    projection: dict[str, np.ndarray],
    score_center: float,
    score_scale: float,
    selected_count: int,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    cells: dict[str, dict[str, float]] = {}
    pooled_auroc: dict[str, float] = {}
    primary = float(protocol["surrogate_gate"]["primary_blocking_lambda"])
    for value in sorted(gate_variants):
        variant = gate_variants[value]
        lambda_original: list[np.ndarray] = []
        lambda_surrogate: list[np.ndarray] = []
        for source in sorted(original_gate["source"].astype(str).unique()):
            original_source = original_gate.loc[
                original_gate["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            surrogate_source = variant.loc[
                variant["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            _aligned_values(original_source, surrogate_source)
            original_score = (
                raw_score(original_source, projection) - score_center
            ) / score_scale
            surrogate_score = (
                raw_score(surrogate_source, projection) - score_center
            ) / score_scale
            difference = surrogate_score - original_score
            median_effect = float(np.median(difference))
            win_fraction = float(np.mean(difference > 0.0))
            auc = pair_auc(original_score, surrogate_score)
            key = f"{source}|lambda={value:g}"
            cells[key] = {
                "median_paired_score_effect": median_effect,
                "paired_win_fraction": win_fraction,
                "original_vs_surrogate_auroc": auc,
                "count": int(len(difference)),
            }
            lambda_original.append(original_score)
            lambda_surrogate.append(surrogate_score)
        pooled_auroc[str(value)] = pair_auc(
            np.concatenate(lambda_original), np.concatenate(lambda_surrogate)
        )
    config = protocol["surrogate_gate"]
    primary_cells = {
        key: value
        for key, value in cells.items()
        if key.endswith(f"lambda={primary:g}")
    }
    primary_all_positive = all(
        value["median_paired_score_effect"] > 0.0
        for value in primary_cells.values()
    )
    primary_minimum_win = min(
        value["paired_win_fraction"] for value in primary_cells.values()
    )
    passed = bool(
        selected_count >= int(config["selected_coordinates_at_least"])
        and primary_all_positive
        and primary_minimum_win
        >= float(config["each_source_lambda_paired_win_fraction_at_least"])
        and pooled_auroc[str(primary)]
        >= float(config["each_lambda_pooled_auroc_at_least"])
    )
    return {
        "passed": passed,
        "selected_coordinate_count": int(selected_count),
        "interpretation": "positive-control sensitivity sanity, not mechanism specificity",
        "primary_blocking_lambda": primary,
        "sensitivity_lambda": float(
            protocol["surrogate_gate"]["sensitivity_reporting_lambda"]
        ),
        "primary_all_source_median_effects_strictly_positive": bool(
            primary_all_positive
        ),
        "primary_minimum_source_paired_win_fraction": float(
            primary_minimum_win
        ),
        "pooled_original_vs_surrogate_auroc_by_lambda": pooled_auroc,
        "cells": cells,
    }


def matched_flat_control_gate(
    original_gate: pd.DataFrame,
    shaped_variants: dict[float, pd.DataFrame],
    flat_variants: dict[float, pd.DataFrame],
    projection: dict[str, np.ndarray],
    score_center: float,
    score_scale: float,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Test shaped attenuation against equal-total-power flat attenuation."""

    cells: dict[str, dict[str, float]] = {}
    differences_by_source_lambda: dict[tuple[str, float], np.ndarray] = {}
    pooled_auc: dict[str, float] = {}
    for value in sorted(shaped_variants):
        shaped = shaped_variants[value]
        flat = flat_variants[value]
        pooled_flat: list[np.ndarray] = []
        pooled_shaped: list[np.ndarray] = []
        for source in sorted(original_gate["source"].astype(str).unique()):
            original_source = original_gate.loc[
                original_gate["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            shaped_source = shaped.loc[
                shaped["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            flat_source = flat.loc[
                flat["source"].astype(str).eq(source)
            ].reset_index(drop=True)
            _aligned_values(original_source, shaped_source)
            _aligned_values(original_source, flat_source)
            shaped_score = (
                raw_score(shaped_source, projection) - score_center
            ) / score_scale
            flat_score = (
                raw_score(flat_source, projection) - score_center
            ) / score_scale
            difference = shaped_score - flat_score
            cells[f"{source}|lambda={value:g}"] = {
                "median_shaped_minus_matched_flat": float(np.median(difference)),
                "shaped_above_flat_fraction": float(np.mean(difference > 0.0)),
                "matched_flat_vs_shaped_auroc": pair_auc(flat_score, shaped_score),
                "count": int(len(difference)),
            }
            differences_by_source_lambda[(source, value)] = difference
            pooled_flat.append(flat_score)
            pooled_shaped.append(shaped_score)
        pooled_auc[str(value)] = pair_auc(
            np.concatenate(pooled_flat), np.concatenate(pooled_shaped)
        )
    config = protocol["matched_flat_control"]
    primary = float(config["primary_blocking_lambda"])
    primary_cells = {
        key: value
        for key, value in cells.items()
        if key.endswith(f"lambda={primary:g}")
    }
    minimum_effect = min(
        value["median_shaped_minus_matched_flat"]
        for value in primary_cells.values()
    )
    minimum_win = min(
        value["shaped_above_flat_fraction"]
        for value in primary_cells.values()
    )
    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    bootstrap_values = np.empty(int(config["bootstrap_replicates"]), dtype=np.float64)
    sources = sorted(original_gate["source"].astype(str).unique())
    for replicate in range(len(bootstrap_values)):
        source_medians = []
        for source in sources:
            values = differences_by_source_lambda[(source, primary)]
            index = rng.integers(0, len(values), size=len(values))
            source_medians.append(float(np.median(values[index])))
        bootstrap_values[replicate] = float(np.mean(source_medians))
    lower, upper = np.quantile(bootstrap_values, (0.025, 0.975))
    passed = bool(minimum_effect > 0.0 and float(lower) > 0.0)
    return {
        "passed": passed,
        "interpretation": (
            "mechanism-specific contrast against a flat high-band response "
            "with matched mean squared attenuation"
        ),
        "primary_blocking_lambda": primary,
        "minimum_primary_source_median_shaped_minus_flat": float(
            minimum_effect
        ),
        "minimum_primary_source_shaped_above_flat_fraction": float(
            minimum_win
        ),
        "source_stratified_bootstrap": {
            "unit": "image",
            "replicates": int(config["bootstrap_replicates"]),
            "seed": int(config["bootstrap_seed"]),
            "estimand": "equal-source mean of source medians",
            "estimate": float(
                np.mean(
                    [
                        np.median(differences_by_source_lambda[(source, primary)])
                        for source in sources
                    ]
                )
            ),
            "percentile_95_ci": [float(lower), float(upper)],
        },
        "pooled_matched_flat_vs_shaped_auroc_by_lambda": pooled_auc,
        "cells": cells,
    }


def source_worst_threshold(
    calibration: pd.DataFrame, q: float
) -> tuple[float, dict[str, float]]:
    thresholds = {
        str(source): float(
            np.quantile(group[SCORE_COLUMN].to_numpy(), q, method="higher")
        )
        for source, group in calibration.groupby("source", sort=True)
    }
    return max(thresholds.values()), thresholds


def real_fpr(frame: pd.DataFrame, threshold: float) -> dict[str, Any]:
    def estimate(values: np.ndarray) -> dict[str, Any]:
        decisions = np.asarray(values) > threshold
        count = int(np.sum(decisions))
        total = int(len(decisions))
        proportion = count / total
        z = 1.959963984540054
        denominator = 1.0 + z * z / total
        center = (proportion + z * z / (2.0 * total)) / denominator
        half = (
            z
            * np.sqrt(
                proportion * (1.0 - proportion) / total
                + z * z / (4.0 * total * total)
            )
            / denominator
        )
        return {
            "fpr": float(proportion),
            "false_positive_count": count,
            "count": total,
            "wilson_95_ci": [float(center - half), float(center + half)],
        }

    overall = estimate(frame[SCORE_COLUMN].to_numpy())
    by_source = {
        str(source): estimate(group[SCORE_COLUMN].to_numpy())
        for source, group in frame.groupby("source", sort=True)
    }
    return {
        "overall": overall["fpr"],
        "overall_detail": overall,
        "by_source": {
            source: detail["fpr"] for source, detail in by_source.items()
        },
        "by_source_detail": by_source,
    }


def leave_one_source_out_threshold_audit(
    calibration: pd.DataFrame, heldout: pd.DataFrame, q: float
) -> dict[str, Any]:
    audit: dict[str, Any] = {}
    sources = sorted(calibration["source"].astype(str).unique())
    for excluded in sources:
        remaining = calibration.loc[
            ~calibration["source"].astype(str).eq(excluded)
        ]
        threshold, source_thresholds = source_worst_threshold(remaining, q)
        test = heldout.loc[heldout["source"].astype(str).eq(excluded)]
        audit[excluded] = {
            "threshold_from_other_sources": threshold,
            "contributing_source_thresholds": source_thresholds,
            "excluded_source_heldout_fpr": float(
                np.mean(test[SCORE_COLUMN].to_numpy() > threshold)
            ),
            "count": int(len(test)),
        }
    return audit


def _projection_payload(
    projection: dict[str, np.ndarray],
    score_center: float,
    score_scale: float,
    threshold: float,
) -> dict[str, np.ndarray]:
    return {
        "feature_names": np.asarray(FEATURES),
        "score_center": np.asarray(score_center),
        "score_scale": np.asarray(score_scale),
        "fixed_threshold": np.asarray(threshold),
        **projection,
    }


def write_real_report(
    output: Path,
    all_passed: bool,
    surrogate_gate: dict[str, Any],
    fpr: dict[str, Any],
    threshold: float,
) -> None:
    status = "PASS" if all_passed else "NO-GO"
    report = (
        "# Real-only CDAS gate\n\n"
        f"- Status: **{status}**\n"
        f"- Selected coordinates: **{surrogate_gate['selected_coordinate_count']}**\n"
        f"- Independent surrogate gate: **{surrogate_gate['passed']}**\n"
        f"- Fixed internal-real threshold: **{threshold:.6f}**\n"
        f"- Untouched heldout-real FPR: **{fpr['overall']:.4f}**\n"
        "- Fake/Chameleon files read: **0**\n\n"
        "This default run stops here. A later explicit `--unlock-downstream` "
        "process is required even after PASS.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")


def run_real_only(
    protocol_path: Path,
    protocol: dict[str, Any],
    output: Path,
    workers: int,
) -> dict[str, Any]:
    verify_parents(protocol, deferred=False)
    output.mkdir(parents=True, exist_ok=True)
    stale_checkpoint = output / CHECKPOINT_NAME
    if stale_checkpoint.exists():
        stale_checkpoint.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_project_path(protocol["data"]["predictor_checkpoint"])
    model, transforms = load_predictor(checkpoint_path, device)
    expanded = load_real_features(protocol)
    manifest_source = pd.read_csv(
        resolve_project_path(protocol["data"]["real_manifest"])
    )
    if (
        expanded["path"].astype(str).map(canonical_path).tolist()
        != manifest_source["path"].astype(str).map(canonical_path).tolist()
    ):
        raise ProtocolError("Expanded original features and real manifest diverged")
    old_pool = pd.read_csv(
        resolve_project_path(protocol["data"]["old_p3_real_pool"]),
        usecols=["path", "source", "role", "label", "generator", "content_id"],
    )
    old_pool_path = resolve_project_path(protocol["data"]["old_p3_real_pool"])
    remaining, exclusion_audit = exclude_old_p3_overlap(
        expanded,
        old_pool,
        output,
        workers,
        {"old_p3_real_pool_sha256": sha256(old_pool_path)},
        protocol["exclusion"],
    )
    exclusion_path = output / "old_p3_overlap_exclusion_audit.json"
    exclusion_path.write_text(
        json.dumps(exclusion_audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    role_manifest, role_audit = build_role_manifest(remaining, protocol)
    role_manifest, phash_audit = audit_role_near_duplicates(
        role_manifest, workers
    )
    role_audit["phash_cross_role_audit"] = phash_audit
    role_manifest_path = output / "real_role_manifest.csv"
    role_manifest.to_csv(role_manifest_path, index=False)
    role_audit_path = output / "real_role_integrity_audit.json"
    role_audit_path.write_text(
        json.dumps(role_audit, indent=2, sort_keys=True), encoding="utf-8"
    )
    if role_audit["exact_cross_role_duplicate_count"] != 0:
        raise ProtocolError("Exact content duplicate crosses CDAS roles")
    if not phash_audit["passed"]:
        raise ProtocolError("pHash Hamming<=2 near duplicate crosses CDAS roles")

    reference = role_manifest.loc[
        role_manifest["cdas_role"].eq("direction_fit")
    ].reset_index(drop=True)
    gate_meta = role_manifest.loc[
        role_manifest["cdas_role"].eq("surrogate_gate")
    ].reset_index(drop=True)
    threshold_meta = role_manifest.loc[
        role_manifest["cdas_role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout = role_manifest.loc[
        role_manifest["cdas_role"].eq("heldout_gate")
    ].reset_index(drop=True)

    direction_meta = reference.copy()
    gate_extract_meta = gate_meta.copy()
    surrogate_meta = pd.concat(
        (direction_meta, gate_extract_meta), ignore_index=True
    )
    lambdas = tuple(float(v) for v in protocol["attenuation"]["lambdas"])
    cache_identity = {
        "cache_schema": "cdas-shaped-flat-v2-overwrite-original-features",
        "protocol_sha256": sha256(protocol_path),
        "attenuation_module_sha256": sha256(
            BASE_DIR / "conditional_dct_attenuation.py"
        ),
        "predictor_sha256": sha256(checkpoint_path),
        "paths_sha256": hashlib.sha256(
            "\n".join(
                surrogate_meta["path"]
                .astype(str)
                .map(canonical_path)
                .tolist()
            ).encode("utf-8")
        ).hexdigest(),
        "lambdas": ",".join(f"{value:g}" for value in lambdas),
    }
    variants, original_tokens, flat_energy_audit = (
        extract_or_load_surrogate_features(
        surrogate_meta,
        lambdas,
        int(protocol["preprocessing"]["resolution"]),
        workers,
        model,
        transforms,
        device,
        output,
        cache_identity,
        )
    )
    maximum_energy_error = max(
        float(value["maximum_non_degenerate_relative_energy_error"])
        for value in flat_energy_audit.values()
    )
    if maximum_energy_error > float(
        protocol["matched_flat_control"]["maximum_relative_energy_error"]
    ):
        raise ProtocolError("Matched-flat per-patch energy equality failed")

    if original_tokens is None:
        gate_tokens = extract_original_tokens(
            gate_meta,
            int(protocol["preprocessing"]["resolution"]),
            workers,
        )
    else:
        gate_tokens = original_tokens[len(reference) :]
    backbone_gate = fresh_backbone_gate(
        gate_meta,
        gate_tokens,
        model,
        transforms,
        device,
        protocol,
    )
    (output / "fresh_backbone_gate.json").write_text(
        json.dumps(backbone_gate, indent=2), encoding="utf-8"
    )
    reference_variants = {
        value: frame.loc[frame["cdas_role"].eq("direction_fit")].reset_index(drop=True)
        for value, frame in variants["shaped"].items()
    }
    gate_shaped_variants = {
        value: frame.loc[
            frame["cdas_role"].eq("surrogate_gate")
        ].reset_index(drop=True)
        for value, frame in variants["shaped"].items()
    }
    gate_flat_variants = {
        value: frame.loc[
            frame["cdas_role"].eq("surrogate_gate")
        ].reset_index(drop=True)
        for value, frame in variants["flat"].items()
    }
    projection, projection_audit = learn_projection(
        reference, reference_variants, protocol
    )
    reference_raw = raw_score(reference, projection)
    score_center = float(np.median(reference_raw))
    score_scale = float(
        max(
            1.4826 * np.median(np.abs(reference_raw - score_center)),
            float(protocol["score"]["scale_floor"]),
        )
    )
    independent_gate = independent_surrogate_gate(
        gate_meta,
        gate_shaped_variants,
        projection,
        score_center,
        score_scale,
        int(projection_audit["selected_count"]),
        protocol,
    )
    flat_control = matched_flat_control_gate(
        gate_meta,
        gate_shaped_variants,
        gate_flat_variants,
        projection,
        score_center,
        score_scale,
        protocol,
    )
    scored_reference = add_score(reference, projection, score_center, score_scale)
    scored_gate = add_score(gate_meta, projection, score_center, score_scale)
    scored_threshold = add_score(
        threshold_meta, projection, score_center, score_scale
    )
    scored_heldout = add_score(heldout, projection, score_center, score_scale)
    threshold, source_thresholds = source_worst_threshold(
        scored_threshold, float(protocol["score"]["real_quantile"])
    )
    fpr = real_fpr(scored_heldout, threshold)
    loso_threshold_audit = leave_one_source_out_threshold_audit(
        scored_threshold,
        scored_heldout,
        float(protocol["score"]["real_quantile"]),
    )
    real_config = protocol["real_only_gate"]
    real_gate_passed = bool(
        fpr["overall"]
        <= float(real_config["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(real_config["heldout_each_source_fpr_at_most"])
    )
    coordinate_gate_passed = bool(
        int(projection_audit["selected_count"])
        >= int(protocol["surrogate_gate"]["selected_coordinates_at_least"])
    )
    all_passed = bool(
        backbone_gate["passed"]
        and coordinate_gate_passed
        and independent_gate["passed"]
        and real_gate_passed
    )

    projection_path = output / "projection.npz"
    np.savez_compressed(
        projection_path,
        **_projection_payload(
            projection, score_center, score_scale, threshold
        ),
    )
    (output / "projection_audit.json").write_text(
        json.dumps(projection_audit, indent=2), encoding="utf-8"
    )
    for name, frame in (
        ("reference", scored_reference),
        ("independent_surrogate_gate_original", scored_gate),
        ("threshold", scored_threshold),
        ("heldout", scored_heldout),
    ):
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)

    metrics: dict[str, Any] = {
        "status": "PASS" if all_passed else "NO-GO",
        "protocol_sha256": sha256(protocol_path),
        "runner_sha256": sha256(Path(__file__)),
        "attenuation_module_sha256": sha256(
            BASE_DIR / "conditional_dct_attenuation.py"
        ),
        "predictor_sha256": sha256(checkpoint_path),
        "real_features_sha256": sha256(
            resolve_project_path(protocol["data"]["real_features"])
        ),
        "projection_sha256": sha256(projection_path),
        "real_role_manifest_sha256": sha256(role_manifest_path),
        "old_p3_exclusion_audit_sha256": sha256(exclusion_path),
        "fake_images_read": 0,
        "chameleon_images_read": 0,
        "deferred_files_accessed": False,
        "old_p3_overlap_exclusion": exclusion_audit,
        "role_integrity": role_audit,
        "fresh_backbone_gate": backbone_gate,
        "matched_flat_energy_audit": flat_energy_audit,
        "projection": projection_audit,
        "coordinate_count_gate_passed": coordinate_gate_passed,
        "independent_surrogate_gate": independent_gate,
        "matched_flat_specificity": {
            **flat_control,
            "blocking_for_detector": False,
            "mechanism_label": (
                "radially-shaped attenuation sensitive"
                if flat_control["passed"]
                else "generic high-frequency attenuation surrogate"
            ),
        },
        "real_only_gate": {
            "passed": real_gate_passed,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
            "leave_one_source_out_threshold_audit": loso_threshold_audit,
        },
        "all_real_gates_passed": all_passed,
    }
    metrics_path = output / "real_only_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_real_report(output, all_passed, independent_gate, fpr, threshold)
    if all_passed:
        checkpoint = {
            "schema": "realonly-cdas-pass-v1",
            "status": "PASS",
            "protocol_sha256": sha256(protocol_path),
            "runner_sha256": sha256(Path(__file__)),
            "attenuation_module_sha256": sha256(
                BASE_DIR / "conditional_dct_attenuation.py"
            ),
            "predictor_sha256": sha256(checkpoint_path),
            "real_features_sha256": sha256(
                resolve_project_path(protocol["data"]["real_features"])
            ),
            "projection_sha256": sha256(projection_path),
            "real_role_manifest_sha256": sha256(role_manifest_path),
            "old_p3_exclusion_audit_sha256": sha256(exclusion_path),
            "real_only_metrics_sha256": sha256(metrics_path),
            "fixed_threshold": threshold,
        }
        stale_checkpoint.write_text(
            json.dumps(checkpoint, indent=2, sort_keys=True), encoding="utf-8"
        )
    print(json.dumps(metrics, indent=2), flush=True)
    print(
        "CDAS default execution stopped after real-only gates; "
        "no deferred file was accessed.",
        flush=True,
    )
    return metrics


def load_projection(path: Path) -> tuple[dict[str, np.ndarray], float, float, float]:
    with np.load(path, allow_pickle=False) as archive:
        names = archive["feature_names"].astype(str).tolist()
        if names != FEATURES:
            raise RealOnlyGateFailure("Projection feature schema changed")
        projection = {
            name: archive[name]
            for name in (
                "center",
                "scale",
                "weight",
                "selected",
                "minimum_effect",
                "source_shift",
                "effect_matrix",
            )
        }
        return (
            projection,
            float(archive["score_center"]),
            float(archive["score_scale"]),
            float(archive["fixed_threshold"]),
        )


def validate_unlock_checkpoint(
    protocol_path: Path,
    protocol: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    checkpoint_path = output / CHECKPOINT_NAME
    if not checkpoint_path.exists():
        raise RealOnlyGateFailure(
            "--unlock-downstream requires a pre-existing real-only PASS checkpoint"
        )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    expected = {
        "schema": "realonly-cdas-pass-v1",
        "status": "PASS",
        "protocol_sha256": sha256(protocol_path),
        "runner_sha256": sha256(Path(__file__)),
        "attenuation_module_sha256": sha256(
            BASE_DIR / "conditional_dct_attenuation.py"
        ),
        "predictor_sha256": sha256(
            resolve_project_path(protocol["data"]["predictor_checkpoint"])
        ),
        "real_features_sha256": sha256(
            resolve_project_path(protocol["data"]["real_features"])
        ),
        "projection_sha256": sha256(output / "projection.npz"),
        "real_only_metrics_sha256": sha256(output / "real_only_metrics.json"),
        "real_role_manifest_sha256": sha256(output / "real_role_manifest.csv"),
        "old_p3_exclusion_audit_sha256": sha256(
            output / "old_p3_overlap_exclusion_audit.json"
        ),
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RealOnlyGateFailure(
                f"Invalid CDAS unlock checkpoint field: {key}"
            )
    metrics = json.loads(
        (output / "real_only_metrics.json").read_text(encoding="utf-8")
    )
    if metrics.get("all_real_gates_passed") is not True:
        raise RealOnlyGateFailure("Stored CDAS real-only metrics are not PASS")
    return checkpoint


def binary_metrics(
    frame: pd.DataFrame, threshold: float
) -> dict[str, float]:
    labels = (
        frame["label"].astype(str).str.lower().eq("fake").astype(np.int8).to_numpy()
    )
    if set(labels.tolist()) != {0, 1}:
        raise ProtocolError("Downstream block must contain real and fake rows")
    values = frame[SCORE_COLUMN].to_numpy(np.float64)
    decision = values > threshold
    real = labels == 0
    fake = labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "fixed_internal_threshold": float(threshold),
        "empirical_real_fpr_at_fixed_threshold": float(np.mean(decision[real])),
        "fake_tpr_at_fixed_threshold": float(np.mean(decision[fake])),
        "balanced_accuracy_at_fixed_threshold": float(
            0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))
        ),
    }


def genimage_metrics(
    frame: pd.DataFrame, threshold: float
) -> dict[str, Any]:
    overall = binary_metrics(frame, threshold)
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator: dict[str, float] = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator", sort=True):
        pair = pd.concat((real, fake), ignore_index=True)
        labels = pair["label"].astype(str).str.lower().eq("fake").astype(np.int8)
        by_generator[str(generator)] = float(
            roc_auc_score(labels, pair[SCORE_COLUMN])
        )
    return {
        **overall,
        "by_generator_auroc": by_generator,
        "macro_auroc": float(np.mean(list(by_generator.values()))),
        "minimum_generator_auroc": float(min(by_generator.values())),
    }


def _read_downstream_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {"path", "label", *FEATURES} - set(frame.columns)
    if missing:
        raise ProtocolError(f"Downstream feature CSV misses {sorted(missing)}")
    return frame


def run_unlocked_downstream(
    protocol_path: Path,
    protocol: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    # This validation, including all real-only artifact hashes, happens before
    # any deferred path is hashed, opened, stat'ed, or otherwise inspected.
    checkpoint = validate_unlock_checkpoint(protocol_path, protocol, output)
    verify_parents(protocol, deferred=False)
    verify_parents(protocol, deferred=True)
    projection, score_center, score_scale, threshold = load_projection(
        output / "projection.npz"
    )
    data = protocol["data"]
    frames = {
        "genimage": _read_downstream_frame(
            resolve_project_path(data["genimage_features"])
        ),
        "chameleon_a": _read_downstream_frame(
            resolve_project_path(data["chameleon_block_a_features"])
        ),
        "chameleon_b": _read_downstream_frame(
            resolve_project_path(data["chameleon_block_b_features"])
        ),
    }
    scored = {
        name: add_score(frame, projection, score_center, score_scale)
        for name, frame in frames.items()
    }
    combined = pd.concat(
        (scored["chameleon_a"], scored["chameleon_b"]), ignore_index=True
    )
    results = {
        "protocol_sha256": sha256(protocol_path),
        "unlock_checkpoint_sha256": sha256(output / CHECKPOINT_NAME),
        "unlocked_for_current_run": True,
        "fit_or_calibration_images_from_genimage": 0,
        "fit_or_calibration_images_from_chameleon": 0,
        "fixed_internal_real_threshold": threshold,
        "genimage": genimage_metrics(scored["genimage"], threshold),
        "chameleon_a_strict_zero_shot": binary_metrics(
            scored["chameleon_a"], threshold
        ),
        "chameleon_b_strict_zero_shot": binary_metrics(
            scored["chameleon_b"], threshold
        ),
        "chameleon_combined_strict_zero_shot": binary_metrics(
            combined, threshold
        ),
    }
    for name, frame in scored.items():
        columns = [
            column
            for column in ("path", "label", "generator", SCORE_COLUMN)
            if column in frame
        ]
        frame[columns].to_csv(
            output / f"{name}_scores.csv", index=False
        )
    metrics_path = output / "downstream_metrics.json"
    metrics_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    gen = results["genimage"]
    cham = results["chameleon_combined_strict_zero_shot"]
    report = (
        "# CDAS explicitly unlocked downstream evaluation\n\n"
        f"- GenImage Macro-AUROC: **{gen['macro_auroc']:.4f}**\n"
        f"- GenImage minimum-generator AUROC: "
        f"**{gen['minimum_generator_auroc']:.4f}**\n"
        f"- Chameleon strict zero-shot combined AUROC: "
        f"**{cham['auroc']:.4f}**\n"
        f"- Chameleon empirical FPR at unchanged internal threshold: "
        f"**{cham['empirical_real_fpr_at_fixed_threshold']:.4f}**\n\n"
        "No GenImage or Chameleon image was used for direction fitting, "
        "coordinate selection, score standardization, or threshold calibration.\n"
    )
    (output / "downstream_report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    _ = checkpoint  # checkpoint is retained as an explicit audit dependency.
    return results


def run(
    protocol_path: Path,
    output: Path,
    workers: int | None = None,
    unlock_downstream: bool = False,
) -> dict[str, Any]:
    protocol_path = resolve_cli_path(protocol_path)
    output = resolve_cli_path(output)
    protocol = read_protocol(protocol_path)
    selected_workers = (
        int(workers)
        if workers is not None
        else int(protocol["runtime"]["workers"])
    )
    if selected_workers < 1:
        raise ValueError("workers must be positive")
    if unlock_downstream:
        return run_unlocked_downstream(protocol_path, protocol, output)
    return run_real_only(
        protocol_path, protocol, output, selected_workers
    )


def main() -> None:
    args = parse_args()
    run(
        args.protocol,
        args.output,
        workers=args.workers,
        unlock_downstream=bool(args.unlock_downstream),
    )


if __name__ == "__main__":
    main()
