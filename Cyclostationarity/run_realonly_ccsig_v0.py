"""Run the frozen Conditional Cross-scale Shared-Innovation Gain pilot.

The runner has a hard information boundary: deferred GenImage and Chameleon
files are neither opened nor hashed until every registered real-only gate has
passed.  The expanded real manifest is repartitioned only after excluding the
byte identities of every image in the complete V4 predictor split.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import unicodedata
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


SCORE = "T_ccsig"
SUBBANDS = tuple(
    f"j{level}_{orientation}"
    for level in range(1, 4)
    for orientation in ("D", "H", "V")
)
PARENT_SPLIT_ROLES = (
    "pred_train",
    "pred_validation",
    "white",
    "calibration",
    "test_real",
)
STRIDE_PHASES = ((0, 0), (1, 1))
STRIDE = 2
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_CI_QUANTILES = (0.025, 0.975)
CACHE_VERSION = "CCSIG-v0-standardized-residual-maps-v1"
_CACHE_RUNTIME_IDENTITY: str | None = None
_CACHE_RUNTIME_AUDIT: dict[str, object] | None = None


class ProtocolViolation(RuntimeError):
    """Raised when frozen inputs or registered behavior changed."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_path(value: str | Path) -> str:
    absolute = str(Path(str(value)).resolve(strict=False))
    return unicodedata.normalize("NFC", absolute).replace("\\", "/").casefold()


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def clear_stale_result_files(output: Path) -> None:
    """Remove only known runner results; resumable residual caches are retained."""

    names = (
        "metrics.json",
        "report.md",
        "real_only_metrics.json",
        "real_manifest.csv",
        "manifest_audit.json",
        "operator_fit_nll.csv",
        "operator_fit_scores.csv",
        "threshold_calibration_scores.csv",
        "heldout_scores.csv",
        "genimage_scores.csv",
        "chameleon_a_scores.csv",
        "chameleon_b_scores.csv",
        "operator_fit_extraction_audit.json",
        "threshold_calibration_extraction_audit.json",
        "heldout_extraction_audit.json",
        "genimage_extraction_audit.json",
        "chameleon_a_extraction_audit.json",
        "chameleon_b_extraction_audit.json",
    )
    for name in names:
        (output / name).unlink(missing_ok=True)


def configure_cache_identity(protocol_path: Path, checkpoint: Path) -> dict[str, object]:
    """Bind cached maps to every implementation input that can change pixels."""

    import pywt
    import torch

    project = checkpoint.parents[2]
    source_files = {
        "runner": Path(__file__).resolve(),
        "protocol": protocol_path.resolve(),
        "csd_preprocessing": project / "cyclo_pilot" / "csd.py",
        "full_map_model": project / "cyclo_pilot" / "csd_full_v3.py",
        "checkpoint_loader": project / "cyclo_pilot" / "conditional_tail_scan.py",
    }
    hashes = {name: sha256_file(path) for name, path in source_files.items()}
    audit: dict[str, object] = {
        "cache_version": CACHE_VERSION,
        "source_sha256": hashes,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "pywavelets_version": pywt.__version__,
    }
    identity = sha256_text(json.dumps(audit, sort_keys=True, separators=(",", ":")))
    audit["identity_sha256"] = identity
    global _CACHE_RUNTIME_IDENTITY, _CACHE_RUNTIME_AUDIT
    _CACHE_RUNTIME_IDENTITY = identity
    _CACHE_RUNTIME_AUDIT = audit
    return audit


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    validate_frozen_protocol(protocol)
    return protocol


def validate_frozen_protocol(protocol: Mapping[str, Any]) -> None:
    if protocol.get("locked") is not True or protocol.get("short_name") != "CCSIG-v0":
        raise ProtocolViolation("CCSIG-v0 protocol must be locked")
    real = protocol["real_reference"]
    expected_roles = (
        "predictor_fit",
        "predictor_validation",
        "surrogate_validation",
        "threshold_calibration",
        "heldout_gate",
    )
    if tuple(real.get("candidate_roles", ())) != expected_roles:
        raise ProtocolViolation("CCSIG pooled candidate roles changed")
    if int(real["per_source_limit"]) != 32:
        raise ProtocolViolation("CCSIG per-source limit changed")
    if len(set(map(str, real["sources"]))) != 5:
        raise ProtocolViolation("CCSIG requires five distinct registered sources")
    assigned_roles = (
        str(real["operator_fit_role"]),
        str(real["threshold_role"]),
        str(real["heldout_role"]),
    )
    if len(set(assigned_roles)) != 3 or not all(
        role.startswith("CCSIG_") for role in assigned_roles
    ):
        raise ProtocolViolation("CCSIG repartition role names changed")
    selection = str(real.get("selection", "")).casefold()
    for phrase in (
        "pool the listed historical real roles",
        "unsalted sha256(path string)",
        "three consecutive disjoint groups of 32",
    ):
        if phrase not in selection:
            raise ProtocolViolation(f"CCSIG selection rule no longer contains {phrase!r}")

    representation = protocol["representation"]
    if int(representation["input_resolution"]) != 256:
        raise ProtocolViolation("CCSIG resolution changed")
    if tuple(representation["subband_order"]) != SUBBANDS:
        raise ProtocolViolation("CCSIG subband order changed")
    if not math.isclose(float(representation["covariance_shrinkage"]), 0.05):
        raise ProtocolViolation("CCSIG covariance shrinkage changed")
    if tuple(map(int, representation["relative_shift_yx"])) != (37, 53):
        raise ProtocolViolation("CCSIG shift control changed")

    score = protocol["score"]
    if tuple(tuple(map(int, pair)) for pair in score["scale_pairs"]) != ((1, 2), (2, 3)):
        raise ProtocolViolation("CCSIG scale pairs changed")
    if str(score["primary"]) != SCORE:
        raise ProtocolViolation("CCSIG primary score changed")
    if not math.isclose(float(score["singular_value_max"]), 0.999):
        raise ProtocolViolation("CCSIG singular-value cap changed")
    if not math.isclose(float(score["real_quantile"]), 0.95):
        raise ProtocolViolation("CCSIG threshold quantile changed")

    gates = protocol["real_only_gates"]
    frozen_gates = {
        "operator_fit_min_images_per_source": 24,
        "threshold_min_images_per_source": 24,
        "heldout_min_images_per_source": 24,
        "heldout_overall_fpr_max": 0.05,
        "heldout_each_source_fpr_max": 0.10,
        "finite_fraction_required": 1.0,
        "two_stride_phase_spearman_min": 0.90,
    }
    for key, expected in frozen_gates.items():
        if not math.isclose(float(gates[key]), expected):
            raise ProtocolViolation(f"CCSIG real-only gate changed: {key}")
    if gates.get("predictor_each_source_each_subband_nll_delta_below_zero") is not True:
        raise ProtocolViolation("CCSIG predictor NLL gate changed")
    if real.get("no_chameleon_real_for_fit_or_threshold") is not True:
        raise ProtocolViolation("CCSIG Chameleon exclusion changed")

    runtime = protocol["runtime"]
    if int(runtime["image_chunk_size"]) != 8 or int(runtime["inference_batch_size"]) != 18:
        raise ProtocolViolation("CCSIG frozen inference batching changed")


def verify_file(path: str | Path, expected: str, name: str) -> str:
    observed = sha256_file(path)
    if observed.casefold() != str(expected).casefold():
        raise ProtocolViolation(
            f"{name} SHA256 mismatch: {Path(path)}: {observed} != {expected}"
        )
    return observed


def verify_real_only_parents(protocol: Mapping[str, Any]) -> dict[str, str]:
    parent = protocol["parent"]
    real = protocol["real_reference"]
    return {
        "checkpoint": verify_file(
            parent["checkpoint"], parent["checkpoint_sha256"], "V4 checkpoint"
        ),
        "split_manifest": verify_file(
            parent["split_manifest"],
            parent["split_manifest_sha256"],
            "V4 split manifest",
        ),
        "expanded_real_manifest": verify_file(
            real["manifest"], real["manifest_sha256"], "expanded real manifest"
        ),
    }


def _hash_one(value: str) -> tuple[str, str]:
    return value, sha256_file(value)


def hash_paths(
    paths: Sequence[str], workers: int, stage: str
) -> dict[str, str]:
    if not paths:
        raise ProtocolViolation(f"{stage} contains no paths")
    output: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for index, (value, digest) in enumerate(executor.map(_hash_one, paths), 1):
            output[value] = digest
            if index % 512 == 0 or index == len(paths):
                print(f"  {stage}: {index}/{len(paths)} content hashes", flush=True)
    if len(output) != len(paths):
        raise ProtocolViolation(f"{stage} contains duplicate literal paths")
    return output


def load_parent_content_hashes(
    split_path: Path, workers: int
) -> tuple[set[str], dict[str, object]]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    missing = set(PARENT_SPLIT_ROLES) - set(split)
    if missing:
        raise ProtocolViolation(f"V4 split lacks roles: {sorted(missing)}")
    role_paths: dict[str, list[str]] = {}
    all_paths: list[str] = []
    for role in PARENT_SPLIT_ROLES:
        values = split[role]
        if not isinstance(values, list) or not values:
            raise ProtocolViolation(f"V4 split role {role} is empty or malformed")
        role_paths[role] = [str(value) for value in values]
        all_paths.extend(role_paths[role])
    canonical = [canonical_path(value) for value in all_paths]
    if len(canonical) != len(set(canonical)):
        raise ProtocolViolation("V4 full split repeats a normalized path")
    observed = hash_paths(all_paths, workers, "V4 full split")
    hashes = {value.casefold() for value in observed.values()}
    if len(hashes) != len(all_paths):
        raise ProtocolViolation("V4 full split contains byte-identical files")
    set_identity = sha256_text("\n".join(sorted(hashes)))
    return hashes, {
        "roles": {key: len(value) for key, value in role_paths.items()},
        "path_count": len(all_paths),
        "unique_content_count": len(hashes),
        "content_hash_set_sha256": set_identity,
    }


def _count_by(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, int]:
    return {
        "|".join(map(str, key if isinstance(key, tuple) else (key,))): int(len(group))
        for key, group in frame.groupby(list(columns), sort=True)
    }


def build_real_repartition(
    manifest: pd.DataFrame,
    protocol: Mapping[str, Any],
    parent_hashes: set[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Repartition a verified real pool using the literal frozen path string."""

    real = protocol["real_reference"]
    sources = tuple(map(str, real["sources"]))
    candidate_roles = tuple(map(str, real["candidate_roles"]))
    limit = int(real["per_source_limit"])
    required = {"path", "source", "role", "label", "content_sha256"}
    missing = required - set(manifest)
    if missing:
        raise ProtocolViolation(f"Expanded real manifest lacks {sorted(missing)}")
    if not manifest["label"].astype(str).str.strip().str.casefold().eq("real").all():
        raise ProtocolViolation("Expanded manifest contains a non-real row")
    frame = manifest.copy()
    frame["path"] = frame["path"].astype(str)
    frame["source"] = frame["source"].astype(str)
    frame["role"] = frame["role"].astype(str)
    frame["content_sha256"] = (
        frame["content_sha256"].astype(str).str.strip().str.casefold()
    )
    malformed = ~frame["content_sha256"].str.fullmatch(r"[0-9a-f]{64}")
    if malformed.any():
        raise ProtocolViolation("Expanded manifest contains malformed content hashes")
    if frame["path"].map(canonical_path).duplicated().any():
        raise ProtocolViolation("Expanded manifest contains duplicate normalized paths")
    if frame["content_sha256"].duplicated().any():
        raise ProtocolViolation("Expanded manifest contains byte-identical rows")

    internal = frame.loc[
        frame["source"].isin(sources) & frame["role"].isin(candidate_roles)
    ].copy()
    if set(internal["source"]) != set(sources):
        raise ProtocolViolation("Expanded manifest does not cover every CCSIG source")
    external_role = str(real["external_real_role"])
    external = frame.loc[frame["role"].eq(external_role)].copy()
    if external.empty:
        raise ProtocolViolation("Expanded manifest has no external-real candidates")
    if set(external["source"]) & set(sources):
        raise ProtocolViolation("External-real source aliases an internal source")

    eligible = pd.concat((internal, external), ignore_index=True)
    eligible["_path_order_sha256"] = eligible["path"].map(sha256_text)
    eligible["_parent_overlap"] = eligible["content_sha256"].isin(parent_hashes)
    remaining = eligible.loc[~eligible["_parent_overlap"]].copy()
    selected_blocks: list[pd.DataFrame] = []
    assigned_roles = (
        str(real["operator_fit_role"]),
        str(real["threshold_role"]),
        str(real["heldout_role"]),
    )
    source_audit: dict[str, object] = {}
    for source in sources:
        candidates = remaining.loc[remaining["source"].eq(source)].sort_values(
            ["_path_order_sha256", "path"], kind="mergesort"
        ).reset_index(drop=True)
        needed = limit * len(assigned_roles)
        if len(candidates) < needed:
            raise ProtocolViolation(
                f"Only {len(candidates)} post-exclusion rows for {source}; need {needed}"
            )
        chosen = candidates.iloc[:needed].copy()
        chosen["parent_role"] = chosen["role"]
        chosen["role"] = np.repeat(assigned_roles, limit)
        chosen["selection_order"] = np.tile(np.arange(limit), len(assigned_roles))
        chosen["path_order_sha256"] = chosen["_path_order_sha256"]
        selected_blocks.append(chosen)
        source_before = eligible.loc[eligible["source"].eq(source)]
        source_audit[source] = {
            "candidate_count": int(len(source_before)),
            "excluded_parent_content_count": int(source_before["_parent_overlap"].sum()),
            "post_exclusion_count": int(len(candidates)),
            "selected_count": int(len(chosen)),
            "selected_parent_roles": _count_by(chosen, ("parent_role",)),
            "unused_post_exclusion_count": int(len(candidates) - needed),
        }

    for source, group in external.groupby("source", sort=True):
        candidates = remaining.loc[
            remaining["source"].eq(str(source)) & remaining["role"].eq(external_role)
        ].sort_values(["_path_order_sha256", "path"], kind="mergesort")
        if len(candidates) < limit:
            raise ProtocolViolation(
                f"Only {len(candidates)} external-real rows for {source}; need {limit}"
            )
        chosen = candidates.iloc[:limit].copy()
        chosen["parent_role"] = chosen["role"]
        chosen["selection_order"] = np.arange(limit)
        chosen["path_order_sha256"] = chosen["_path_order_sha256"]
        selected_blocks.append(chosen)
        source_audit[str(source)] = {
            "candidate_count": int(len(group)),
            "excluded_parent_content_count": int(
                eligible.loc[eligible["source"].eq(str(source)), "_parent_overlap"].sum()
            ),
            "post_exclusion_count": int(len(candidates)),
            "selected_count": int(len(chosen)),
            "unused_post_exclusion_count": int(len(candidates) - limit),
        }

    selected = pd.concat(selected_blocks, ignore_index=True)
    if selected["content_sha256"].duplicated().any():
        raise ProtocolViolation("CCSIG assigned roles are not content-disjoint")
    if selected["content_sha256"].isin(parent_hashes).any():
        raise ProtocolViolation("CCSIG selection retained V4 parent content")
    fit_or_threshold = selected["role"].isin(assigned_roles[:2])
    if selected.loc[fit_or_threshold, "path"].map(canonical_path).str.contains(
        "/chameleon/", regex=False
    ).any():
        raise ProtocolViolation("Chameleon real entered CCSIG fitting or thresholding")
    for source in sources:
        for role in assigned_roles:
            count = int(
                (selected["source"].eq(source) & selected["role"].eq(role)).sum()
            )
            if count != limit:
                raise ProtocolViolation(f"CCSIG count changed for {source}/{role}: {count}")

    columns = [
        "path",
        "source",
        "role",
        "parent_role",
        "label",
        "content_sha256",
        "path_order_sha256",
        "selection_order",
    ]
    if "generator" in selected:
        columns.insert(5, "generator")
    selected = selected[columns].reset_index(drop=True)
    role_hashes = {
        role: sorted(selected.loc[selected["role"].eq(role), "content_sha256"])
        for role in (*assigned_roles, external_role)
    }
    cross_role_overlap: dict[str, int] = {}
    role_names = tuple(role_hashes)
    for left_index, left in enumerate(role_names):
        for right in role_names[left_index + 1 :]:
            cross_role_overlap[f"{left}|{right}"] = len(
                set(role_hashes[left]) & set(role_hashes[right])
            )
    audit = {
        "selection_rule": "unsalted SHA256 of literal manifest path UTF-8; stable mergesort",
        "allocation_rule": "three consecutive 32-row blocks per internal source",
        "candidate_roles": list(candidate_roles),
        "assigned_roles": list(assigned_roles),
        "external_role": external_role,
        "sources": source_audit,
        "counts": _count_by(selected, ("source", "role")),
        "cross_role_exact_content_overlap": cross_role_overlap,
        "parent_content_overlap_after_selection": 0,
    }
    return selected, audit


def prepare_real_manifest(
    protocol: Mapping[str, Any],
    parent_hashes: set[str],
    workers: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    path = Path(str(protocol["real_reference"]["manifest"]))
    manifest = pd.read_csv(path)
    real = protocol["real_reference"]
    candidate = manifest.loc[
        manifest["source"].astype(str).isin(map(str, real["sources"]))
        & manifest["role"].astype(str).isin(map(str, real["candidate_roles"]))
        | manifest["role"].astype(str).eq(str(real["external_real_role"]))
    ].copy()
    observed = hash_paths(candidate["path"].astype(str).tolist(), workers, "expanded real pool")
    actual = candidate["path"].astype(str).map(observed)
    claimed = candidate["content_sha256"].astype(str).str.strip().str.casefold()
    mismatch = actual.str.casefold().ne(claimed)
    if mismatch.any():
        example = candidate.loc[mismatch, "path"].iloc[0]
        raise ProtocolViolation(f"Expanded manifest content hash is stale: {example}")
    selected, audit = build_real_repartition(manifest, protocol, parent_hashes)
    audit["verified_candidate_file_count"] = int(len(candidate))
    return selected, audit


def load_v4_predictor(checkpoint: Path, requested_device: str) -> object:
    external_root = checkpoint.parents[2]
    root_text = str(external_root)
    added = root_text not in sys.path
    if added:
        sys.path.insert(0, root_text)
    try:
        module = importlib.import_module("cyclo_pilot.conditional_tail_scan")
        module_path = Path(str(module.__file__)).resolve()
        if external_root.resolve() not in module_path.parents:
            raise ProtocolViolation(
                f"cyclo_pilot resolved outside V4 project: {module_path}"
            )
        predictor = module.load_full_map_predictor_checkpoint(
            checkpoint, external_root, device=requested_device
        )
    finally:
        if added:
            sys.path.remove(root_text)
    if tuple(predictor.subband_names) != SUBBANDS:
        raise ProtocolViolation("Loaded V4 predictor subband order changed")
    return predictor


def resolve_device(value: str) -> str:
    if value not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device must be auto, cpu, or cuda")
    if value == "cpu":
        return value
    import torch

    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable")
    return "cuda" if torch.cuda.is_available() else "cpu"


def environment_audit() -> dict[str, str | bool]:
    import pywt
    import scipy
    import sklearn
    import torch

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "pywavelets": pywt.__version__,
    }


def artifact_fingerprint(row: Mapping[str, object], checkpoint_hash: str) -> str:
    if _CACHE_RUNTIME_IDENTITY is None:
        raise RuntimeError("Residual cache identity was not configured")
    payload = "|".join(
        (
            CACHE_VERSION,
            _CACHE_RUNTIME_IDENTITY,
            str(row["content_sha256"]).casefold(),
            checkpoint_hash.casefold(),
            "256",
            ",".join(SUBBANDS),
        )
    )
    return sha256_text(payload)


def artifact_path(cache_root: Path, row: Mapping[str, object]) -> Path:
    digest = str(row["content_sha256"]).casefold()
    return cache_root / digest[:2] / f"{digest}.npz"


def load_artifact(
    path: Path, row: Mapping[str, object], checkpoint_hash: str
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        expected = artifact_fingerprint(row, checkpoint_hash)
        if str(saved["fingerprint"].item()) != expected:
            raise ValueError("stale artifact fingerprint")
        output = {
            key: saved[key].copy()
            for key in ("conditional", "unconditional", "conditional_nll", "unconditional_nll")
        }
    if output["conditional"].shape != (9, 192, 192):
        raise ValueError("artifact conditional-map shape changed")
    if output["unconditional"].shape != (9, 192, 192):
        raise ValueError("artifact unconditional-map shape changed")
    if output["conditional_nll"].shape != (9,) or output["unconditional_nll"].shape != (9,):
        raise ValueError("artifact NLL shape changed")
    if not all(np.all(np.isfinite(value)) for value in output.values()):
        raise ValueError("artifact contains non-finite values")
    return output


def write_artifact(
    path: Path,
    row: Mapping[str, object],
    checkpoint_hash: str,
    artifact: Mapping[str, np.ndarray],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        fingerprint=np.asarray(artifact_fingerprint(row, checkpoint_hash)),
        conditional=np.asarray(artifact["conditional"], dtype=np.float32),
        unconditional=np.asarray(artifact["unconditional"], dtype=np.float32),
        conditional_nll=np.asarray(artifact["conditional_nll"], dtype=np.float64),
        unconditional_nll=np.asarray(artifact["unconditional_nll"], dtype=np.float64),
    )
    temporary.replace(path)


def _decode_wavelet(path: Path, predictor: object, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    csd = importlib.import_module("cyclo_pilot.csd")
    luma = csd.load_luma_center_crop(path, resolution=resolution)
    bands = csd.swt_subbands(luma, csd.CSDPatchConfig(resolution=resolution))
    if tuple(row[0] for row in bands) != tuple(predictor.subband_names):
        raise ProtocolViolation("Runtime SWT subband order differs from checkpoint")
    start = int(predictor.source_start)
    stop = resolution - start
    contexts = np.stack([row[1][start:stop, start:stop] for row in bands]).astype(np.float32)
    targets = np.stack([row[2][start:stop, start:stop] for row in bands]).astype(np.float32)
    return contexts, targets


def _infer_decoded_batch(
    decoded: Sequence[tuple[np.ndarray, np.ndarray]],
    predictor: object,
    inference_batch_size: int,
) -> list[dict[str, np.ndarray]]:
    import torch

    contexts = np.concatenate([row[0] for row in decoded], axis=0)
    targets = np.concatenate([row[1] for row in decoded], axis=0)
    subbands = np.tile(np.arange(9, dtype=np.int64), len(decoded))
    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(contexts), inference_batch_size):
            stop = min(start + inference_batch_size, len(contexts))
            tensor = torch.from_numpy(contexts[start:stop, None]).to(predictor.device)
            band = torch.from_numpy(subbands[start:stop]).to(predictor.device)
            mean, scale = predictor.model(tensor, band)
            means.append(mean.float().cpu().numpy())
            scales.append(scale.float().cpu().numpy())
    mean = np.concatenate(means, axis=0)
    scale = np.concatenate(scales, axis=0)
    radius = int(predictor.model.receptive_radius)
    valid = np.s_[..., radius:-radius, radius:-radius]
    mean = mean[valid]
    scale = scale[valid]
    target = targets[valid]
    expected_shape = (len(decoded) * 9, 192, 192)
    if mean.shape != expected_shape or scale.shape != expected_shape or target.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected predictor-map shapes: {mean.shape}, {scale.shape}, {target.shape}"
        )
    if np.any(scale <= 0.0):
        raise RuntimeError("V4 predictor emitted a non-positive scale")
    target_mean = predictor.model.target_mean.detach().cpu().numpy().astype(np.float64)
    target_scale = predictor.model.target_scale.detach().cpu().numpy().astype(np.float64)
    target64 = target.astype(np.float64)
    mean64 = mean.astype(np.float64)
    scale64 = scale.astype(np.float64)
    tiled_mean = np.tile(target_mean, len(decoded))[:, None, None]
    tiled_scale = np.tile(target_scale, len(decoded))[:, None, None]
    conditional = (target64 - mean64) / scale64
    unconditional = (target64 - tiled_mean) / tiled_scale
    constant = 0.5 * math.log(2.0 * math.pi)
    conditional_nll = np.mean(
        0.5 * conditional**2 + np.log(scale64) + constant, axis=(1, 2)
    )
    unconditional_nll = np.mean(
        0.5 * unconditional**2 + np.log(tiled_scale) + constant, axis=(1, 2)
    )
    results = []
    for image in range(len(decoded)):
        band_slice = slice(image * 9, (image + 1) * 9)
        artifact = {
            "conditional": conditional[band_slice].astype(np.float32),
            "unconditional": unconditional[band_slice].astype(np.float32),
            "conditional_nll": conditional_nll[band_slice],
            "unconditional_nll": unconditional_nll[band_slice],
        }
        if not all(np.all(np.isfinite(value)) for value in artifact.values()):
            raise RuntimeError("Non-finite V4 artifact")
        results.append(artifact)
    return results


def ensure_artifacts(
    metadata: pd.DataFrame,
    predictor: object,
    checkpoint_hash: str,
    cache_root: Path,
    output: Path,
    stage: str,
    resolution: int,
    image_chunk_size: int,
    inference_batch_size: int,
) -> dict[str, int]:
    rows = metadata.to_dict("records")
    pending: list[tuple[dict[str, object], bool]] = []
    reused = repaired = created = 0
    failures: list[dict[str, str]] = []
    for row in rows:
        path = artifact_path(cache_root, row)
        if path.exists():
            try:
                load_artifact(path, row, checkpoint_hash)
                reused += 1
                continue
            except Exception:
                pending.append((row, True))
        else:
            pending.append((row, False))

    completed = reused
    for start in range(0, len(pending), image_chunk_size):
        chunk = pending[start : start + image_chunk_size]
        decoded: list[tuple[np.ndarray, np.ndarray]] = []
        valid_rows: list[tuple[dict[str, object], bool]] = []
        for row, was_repair in chunk:
            try:
                decoded.append(_decode_wavelet(Path(str(row["path"])), predictor, resolution))
                valid_rows.append((row, was_repair))
            except Exception as error:
                failures.append({"path": str(row["path"]), "error": repr(error)})
        if decoded:
            try:
                artifacts = _infer_decoded_batch(decoded, predictor, inference_batch_size)
                for (row, was_repair), artifact in zip(valid_rows, artifacts):
                    write_artifact(
                        artifact_path(cache_root, row), row, checkpoint_hash, artifact
                    )
                    if was_repair:
                        repaired += 1
                    else:
                        created += 1
                    completed += 1
            except Exception as error:
                failures.extend(
                    {"path": str(row["path"]), "error": repr(error)}
                    for row, _ in valid_rows
                )
        print(
            f"  {stage}: {min(completed + len(failures), len(rows))}/{len(rows)} "
            f"(created={created}, reused={reused}, repaired={repaired}, failed={len(failures)})",
            flush=True,
        )
    audit: dict[str, object] = {
        "stage": stage,
        "expected": len(rows),
        "created": created,
        "reused": reused,
        "repaired": repaired,
        "failed": len(failures),
        "failures": failures,
    }
    write_json(output / f"{stage}_extraction_audit.json", audit)
    if failures or created + reused + repaired != len(rows):
        raise RuntimeError(f"{stage}: {len(failures)} image extractions failed")
    return {key: int(audit[key]) for key in ("expected", "created", "reused", "repaired", "failed")}


def _inverse_square_root(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 0.0) or not np.all(np.isfinite(eigenvalues)):
        raise FloatingPointError("Regularized covariance is not positive definite")
    return (eigenvectors * eigenvalues**-0.5) @ eigenvectors.T


def regularized_cca_gaussian_mi(
    left: np.ndarray,
    right: np.ndarray,
    shrinkage: float = 0.05,
    singular_value_max: float = 0.999,
) -> tuple[float, np.ndarray]:
    """Exact float64 per-image CCA with trace-preserving marginal shrinkage.

    Only the two within-block covariances are regularized; the cross-covariance
    remains empirical, as in ridge/regularized CCA.  Shrinkage is dimensionless:
    ``(1-a) S + a trace(S)/p I``.
    """

    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 3 or x.shape[0] != 3:
        raise ValueError("CCA blocks must both have shape (3,H,W)")
    x = x.reshape(3, -1).T
    y = y.reshape(3, -1).T
    if len(x) <= 3 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("CCA blocks are too short or non-finite")
    x = x - np.mean(x, axis=0, keepdims=True)
    y = y - np.mean(y, axis=0, keepdims=True)
    denominator = float(len(x) - 1)
    covariance_x = (x.T @ x) / denominator
    covariance_y = (y.T @ y) / denominator
    cross = (x.T @ y) / denominator
    dimension = covariance_x.shape[0]
    mean_x = float(np.trace(covariance_x) / dimension)
    mean_y = float(np.trace(covariance_y) / dimension)
    if mean_x <= 0.0 or mean_y <= 0.0:
        raise FloatingPointError("A CCA block has zero total variance")
    identity = np.eye(dimension, dtype=np.float64)
    regularized_x = (1.0 - shrinkage) * covariance_x + shrinkage * mean_x * identity
    regularized_y = (1.0 - shrinkage) * covariance_y + shrinkage * mean_y * identity
    whitened = _inverse_square_root(regularized_x) @ cross @ _inverse_square_root(regularized_y)
    singular = np.linalg.svd(whitened, compute_uv=False)
    singular = np.clip(singular, 0.0, singular_value_max)
    information = -0.5 * float(np.sum(np.log1p(-(singular**2))))
    if not np.isfinite(information):
        raise FloatingPointError("Gaussian-MI proxy is non-finite")
    return information, singular


def _phase(values: np.ndarray, phase: tuple[int, int] | None) -> np.ndarray:
    if phase is None:
        return values
    return values[..., phase[0] :: STRIDE, phase[1] :: STRIDE]


def _pair_branch_metrics(
    maps: np.ndarray,
    pair: tuple[int, int],
    shift_yx: tuple[int, int],
    shrinkage: float,
    singular_value_max: float,
    phase: tuple[int, int] | None,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    fine_scale, coarse_scale = pair
    fine = maps[(fine_scale - 1) * 3 : fine_scale * 3]
    coarse = maps[(coarse_scale - 1) * 3 : coarse_scale * 3]
    aligned, q_aligned = regularized_cca_gaussian_mi(
        _phase(fine, phase),
        _phase(coarse, phase),
        shrinkage,
        singular_value_max,
    )
    shifted_coarse = np.roll(coarse, shift=shift_yx, axis=(-2, -1))
    shifted, q_shifted = regularized_cca_gaussian_mi(
        _phase(fine, phase),
        _phase(shifted_coarse, phase),
        shrinkage,
        singular_value_max,
    )
    return aligned, shifted, aligned - shifted, q_aligned, q_shifted


def score_residual_maps(
    conditional: np.ndarray,
    unconditional: np.ndarray,
    scale_pairs: Sequence[Sequence[int]] = ((1, 2), (2, 3)),
    shift_yx: tuple[int, int] = (37, 53),
    shrinkage: float = 0.05,
    singular_value_max: float = 0.999,
    phase: tuple[int, int] | None = None,
    include_details: bool = True,
) -> dict[str, float]:
    conditional = np.asarray(conditional)
    unconditional = np.asarray(unconditional)
    if conditional.shape != unconditional.shape or conditional.shape[0] != 9:
        raise ValueError("CCSIG innovations must both have shape (9,H,W)")
    output: dict[str, float] = {}
    pair_scores = []
    for pair_values in scale_pairs:
        pair = tuple(map(int, pair_values))
        suffix = f"j{pair[0]}_j{pair[1]}"
        branch_values: dict[str, tuple[float, float, float, np.ndarray, np.ndarray]] = {}
        for branch, maps in (("cond", conditional), ("uncond", unconditional)):
            values = _pair_branch_metrics(
                maps,
                pair,
                shift_yx,
                shrinkage,
                singular_value_max,
                phase,
            )
            branch_values[branch] = values
            if include_details:
                aligned, shifted, difference, q_aligned, q_shifted = values
                output[f"I_{branch}_aligned_{suffix}"] = aligned
                output[f"I_{branch}_shift_{suffix}"] = shifted
                output[f"D_{branch}_{suffix}"] = difference
                for index, value in enumerate(q_aligned, 1):
                    output[f"q_{branch}_aligned_{suffix}_{index}"] = float(value)
                for index, value in enumerate(q_shifted, 1):
                    output[f"q_{branch}_shift_{suffix}_{index}"] = float(value)
        pair_score = branch_values["cond"][2] - branch_values["uncond"][2]
        output[f"T_pair_{suffix}"] = float(pair_score)
        pair_scores.append(pair_score)
    output[SCORE] = float(np.mean(pair_scores))
    return output


def score_metadata(
    metadata: pd.DataFrame,
    cache_root: Path,
    checkpoint_hash: str,
    protocol: Mapping[str, Any],
    include_stability: bool = False,
) -> pd.DataFrame:
    representation = protocol["representation"]
    score = protocol["score"]
    shift = tuple(map(int, representation["relative_shift_yx"]))
    kwargs = {
        "scale_pairs": score["scale_pairs"],
        "shift_yx": shift,
        "shrinkage": float(representation["covariance_shrinkage"]),
        "singular_value_max": float(score["singular_value_max"]),
    }
    rows: list[dict[str, object]] = []
    records = metadata.to_dict("records")
    for index, row in enumerate(records, 1):
        artifact = load_artifact(artifact_path(cache_root, row), row, checkpoint_hash)
        values: dict[str, object] = {
            key: row[key]
            for key in (
                "path",
                "source",
                "role",
                "label",
                "content_sha256",
            )
            if key in row
        }
        if "generator" in row:
            values["generator"] = row["generator"]
        values.update(
            score_residual_maps(
                artifact["conditional"], artifact["unconditional"], **kwargs
            )
        )
        if include_stability:
            for phase in STRIDE_PHASES:
                phase_score = score_residual_maps(
                    artifact["conditional"],
                    artifact["unconditional"],
                    phase=phase,
                    include_details=False,
                    **kwargs,
                )
                values[f"{SCORE}_stride2_y{phase[0]}_x{phase[1]}"] = phase_score[SCORE]
            shifted_conditional = np.roll(artifact["conditional"], shift=shift, axis=(-2, -1))
            shifted_unconditional = np.roll(artifact["unconditional"], shift=shift, axis=(-2, -1))
            translated = score_residual_maps(
                shifted_conditional,
                shifted_unconditional,
                include_details=False,
                **kwargs,
            )[SCORE]
            values[f"{SCORE}_common_translation"] = translated
            values["translation_abs_error"] = abs(float(values[SCORE]) - translated)
        rows.append(values)
        if index % 32 == 0 or index == len(records):
            print(f"  scoring: {index}/{len(records)}", flush=True)
    return pd.DataFrame(rows)


def finite_fraction(frame: pd.DataFrame) -> float:
    numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    if numeric.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(numeric)))


def predictor_nll_gate(
    metadata: pd.DataFrame,
    cache_root: Path,
    checkpoint_hash: str,
    sources: Sequence[str],
) -> tuple[dict[str, object], pd.DataFrame]:
    rows = []
    for row in metadata.to_dict("records"):
        artifact = load_artifact(artifact_path(cache_root, row), row, checkpoint_hash)
        values: dict[str, object] = {
            "path": row["path"],
            "source": row["source"],
            "role": row["role"],
        }
        for index, name in enumerate(SUBBANDS):
            conditional = float(artifact["conditional_nll"][index])
            unconditional = float(artifact["unconditional_nll"][index])
            values[f"conditional_nll_{name}"] = conditional
            values[f"unconditional_nll_{name}"] = unconditional
            values[f"nll_delta_{name}"] = conditional - unconditional
        rows.append(values)
    frame = pd.DataFrame(rows)
    by_source: dict[str, object] = {}
    passed = True
    for source in sources:
        selected = frame.loc[frame["source"].astype(str).eq(source)]
        subbands: dict[str, object] = {}
        for name in SUBBANDS:
            delta = float(np.mean(selected[f"nll_delta_{name}"].to_numpy(np.float64)))
            item = {"mean_conditional_minus_unconditional_nll": delta, "passed": delta < 0.0}
            subbands[name] = item
            passed = passed and bool(item["passed"])
        by_source[source] = subbands
    return {"by_source_and_subband": by_source, "passed": passed}, frame


def source_stratified_bootstrap(
    values: np.ndarray,
    source_values: Sequence[str],
    sources: Sequence[str],
    replicates: int,
    seed: int,
) -> tuple[float, list[float]]:
    array = np.asarray(values, dtype=np.float64)
    labels = np.asarray(source_values, dtype=str)
    groups = {source: np.flatnonzero(labels == source) for source in sources}
    if any(len(indices) == 0 for indices in groups.values()):
        raise ValueError("Source-stratified bootstrap has an empty source")
    point = float(np.mean([np.mean(array[index]) for index in groups.values()]))
    generator = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        draws[replicate] = np.mean(
            [
                np.mean(array[generator.choice(index, size=len(index), replace=True)])
                for index in groups.values()
            ]
        )
    interval = np.quantile(draws, BOOTSTRAP_CI_QUANTILES).tolist()
    return point, [float(value) for value in interval]


def dependence_gate(
    scores: pd.DataFrame,
    sources: Sequence[str],
    scale_pairs: Sequence[Sequence[int]],
    seed: int,
) -> dict[str, object]:
    results: dict[str, object] = {}
    passed = True
    for offset, pair_values in enumerate(scale_pairs):
        pair = tuple(map(int, pair_values))
        name = f"T_pair_j{pair[0]}_j{pair[1]}"
        point, interval = source_stratified_bootstrap(
            scores[name].to_numpy(np.float64),
            scores["source"].astype(str).to_numpy(),
            sources,
            BOOTSTRAP_REPLICATES,
            seed + offset,
        )
        source_means = {
            source: float(
                scores.loc[scores["source"].astype(str).eq(source), name].mean()
            )
            for source in sources
        }
        pair_passed = interval[1] < 0.0 and all(value < 0.0 for value in source_means.values())
        results[name] = {
            "source_macro_mean": point,
            "source_stratified_bootstrap_ci95": interval,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "by_source_mean": source_means,
            "passed": pair_passed,
        }
        passed = passed and pair_passed
    return {"pairs": results, "passed": passed}


def stability_gate(
    scores: pd.DataFrame,
    sources: Sequence[str],
    minimum_spearman: float,
) -> dict[str, object]:
    left = f"{SCORE}_stride2_y{STRIDE_PHASES[0][0]}_x{STRIDE_PHASES[0][1]}"
    right = f"{SCORE}_stride2_y{STRIDE_PHASES[1][0]}_x{STRIDE_PHASES[1][1]}"
    overall = float(spearmanr(scores[left], scores[right]).statistic)
    by_source = {
        source: float(
            spearmanr(
                scores.loc[scores["source"].astype(str).eq(source), left],
                scores.loc[scores["source"].astype(str).eq(source), right],
            ).statistic
        )
        for source in sources
    }
    translation_max = float(scores["translation_abs_error"].max())
    phase_passed = bool(np.isfinite(overall) and overall >= minimum_spearman)
    translation_passed = bool(np.isfinite(translation_max) and translation_max <= 1e-10)
    return {
        "stride": STRIDE,
        "phases": [list(value) for value in STRIDE_PHASES],
        "overall_spearman": overall,
        "by_source_spearman_report_only": by_source,
        "minimum_required": minimum_spearman,
        "phase_passed": phase_passed,
        "translation_max_abs_error": translation_max,
        "translation_tolerance": 1e-10,
        "translation_passed": translation_passed,
        "passed": phase_passed and translation_passed,
    }


def higher_quantile(values: Iterable[float], probability: float) -> float:
    return float(
        np.quantile(np.asarray(list(values), dtype=np.float64), probability, method="higher")
    )


def freeze_threshold(
    scores: pd.DataFrame, sources: Sequence[str], probability: float
) -> tuple[float, dict[str, float]]:
    thresholds = {
        source: higher_quantile(
            scores.loc[scores["source"].astype(str).eq(source), SCORE], probability
        )
        for source in sources
    }
    return float(max(thresholds.values())), thresholds


def heldout_fpr_gate(
    scores: pd.DataFrame,
    threshold: float,
    overall_maximum: float,
    source_maximum: float,
) -> dict[str, object]:
    decision = scores[SCORE].to_numpy(np.float64) > threshold
    overall = float(np.mean(decision))
    by_source = {
        str(source): float(np.mean(group[SCORE].to_numpy(np.float64) > threshold))
        for source, group in scores.groupby("source", sort=True)
    }
    passed = overall <= overall_maximum and all(
        value <= source_maximum for value in by_source.values()
    )
    return {
        "threshold_comparison": ">",
        "overall_fpr": overall,
        "by_source_fpr": by_source,
        "overall_maximum": overall_maximum,
        "each_source_maximum": source_maximum,
        "passed": passed,
    }


def classification_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    labels = frame["label"].astype(str).str.strip().str.casefold()
    if set(labels.unique()) != {"real", "fake"}:
        raise ProtocolViolation(f"Labels must be real/fake, got {sorted(labels.unique())}")
    binary = labels.eq("fake").astype(int).to_numpy()
    values = frame[SCORE].to_numpy(np.float64)
    decision = values > threshold
    return {
        "count": int(len(frame)),
        "auroc": float(roc_auc_score(binary, values)),
        "average_precision": float(average_precision_score(binary, values)),
        "real_fpr": float(np.mean(decision[binary == 0])),
        "fake_tpr": float(np.mean(decision[binary == 1])),
    }


def genimage_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, object]:
    result: dict[str, object] = classification_metrics(frame, threshold)
    real = frame.loc[frame["label"].astype(str).str.casefold().eq("real")]
    fake = frame.loc[frame["label"].astype(str).str.casefold().eq("fake")]
    by_generator: dict[str, float] = {}
    for generator, group in fake.groupby("generator", sort=True):
        pair = pd.concat((real, group), ignore_index=True)
        binary = pair["label"].astype(str).str.casefold().eq("fake").astype(int)
        by_generator[str(generator)] = float(roc_auc_score(binary, pair[SCORE]))
    if len(by_generator) != 6:
        raise ProtocolViolation(f"Expected six GenImage generators, got {len(by_generator)}")
    result.update(
        {
            "by_generator_auroc": by_generator,
            "macro_auroc": float(np.mean(list(by_generator.values()))),
            "minimum_generator_auroc": float(min(by_generator.values())),
        }
    )
    return result


def stable_group_subset(
    frame: pd.DataFrame, group_columns: Sequence[str], limit: int, name: str
) -> pd.DataFrame:
    blocks = []
    for key, group in frame.groupby(list(group_columns), sort=True):
        if len(group) < limit:
            raise ProtocolViolation(f"Only {len(group)} rows for {name} group {key}; need {limit}")
        ordered = group.copy()
        ordered["_path_order_sha256"] = ordered["path"].astype(str).map(sha256_text)
        ordered = ordered.sort_values(["_path_order_sha256", "path"], kind="mergesort")
        block = ordered.iloc[:limit].copy()
        block["selection_order"] = np.arange(limit)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True).drop(columns="_path_order_sha256")


def load_deferred_subset(
    path: Path,
    expected_hash: str,
    dataset: str,
    limit: int,
    workers: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    observed_hash = verify_file(path, expected_hash, f"deferred {dataset}")
    metadata_columns = pd.read_csv(path, nrows=0).columns.tolist()
    required = {"path", "label"}
    if dataset == "genimage":
        required.add("generator")
    missing = required - set(metadata_columns)
    if missing:
        raise ProtocolViolation(f"{dataset} deferred CSV lacks {sorted(missing)}")
    keep = [column for column in ("path", "source", "role", "label", "generator", "content_id") if column in metadata_columns]
    frame = pd.read_csv(path, usecols=keep)
    frame["path"] = frame["path"].astype(str)
    frame["label"] = frame["label"].astype(str).str.strip().str.casefold()
    if set(frame["label"].unique()) != {"real", "fake"}:
        raise ProtocolViolation(f"{dataset} deferred labels changed")
    if frame["path"].map(canonical_path).duplicated().any():
        raise ProtocolViolation(f"{dataset} deferred CSV repeats a normalized path")
    if dataset == "genimage":
        frame["generator"] = frame["generator"].astype(str)
        subset = stable_group_subset(frame, ("label", "generator"), limit, dataset)
        fake_generators = set(subset.loc[subset["label"].eq("fake"), "generator"])
        if len(fake_generators) != 6:
            raise ProtocolViolation("GenImage generator set changed")
        if set(subset.loc[subset["label"].eq("real"), "generator"]) != {"real"}:
            raise ProtocolViolation("GenImage real generator tag changed")
    else:
        subset = stable_group_subset(frame, ("label",), limit, dataset)
        subset["generator"] = dataset
    actual_hashes = hash_paths(subset["path"].tolist(), workers, f"{dataset} subset")
    subset["content_sha256"] = subset["path"].map(actual_hashes)
    if subset["content_sha256"].duplicated().any():
        raise ProtocolViolation(f"{dataset} selected subset contains byte duplicates")
    subset["source"] = dataset
    subset["role"] = "deferred_zero_shot"
    return subset.reset_index(drop=True), {
        "csv_sha256": observed_hash,
        "source_row_count": int(len(frame)),
        "selected_row_count": int(len(subset)),
        "selection": "unsalted SHA256 of literal path string within frozen groups",
    }


def score_dataset(
    metadata: pd.DataFrame,
    name: str,
    predictor: object,
    checkpoint_hash: str,
    cache_root: Path,
    output: Path,
    protocol: Mapping[str, Any],
) -> pd.DataFrame:
    runtime = protocol["runtime"]
    ensure_artifacts(
        metadata,
        predictor,
        checkpoint_hash,
        cache_root,
        output,
        name,
        int(protocol["representation"]["input_resolution"]),
        int(runtime["image_chunk_size"]),
        int(runtime["inference_batch_size"]),
    )
    scored = score_metadata(metadata, cache_root, checkpoint_hash, protocol)
    if finite_fraction(scored) != 1.0:
        raise RuntimeError(f"{name} score table contains non-finite values")
    scored.to_csv(output / f"{name}_scores.csv", index=False)
    return scored


def crpt_e0_nonduplication_audit(
    scored_frames: Mapping[str, pd.DataFrame],
    protocol: Mapping[str, Any],
) -> dict[str, object]:
    """Report overlap-only similarity to CRPT-E0 without affecting CCSIG.

    These historical files are deliberately accessed only after the deferred
    boundary has already opened.  Missing/non-overlapping blocks are explicit
    report-only outcomes, never a reason to alter the CCSIG score or threshold.
    """

    project = Path(str(protocol["parent"]["checkpoint"])).parents[2]
    candidates = {
        "genimage": project
        / "outputs"
        / "crpt_e0_chameleon"
        / "genimage_diagnostic_scores.csv",
        "chameleon_a": project
        / "outputs"
        / "crpt_e0_chameleon"
        / "zero_shot_scores.csv",
        "chameleon_b": project
        / "outputs"
        / "crpt_e0_chameleon"
        / "zero_shot_scores.csv",
    }
    feature_columns = (
        "feature_covariance_anisotropy",
        "feature_effective_rank_deficit",
    )
    output: dict[str, object] = {}
    for name, scored in scored_frames.items():
        path = candidates.get(name)
        if path is None or not path.is_file():
            output[name] = {
                "available": False,
                "reason": "registered historical CRPT-E0 audit file not found",
            }
            continue
        baseline = pd.read_csv(path)
        required = {"path", "label", *feature_columns}
        missing = required - set(baseline)
        if missing:
            output[name] = {
                "available": False,
                "reason": f"CRPT-E0 audit columns missing: {sorted(missing)}",
                "csv_sha256": sha256_file(path),
            }
            continue
        baseline_score = next(
            (column for column in ("T_CRPT_E0", "T_CRPT") if column in baseline),
            None,
        )
        if baseline_score is None:
            output[name] = {
                "available": False,
                "reason": "CRPT-E0 score column not found",
                "csv_sha256": sha256_file(path),
            }
            continue
        left = scored[["path", "label", SCORE]].copy()
        left["_path_key"] = left["path"].astype(str).map(canonical_path)
        right = baseline[["path", "label", baseline_score, *feature_columns]].copy()
        right["_path_key"] = right["path"].astype(str).map(canonical_path)
        if left["_path_key"].duplicated().any() or right["_path_key"].duplicated().any():
            raise ProtocolViolation(f"Duplicate normalized path in {name} CRPT-E0 audit")
        overlap = left.merge(
            right.drop(columns="path"),
            on="_path_key",
            how="inner",
            suffixes=("_ccsig", "_e0"),
            validate="one_to_one",
        )
        if overlap.empty:
            output[name] = {
                "available": True,
                "csv_sha256": sha256_file(path),
                "overlap_count": 0,
                "reason": "no normalized-path overlap",
            }
            continue
        labels = overlap["label_ccsig"].astype(str).str.casefold()
        if not labels.equals(overlap["label_e0"].astype(str).str.casefold()):
            raise ProtocolViolation(f"Label disagreement in {name} CRPT-E0 overlap")
        correlations: dict[str, float | None] = {}
        for feature in feature_columns:
            value = float(spearmanr(overlap[SCORE], overlap[feature]).statistic)
            correlations[feature] = value if np.isfinite(value) else None
        aucs: dict[str, float | None] = {SCORE: None, "CRPT_E0": None}
        if set(labels.unique()) == {"real", "fake"}:
            binary = labels.eq("fake").astype(int)
            aucs[SCORE] = float(roc_auc_score(binary, overlap[SCORE]))
            aucs["CRPT_E0"] = float(roc_auc_score(binary, overlap[baseline_score]))
        repeated = bool(
            aucs[SCORE] is not None
            and aucs["CRPT_E0"] is not None
            and aucs[SCORE] <= aucs["CRPT_E0"]
            and any(
                value is not None and abs(value) > 0.90
                for value in correlations.values()
            )
        )
        output[name] = {
            "available": True,
            "csv_path": str(path),
            "csv_sha256": sha256_file(path),
            "overlap_count": int(len(overlap)),
            "spearman": correlations,
            "paired_overlap_auroc": aucs,
            "repeated_route": repeated,
            "participates_in_score_or_selection": False,
        }
    return output


def write_report(
    path: Path,
    real_metrics: Mapping[str, Any],
    downstream: Mapping[str, Any] | None = None,
) -> None:
    lines = [
        "# CCSIG-v0 frozen pilot",
        "",
        f"Real-only gate: **{'PASS' if real_metrics.get('passed') else 'FAIL'}**.",
    ]
    if "predictor_nll_gate" in real_metrics:
        lines.append(
            f"Predictor each-source/subband NLL gate: `{real_metrics['predictor_nll_gate']['passed']}`."
        )
    if "dependence_gate" in real_metrics:
        lines.append(f"Exact pair-dependence gate: `{real_metrics['dependence_gate']['passed']}`.")
        for name, value in real_metrics["dependence_gate"]["pairs"].items():
            lines.append(
                f"- {name}: macro mean {value['source_macro_mean']:.8f}, "
                f"95% CI {value['source_stratified_bootstrap_ci95']}."
            )
    if "stability_gate" in real_metrics:
        value = real_metrics["stability_gate"]
        lines.append(
            "Stride-phase Spearman / common-translation max error: "
            f"{value['overall_spearman']:.8f} / {value['translation_max_abs_error']:.3e}."
        )
    if "heldout_gate" in real_metrics:
        value = real_metrics["heldout_gate"]
        lines.append(f"Heldout overall FPR: {value['overall_fpr']:.6f}.")
        lines.append(f"Heldout by-source FPR: `{value['by_source_fpr']}`.")
    if downstream is not None:
        lines.extend(["", "## Deferred zero-shot evaluation", ""])
        if "genimage" in downstream:
            value = downstream["genimage"]
            lines.append(
                f"GenImage macro/minimum-generator AUROC: "
                f"{value['macro_auroc']:.6f} / {value['minimum_generator_auroc']:.6f}."
            )
        for name in ("chameleon_a", "chameleon_b"):
            if name in downstream:
                lines.append(f"{name} AUROC: {downstream[name]['auroc']:.6f}.")
        if "chameleon_combined" in downstream:
            lines.append(
                f"Chameleon combined AUROC: {downstream['chameleon_combined']['auroc']:.6f}."
            )
        if "promotion" in downstream:
            lines.append(f"Candidate promotion: `{downstream['promotion']['candidate_passed']}`.")
            lines.append(f"Competitive target: `{downstream['promotion']['competitive_passed']}`.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen CCSIG-v0")
    parser.add_argument(
        "--protocol", type=Path, default=Path("realonly_ccsig_v0_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_ccsig_v0")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--hash-workers", type=int, default=8)
    parser.add_argument("--real-only", action="store_true")
    return parser.parse_args()


def _role(metadata: pd.DataFrame, value: str) -> pd.DataFrame:
    return metadata.loc[metadata["role"].astype(str).eq(value)].reset_index(drop=True)


def _check_minimum_per_source(
    metadata: pd.DataFrame, sources: Sequence[str], minimum: int, name: str
) -> None:
    for source in sources:
        count = int(metadata["source"].astype(str).eq(source).sum())
        if count < minimum:
            raise ProtocolViolation(f"{name} has {count} rows for {source}; need {minimum}")


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    clear_stale_result_files(output)
    protocol = read_protocol(protocol_path)
    real_parent_hashes = verify_real_only_parents(protocol)
    parent_hashes, parent_audit = load_parent_content_hashes(
        Path(str(protocol["parent"]["split_manifest"])), args.hash_workers
    )
    manifest, manifest_audit = prepare_real_manifest(
        protocol, parent_hashes, args.hash_workers
    )
    manifest.to_csv(output / "real_manifest.csv", index=False)
    manifest_audit["parent_full_split"] = parent_audit
    manifest_audit["output_manifest_sha256"] = sha256_file(output / "real_manifest.csv")
    write_json(output / "manifest_audit.json", manifest_audit)

    real = protocol["real_reference"]
    gates = protocol["real_only_gates"]
    sources = tuple(map(str, real["sources"]))
    operator = _role(manifest, str(real["operator_fit_role"]))
    threshold_meta = _role(manifest, str(real["threshold_role"]))
    heldout_internal = _role(manifest, str(real["heldout_role"]))
    heldout_external = _role(manifest, str(real["external_real_role"]))
    heldout_meta = pd.concat((heldout_internal, heldout_external), ignore_index=True)
    _check_minimum_per_source(
        operator, sources, int(gates["operator_fit_min_images_per_source"]), "operator fit"
    )
    _check_minimum_per_source(
        threshold_meta,
        sources,
        int(gates["threshold_min_images_per_source"]),
        "threshold calibration",
    )
    _check_minimum_per_source(
        heldout_internal,
        sources,
        int(gates["heldout_min_images_per_source"]),
        "heldout gate",
    )
    if heldout_external.empty:
        raise ProtocolViolation("External heldout gate is empty")

    device = resolve_device(args.device)
    checkpoint = Path(str(protocol["parent"]["checkpoint"]))
    cache_identity = configure_cache_identity(protocol_path, checkpoint)
    predictor = load_v4_predictor(checkpoint, device)
    runtime = protocol["runtime"]
    cache_root = output / "cache"
    extraction: dict[str, object] = {}
    extraction["operator_fit"] = ensure_artifacts(
        operator,
        predictor,
        real_parent_hashes["checkpoint"],
        cache_root,
        output,
        "operator_fit",
        int(protocol["representation"]["input_resolution"]),
        int(runtime["image_chunk_size"]),
        int(runtime["inference_batch_size"]),
    )
    nll_gate, nll_rows = predictor_nll_gate(
        operator, cache_root, real_parent_hashes["checkpoint"], sources
    )
    nll_rows.to_csv(output / "operator_fit_nll.csv", index=False)
    operator_scores = score_metadata(
        operator,
        cache_root,
        real_parent_hashes["checkpoint"],
        protocol,
        include_stability=True,
    )
    operator_scores.to_csv(output / "operator_fit_scores.csv", index=False)
    operator_finite = finite_fraction(operator_scores)
    dependence = dependence_gate(
        operator_scores,
        sources,
        protocol["score"]["scale_pairs"],
        int(runtime["seed"]),
    )
    stability = stability_gate(
        operator_scores,
        sources,
        float(gates["two_stride_phase_spearman_min"]),
    )
    real_metrics: dict[str, Any] = {
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__)),
        "real_parent_sha256": real_parent_hashes,
        "device": device,
        "environment": environment_audit(),
        "residual_cache_identity": cache_identity,
        "manifest_audit": manifest_audit,
        "extraction": extraction,
        "cca_definition": {
            "precision": "float64",
            "sample_covariance_denominator": "N-1",
            "marginal_regularization": "(1-alpha)S + alpha*trace(S)/3*I",
            "cross_covariance_regularization": "none",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_ci_quantiles": list(BOOTSTRAP_CI_QUANTILES),
        },
        "predictor_nll_gate": nll_gate,
        "finite_gate": {
            "fraction": operator_finite,
            "required": float(gates["finite_fraction_required"]),
            "passed": operator_finite == float(gates["finite_fraction_required"]),
        },
        "dependence_gate": dependence,
        "stability_gate": stability,
        "passed": False,
    }
    operator_passed = bool(
        nll_gate["passed"]
        and real_metrics["finite_gate"]["passed"]
        and dependence["passed"]
        and stability["passed"]
    )
    if not operator_passed:
        write_json(output / "real_only_metrics.json", real_metrics)
        write_report(output / "report.md", real_metrics)
        raise RuntimeError("CCSIG operator real-only gate failed; deferred access is forbidden")

    extraction["threshold_calibration"] = ensure_artifacts(
        threshold_meta,
        predictor,
        real_parent_hashes["checkpoint"],
        cache_root,
        output,
        "threshold_calibration",
        int(protocol["representation"]["input_resolution"]),
        int(runtime["image_chunk_size"]),
        int(runtime["inference_batch_size"]),
    )
    threshold_scores = score_metadata(
        threshold_meta, cache_root, real_parent_hashes["checkpoint"], protocol
    )
    threshold_scores.to_csv(output / "threshold_calibration_scores.csv", index=False)
    threshold_finite = finite_fraction(threshold_scores)
    threshold, source_thresholds = freeze_threshold(
        threshold_scores, sources, float(protocol["score"]["real_quantile"])
    )

    extraction["heldout"] = ensure_artifacts(
        heldout_meta,
        predictor,
        real_parent_hashes["checkpoint"],
        cache_root,
        output,
        "heldout",
        int(protocol["representation"]["input_resolution"]),
        int(runtime["image_chunk_size"]),
        int(runtime["inference_batch_size"]),
    )
    heldout_scores = score_metadata(
        heldout_meta, cache_root, real_parent_hashes["checkpoint"], protocol
    )
    heldout_scores.to_csv(output / "heldout_scores.csv", index=False)
    heldout_finite = finite_fraction(heldout_scores)
    final_gate = heldout_fpr_gate(
        heldout_scores,
        threshold,
        float(gates["heldout_overall_fpr_max"]),
        float(gates["heldout_each_source_fpr_max"]),
    )
    all_finite = (
        operator_finite == 1.0 and threshold_finite == 1.0 and heldout_finite == 1.0
    )
    real_metrics.update(
        {
            "extraction": extraction,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "threshold_finite_fraction": threshold_finite,
            "heldout_finite_fraction": heldout_finite,
            "heldout_gate": final_gate,
            "passed": bool(all_finite and final_gate["passed"]),
        }
    )
    write_json(output / "real_only_metrics.json", real_metrics)
    write_report(output / "report.md", real_metrics)
    if not real_metrics["passed"]:
        raise RuntimeError("CCSIG heldout real-only gate failed; deferred access is forbidden")
    if args.real_only:
        return

    # Information boundary: this is the first deferred file access in the run.
    deferred = protocol["deferred_tests"]
    downstream: dict[str, Any] = {"strict_zero_shot": True, "selection_audit": {}}
    gen_meta, gen_audit = load_deferred_subset(
        Path(str(deferred["genimage_features"])),
        str(deferred["genimage_features_sha256"]),
        "genimage",
        int(deferred["genimage_per_group_limit"]),
        args.hash_workers,
    )
    if set(gen_meta["content_sha256"]) & set(manifest["content_sha256"]):
        raise ProtocolViolation("GenImage subset overlaps selected CCSIG real content")
    if set(gen_meta["content_sha256"]) & parent_hashes:
        raise ProtocolViolation("GenImage subset overlaps V4 predictor-split content")
    deferred_content_seen = set(gen_meta["content_sha256"])
    downstream["selection_audit"]["genimage"] = gen_audit
    gen_scores = score_dataset(
        gen_meta,
        "genimage",
        predictor,
        real_parent_hashes["checkpoint"],
        output / "cache_downstream",
        output,
        protocol,
    )
    gen_result = genimage_metrics(gen_scores, threshold)
    downstream["genimage"] = gen_result
    downstream["nonduplication_audit"] = crpt_e0_nonduplication_audit(
        {"genimage": gen_scores}, protocol
    )
    downstream["stop_after_genimage"] = bool(gen_result["macro_auroc"] < 0.65)
    write_json(output / "metrics.json", downstream)
    write_report(output / "report.md", real_metrics, downstream)
    if downstream["stop_after_genimage"]:
        raise RuntimeError("CCSIG GenImage macro AUROC is below 0.65; branch stopped")

    chameleon_frames: dict[str, pd.DataFrame] = {}
    for name, path_key, hash_key in (
        ("chameleon_a", "chameleon_a_scores", "chameleon_a_scores_sha256"),
        ("chameleon_b", "chameleon_b_scores", "chameleon_b_scores_sha256"),
    ):
        metadata, audit = load_deferred_subset(
            Path(str(deferred[path_key])),
            str(deferred[hash_key]),
            name,
            int(deferred["chameleon_per_label_limit"]),
            args.hash_workers,
        )
        if set(metadata["content_sha256"]) & set(manifest["content_sha256"]):
            raise ProtocolViolation(f"{name} overlaps selected CCSIG real content")
        if set(metadata["content_sha256"]) & parent_hashes:
            raise ProtocolViolation(f"{name} overlaps V4 predictor-split content")
        cross_dataset_overlap = set(metadata["content_sha256"]) & deferred_content_seen
        if cross_dataset_overlap:
            raise ProtocolViolation(f"{name} overlaps an earlier deferred block by content")
        deferred_content_seen.update(metadata["content_sha256"])
        downstream["selection_audit"][name] = audit
        chameleon_frames[name] = score_dataset(
            metadata,
            name,
            predictor,
            real_parent_hashes["checkpoint"],
            output / "cache_downstream",
            output,
            protocol,
        )
        downstream[name] = classification_metrics(chameleon_frames[name], threshold)

    overlap = set(chameleon_frames["chameleon_a"]["content_sha256"]) & set(
        chameleon_frames["chameleon_b"]["content_sha256"]
    )
    if overlap:
        raise ProtocolViolation("Chameleon A and B selected subsets overlap by content")
    combined = pd.concat(
        (chameleon_frames["chameleon_a"], chameleon_frames["chameleon_b"]),
        ignore_index=True,
    )
    downstream["chameleon_combined"] = classification_metrics(combined, threshold)
    downstream["nonduplication_audit"] = crpt_e0_nonduplication_audit(
        {"genimage": gen_scores, **chameleon_frames}, protocol
    )
    targets = protocol["promotion_targets"]
    candidate_checks = {
        "genimage_macro": gen_result["macro_auroc"]
        >= float(targets["candidate_genimage_macro_auroc_min"]),
        "genimage_minimum_generator": gen_result["minimum_generator_auroc"]
        >= float(targets["candidate_genimage_min_generator_auroc_min"]),
        "chameleon_a": downstream["chameleon_a"]["auroc"]
        >= float(targets["candidate_chameleon_each_block_auroc_min"]),
        "chameleon_b": downstream["chameleon_b"]["auroc"]
        >= float(targets["candidate_chameleon_each_block_auroc_min"]),
    }
    competitive_checks = {
        "genimage_macro": gen_result["macro_auroc"]
        >= float(targets["competitive_target_genimage_macro_auroc"]),
        "chameleon_combined": downstream["chameleon_combined"]["auroc"]
        >= float(targets["competitive_target_chameleon_combined_auroc"]),
    }
    downstream["stop_after_chameleon"] = bool(
        downstream["chameleon_a"]["auroc"] <= 0.5
        or downstream["chameleon_b"]["auroc"] <= 0.5
    )
    downstream["promotion"] = {
        "candidate_checks": candidate_checks,
        "candidate_passed": all(candidate_checks.values()),
        "competitive_checks": competitive_checks,
        "competitive_passed": all(competitive_checks.values()),
    }
    write_json(output / "metrics.json", downstream)
    write_report(output / "report.md", real_metrics, downstream)
    if downstream["stop_after_chameleon"]:
        raise RuntimeError("At least one Chameleon block is at or below chance; branch stopped")


if __name__ == "__main__":
    main()
