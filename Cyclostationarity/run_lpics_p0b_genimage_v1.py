"""One-shot, score-blind LPICS P0b evaluation on the frozen GenImage cohort.

The executable has a deliberately narrow surface.  It first verifies a
real-only evaluation-freeze sidecar and every registered dependency, then
reads one fixed GenImage manifest.  It never fits, calibrates, flips, or
selects any component from GenImage.  Native preprocessing is the sole
Go/No-Go endpoint; common JPEG Q75 is a preregistered sensitivity diagnostic.
Chameleon is not an input to this executable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import __version__ as PILLOW_VERSION

import run_realonly_lpics_p0 as p0
from cyclo_pilot import codec_match, csd
from cyclo_pilot.conditional_tail_scan import (
    load_full_map_predictor_checkpoint,
    predict_signed_residual_maps,
)
from cyclo_pilot.lpics_contrast import binary_auc


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "lpics_p0b_genimage_v1_protocol.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "lpics_p0b_genimage_v1_eval"
EXPECTED_PROTOCOL_SHA256 = (
    "daefbfd580efa244201bea9b35544f62fa2e9ba7bb420bcc408d8767c58c0a14"
)
CACHE_SCHEMA = "lpics-p0b-genimage-descriptor-v1"
EXPECTED_COLUMNS = (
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
FAKE_GENERATORS = ("adm", "glide", "midjourney", "sdv5", "vqdm", "wukong")
VIEWS = ("native", "q75")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: object) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _forbid_chameleon(value: str | Path, *, name: str) -> None:
    if "chameleon" in str(value).casefold():
        raise RuntimeError(f"hard deny: {name} reached the forbidden target domain")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_atomic(path: Path, value: object) -> None:
    payload = json.dumps(
        value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, payload)


def write_frame_atomic(path: Path, frame: pd.DataFrame) -> None:
    payload = frame.to_csv(None, index=False, lineterminator="\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def verify_registered_file(node: Mapping[str, object], *, name: str) -> Path:
    path = resolve_project_path(str(node["path"]))
    _forbid_chameleon(path, name=name)
    expected = str(node["sha256"]).casefold()
    observed = sha256_file(path)
    if observed.casefold() != expected:
        raise RuntimeError(
            f"{name} SHA256 mismatch: expected {expected}, observed {observed}"
        )
    return path


def _validate_protocol_structure(protocol: Mapping[str, object]) -> None:
    if not bool(protocol.get("locked")):
        raise RuntimeError("GenImage protocol is not locked")
    if protocol.get("short_name") != "lpics_p0b_genimage_v1":
        raise RuntimeError("unexpected GenImage protocol identity")
    access = protocol["access_boundary"]
    if access["chameleon"] != "forbidden" or access["dda_coco"] != "disabled":
        raise RuntimeError("external-domain access boundary changed")
    if bool(access["genimage_fit_or_calibration_allowed"]):
        raise RuntimeError("GenImage fitting or calibration became enabled")
    views = protocol["views"]
    if views["primary"] != "native" or views["diagnostic"] != "q75":
        raise RuntimeError("primary/diagnostic preprocessing changed")
    if bool(views["diagnostic_participates_in_go_no_go"]):
        raise RuntimeError("Q75 diagnostic cannot select the decision")
    score = protocol["score"]
    if score["orientation"] != "fixed_signed_higher_is_fake":
        raise RuntimeError("score orientation changed")
    if bool(score["sign_flip_allowed"]) or bool(score["absolute_value_allowed"]):
        raise RuntimeError("post-hoc score reorientation became enabled")
    if score["positive_comparison"] != "score > threshold":
        raise RuntimeError("threshold comparison changed")
    success = protocol["success_rule"]
    if float(success["macro_auc_strictly_greater_than"]) != 0.7527:
        raise RuntimeError("macro-AUROC success boundary changed")
    if float(success["minimum_generator_auc_at_least"]) != 0.60:
        raise RuntimeError("minimum-generator success boundary changed")
    if success["all_required"] is not True:
        raise RuntimeError("success rule no longer requires both endpoints")
    cohort = protocol["cohort"]
    if int(cohort["rows"]) != 896:
        raise RuntimeError("cohort size changed")
    if list(cohort["columns"]) != list(EXPECTED_COLUMNS):
        raise RuntimeError("cohort schema changed")
    if cohort["fake_generator_order"] != list(FAKE_GENERATORS):
        raise RuntimeError("generator order changed")
    if int(protocol["operator"]["descriptor_stride"]) != 1:
        raise RuntimeError("descriptor stride changed")
    if int(protocol["operator"]["input_resolution"]) != 256:
        raise RuntimeError("input resolution changed")


def load_protocol(path: Path) -> tuple[dict[str, object], str]:
    _forbid_chameleon(path, name="protocol path")
    observed_sha = sha256_file(path)
    if EXPECTED_PROTOCOL_SHA256 == "__TO_BE_FROZEN__":
        raise RuntimeError("evaluation runner has not been bound to a frozen protocol")
    if observed_sha != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(
            "evaluation protocol SHA256 mismatch: "
            f"expected {EXPECTED_PROTOCOL_SHA256}, observed {observed_sha}"
        )
    protocol = json.loads(path.read_text(encoding="utf-8"))
    _validate_protocol_structure(protocol)
    return protocol, observed_sha


def verify_real_only_freeze(protocol: Mapping[str, object]) -> dict[str, object]:
    parents = protocol["parents"]
    freeze_path = verify_registered_file(
        parents["p0b_evaluation_freeze"], name="P0b evaluation freeze"
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not bool(freeze.get("passed")):
        raise RuntimeError("P0b evaluation freeze did not pass")
    if int(freeze.get("dataset_content_access_count", -1)) != 0:
        raise RuntimeError("P0b freeze accessed dataset content")
    formal_gate = freeze.get("formal_metrics_gate", {})
    if not bool(formal_gate.get("external_or_generator_access_count_zero")):
        raise RuntimeError("P0b freeze crossed the real-only boundary")
    if not bool(freeze.get("aggregate_numerical_gate", {}).get("passed")):
        raise RuntimeError("five-role P0b numerical gate did not pass")

    metrics_path = verify_registered_file(
        parents["p0b_real_metrics"], name="P0b real metrics"
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not bool(metrics.get("passed")) or not bool(
        metrics.get("later_evaluation_unlock_allowed")
    ):
        raise RuntimeError("P0b real-only evaluation is not unlocked")
    if int(metrics.get("external_or_generator_access_count", -1)) != 0:
        raise RuntimeError("P0b metrics report external/generator access")
    threshold = float(metrics["heldout_real_gate"]["fixed_threshold"])
    if threshold != float(protocol["score"]["fixed_threshold"]):
        raise RuntimeError("fixed threshold drifted from real-only metrics")

    verified: dict[str, str] = {
        "p0b_evaluation_freeze": sha256_file(freeze_path),
        "p0b_real_metrics": sha256_file(metrics_path),
    }
    for key, node in parents.items():
        if key in {"p0b_evaluation_freeze", "p0b_real_metrics"}:
            continue
        if isinstance(node, Mapping) and "path" in node and "sha256" in node:
            artifact_path = verify_registered_file(node, name=key)
            verified[key] = sha256_file(artifact_path)
    return {
        "passed": True,
        "fixed_threshold": threshold,
        "verified_sha256": dict(sorted(verified.items())),
    }


def _manifest_rows_for_semantic_hash(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for raw in frame.to_dict("records"):
        rows.append(
            {
                "row_index": int(raw["row_index"]),
                "path": str(raw["path"]),
                "label": str(raw["label"]),
                "generator": str(raw["generator"]),
                "content_sha256": str(raw["content_sha256"]),
                "file_size_bytes": int(raw["file_size_bytes"]),
                "source_format": str(raw["source_format"]),
                "suffix": str(raw["suffix"]),
                "oriented_width": int(raw["oriented_width"]),
                "oriented_height": int(raw["oriented_height"]),
            }
        )
    return rows


def ordered_content_fingerprint(frame: pd.DataFrame) -> str:
    lines = [
        f"{str(row.path).lower()}\t{row.label}\t{row.generator}\t{row.content_sha256}"
        for row in frame.itertuples(index=False)
    ]
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def _path_is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def load_and_verify_manifest(
    protocol: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, object]]:
    node = protocol["parents"]["genimage_manifest"]
    manifest_path = verify_registered_file(node, name="GenImage manifest")
    frame = pd.read_csv(
        manifest_path,
        dtype={
            "path": "string",
            "label": "string",
            "generator": "string",
            "content_sha256": "string",
            "source_format": "string",
            "suffix": "string",
        },
        keep_default_na=False,
    )
    if list(frame.columns) != list(EXPECTED_COLUMNS):
        raise RuntimeError("GenImage manifest columns or order changed")
    if len(frame) != 896 or frame.isna().any().any():
        raise RuntimeError("GenImage manifest row count/NA invariant failed")
    if frame["row_index"].astype(int).tolist() != list(range(896)):
        raise RuntimeError("GenImage manifest order changed")

    rows = _manifest_rows_for_semantic_hash(frame)
    semantic = canonical_json_sha256(rows)
    cohort = protocol["cohort"]
    if semantic != str(cohort["manifest_semantic_sha256"]):
        raise RuntimeError("GenImage semantic manifest fingerprint changed")
    ordered = ordered_content_fingerprint(frame)
    if ordered != str(cohort["ordered_content_fingerprint"]):
        raise RuntimeError("GenImage ordered content fingerprint changed")

    labels = frame["label"].astype(str)
    generators = frame["generator"].astype(str)
    if int(labels.eq("real").sum()) != 128 or int(labels.eq("fake").sum()) != 768:
        raise RuntimeError("GenImage label counts changed")
    if not generators.loc[labels.eq("real")].eq("real").all():
        raise RuntimeError("GenImage real generator identity changed")
    fake_counts = (
        frame.loc[labels.eq("fake")].groupby("generator", sort=True).size().to_dict()
    )
    if fake_counts != {name: 128 for name in FAKE_GENERATORS}:
        raise RuntimeError(f"GenImage fake generator counts changed: {fake_counts}")
    if frame["path"].astype(str).duplicated().any() or frame[
        "content_sha256"
    ].astype(str).str.casefold().duplicated().any():
        raise RuntimeError("GenImage manifest contains duplicate path/content")

    # The registered content identifiers are sufficient to establish the
    # no-overlap gate.  Do this before opening any target image bytes.
    crosswalk_node = protocol["parents"]["p0b_real_crosswalk"]
    crosswalk_path = verify_registered_file(crosswalk_node, name="P0b real crosswalk")
    crosswalk = pd.read_csv(
        crosswalk_path, usecols=["content_sha256"], dtype="string", keep_default_na=False
    )
    training_content = set(crosswalk["content_sha256"].astype(str).str.casefold())
    evaluation_content = set(frame["content_sha256"].astype(str).str.casefold())
    overlap = training_content & evaluation_content
    if overlap:
        raise RuntimeError("GenImage cohort overlaps registered P0b real content")

    allowed_root = resolve_project_path(str(cohort["allowed_image_root"]))
    _forbid_chameleon(allowed_root, name="allowed image root")
    for row in rows:
        path = Path(str(row["path"]))
        _forbid_chameleon(path, name="GenImage row path")
        if not path.is_absolute() or not _path_is_under(path, allowed_root):
            raise RuntimeError(f"image escaped frozen GenImage root: {path}")
        if not path.is_file():
            raise RuntimeError(f"registered image is missing: {path}")
        if path.stat().st_size != int(row["file_size_bytes"]):
            raise RuntimeError(f"registered image size changed: {path}")
        if sha256_file(path) != str(row["content_sha256"]).casefold():
            raise RuntimeError(f"registered image content changed: {path}")

    return frame, {
        "rows": 896,
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_semantic_sha256": semantic,
        "ordered_content_fingerprint": ordered,
        "training_content_overlap_count": 0,
        "all_files_rehashed_before_inference": True,
        "feature_columns_available_to_runner": False,
    }


@dataclass(frozen=True)
class FrozenNODC:
    center: np.ndarray
    whitening_matrix: np.ndarray
    nuisance_basis: np.ndarray
    common_direction: np.ndarray

    def score(self, descriptors: np.ndarray) -> np.ndarray:
        values = np.asarray(descriptors, dtype=np.float64)
        if values.shape[-1] != 90 or not np.all(np.isfinite(values)):
            raise ValueError("NODC descriptors must be finite 90D rows")
        white = (values - self.center) @ self.whitening_matrix
        projected = white - (white @ self.nuisance_basis.T) @ self.nuisance_basis
        return projected @ self.common_direction


def load_frozen_model(protocol: Mapping[str, object]) -> FrozenNODC:
    model_path = verify_registered_file(
        protocol["parents"]["p0b_model"], name="P0b NODC model"
    )
    with np.load(model_path, allow_pickle=False) as archive:
        required = {
            "protocol_sha256",
            "parent_protocol_sha256",
            "whitener_center",
            "whitening_matrix",
            "nuisance_basis",
            "common_direction",
            "nuisance_rank",
        }
        if not required.issubset(archive.files):
            raise RuntimeError("P0b model archive is incomplete")
        if str(np.asarray(archive["protocol_sha256"]).item()) != str(
            protocol["parents"]["p0b_protocol"]["sha256"]
        ):
            raise RuntimeError("model P0b protocol binding changed")
        if str(np.asarray(archive["parent_protocol_sha256"]).item()) != str(
            protocol["parents"]["p0_protocol"]["sha256"]
        ):
            raise RuntimeError("model P0 protocol binding changed")
        center = np.asarray(archive["whitener_center"], dtype=np.float64)
        whitening = np.asarray(archive["whitening_matrix"], dtype=np.float64)
        basis = np.asarray(archive["nuisance_basis"], dtype=np.float64)
        direction = np.asarray(archive["common_direction"], dtype=np.float64)
        rank = int(np.asarray(archive["nuisance_rank"]).item())
    if center.shape != (90,) or whitening.shape != (90, 90):
        raise RuntimeError("P0b whitener shape changed")
    if basis.shape != (rank, 90) or rank != 5 or direction.shape != (90,):
        raise RuntimeError("P0b nuisance/direction shape changed")
    if not all(np.all(np.isfinite(value)) for value in (center, whitening, basis, direction)):
        raise RuntimeError("P0b model contains non-finite arrays")
    if not np.allclose(basis @ basis.T, np.eye(rank), atol=1e-10, rtol=0.0):
        raise RuntimeError("P0b nuisance basis is not orthonormal")
    if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-10, rtol=0.0):
        raise RuntimeError("P0b common direction is not unit norm")
    if float(np.max(np.abs(basis @ direction))) > 1e-10:
        raise RuntimeError("P0b direction is not nuisance-orthogonal")
    return FrozenNODC(center, whitening, basis, direction)


def verify_implementation_hashes(
    protocol: Mapping[str, object],
) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = resolve_project_path(relative)
        _forbid_chameleon(path, name="implementation dependency")
        digest = sha256_file(path)
        if digest != str(expected):
            raise RuntimeError(
                f"implementation SHA256 changed for {relative}: {digest}"
            )
        observed[str(relative)] = digest
    return dict(sorted(observed.items()))


def descriptor_cache_identity(
    row: Mapping[str, object],
    *,
    view: str,
    protocol: Mapping[str, object],
    protocol_sha256: str,
    runner_sha256: str,
    implementation_sha256: Mapping[str, str],
    runtime: Mapping[str, str],
) -> dict[str, object]:
    if view not in VIEWS:
        raise ValueError("descriptor view must be native or q75")
    return {
        "schema": CACHE_SCHEMA,
        "content_sha256": str(row["content_sha256"]).casefold(),
        "file_size_bytes": int(row["file_size_bytes"]),
        "view": view,
        "protocol_sha256": protocol_sha256,
        "runner_sha256": str(runner_sha256),
        "manifest_semantic_sha256": protocol["cohort"]["manifest_semantic_sha256"],
        "p0b_evaluation_freeze_sha256": protocol["parents"][
            "p0b_evaluation_freeze"
        ]["sha256"],
        "predictor_checkpoint_sha256": protocol["parents"][
            "predictor_checkpoint"
        ]["sha256"],
        "p0_protocol_sha256": protocol["parents"]["p0_protocol"]["sha256"],
        "p0b_model_sha256": protocol["parents"]["p0b_model"]["sha256"],
        "operator": protocol["operator"],
        "view_config": protocol["views"][view],
        "implementation_sha256": dict(sorted(implementation_sha256.items())),
        "runtime": dict(sorted(runtime.items())),
    }


def descriptor_cache_path(cache_root: Path, identity: Mapping[str, object]) -> Path:
    fingerprint = canonical_json_sha256(identity)
    return (
        cache_root
        / str(identity["view"])
        / fingerprint[:2]
        / f"{identity['content_sha256']}_{fingerprint}.npz"
    )


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(canonical_json_bytes(list(array.shape)))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _artifact_fingerprint(
    identity: Mapping[str, object],
    descriptor: np.ndarray,
    invalid: np.ndarray,
    total: np.ndarray,
) -> str:
    return canonical_json_sha256(
        {
            "identity_sha256": canonical_json_sha256(identity),
            "descriptor_sha256": _array_sha256(descriptor),
            "invalid_sha256": _array_sha256(invalid),
            "total_sha256": _array_sha256(total),
        }
    )


def _validate_artifact(
    identity: Mapping[str, object],
    observed_identity: Mapping[str, object],
    descriptor: np.ndarray,
    invalid: np.ndarray,
    total: np.ndarray,
    fingerprint: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if canonical_json_sha256(identity) != canonical_json_sha256(observed_identity):
        raise RuntimeError("descriptor cache identity mismatch")
    descriptor = np.asarray(descriptor, dtype=np.float64)
    invalid = np.asarray(invalid, dtype=np.int64)
    total = np.asarray(total, dtype=np.int64)
    if descriptor.shape != (90,) or invalid.shape != (9,) or total.shape != (9,):
        raise RuntimeError("descriptor cache payload shape changed")
    if not np.all(np.isfinite(descriptor)):
        raise RuntimeError("descriptor cache has non-finite features")
    if np.any(invalid < 0) or np.any(total <= 0) or np.any(invalid > total):
        raise RuntimeError("descriptor cache invalid counts are inconsistent")
    if fingerprint != _artifact_fingerprint(identity, descriptor, invalid, total):
        raise RuntimeError("descriptor cache payload fingerprint mismatch")
    return descriptor, invalid, total


def load_descriptor_cache(
    path: Path, identity: Mapping[str, object]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "identity_json",
            "identity_sha256",
            "descriptor",
            "invalid_by_band",
            "total_by_band",
            "artifact_fingerprint",
        }
        if not required.issubset(archive.files):
            raise RuntimeError("descriptor cache is incomplete")
        observed_identity = json.loads(str(np.asarray(archive["identity_json"]).item()))
        if str(np.asarray(archive["identity_sha256"]).item()) != canonical_json_sha256(
            observed_identity
        ):
            raise RuntimeError("descriptor cache identity fingerprint mismatch")
        return _validate_artifact(
            identity,
            observed_identity,
            archive["descriptor"],
            archive["invalid_by_band"],
            archive["total_by_band"],
            str(np.asarray(archive["artifact_fingerprint"]).item()),
        )


def save_descriptor_cache_atomic(
    path: Path,
    identity: Mapping[str, object],
    descriptor: np.ndarray,
    invalid: np.ndarray,
    total: np.ndarray,
) -> None:
    descriptor, invalid, total = _validate_artifact(
        identity,
        identity,
        descriptor,
        invalid,
        total,
        _artifact_fingerprint(identity, descriptor, invalid, total),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            identity_json=np.asarray(canonical_json_bytes(identity).decode("utf-8")),
            identity_sha256=np.asarray(canonical_json_sha256(identity)),
            descriptor=descriptor,
            invalid_by_band=invalid,
            total_by_band=total,
            artifact_fingerprint=np.asarray(
                _artifact_fingerprint(identity, descriptor, invalid, total)
            ),
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _extract_descriptor(
    path: Path,
    *,
    view: str,
    predictor: object,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if view == "native":
        luma = csd.load_luma_center_crop(
            path, resolution=int(protocol["operator"]["input_resolution"])
        )
    elif view == "q75":
        q75 = protocol["views"]["q75"]
        luma = codec_match.common_jpeg_luma(
            path,
            int(protocol["operator"]["input_resolution"]),
            int(q75["quality"]),
            int(q75["subsampling"]),
        )
    else:
        raise ValueError("unknown preprocessing view")
    sample = predict_signed_residual_maps(luma, predictor)
    residual = np.asarray(sample.residual_maps, dtype=np.float64)
    if residual.shape != (9, 192, 192) or not np.all(np.isfinite(residual)):
        raise RuntimeError("frozen predictor residual shape/value changed")
    field = p0.original_field(
        residual,
        p0_protocol,
        stride=int(protocol["operator"]["descriptor_stride"]),
    )
    descriptor = np.asarray(p0.descriptor(field, p0_protocol).shape, dtype=np.float64)
    invalid, total = p0.field_invalid_counts(field)
    if descriptor.shape != (90,):
        raise RuntimeError("LPICS descriptor dimension changed")
    return descriptor, invalid, total


def collect_descriptors(
    frame: pd.DataFrame,
    *,
    view: str,
    cache_root: Path,
    predictor: object,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
    protocol_sha256: str,
    runner_sha256: str,
    implementation_sha256: Mapping[str, str],
    runtime: Mapping[str, str],
) -> tuple[np.ndarray, dict[str, object]]:
    descriptors: list[np.ndarray] = []
    invalid_rows: list[np.ndarray] = []
    total_rows: list[np.ndarray] = []
    hits = 0
    started = time.perf_counter()
    records = _manifest_rows_for_semantic_hash(frame)
    for index, row in enumerate(records, 1):
        identity = descriptor_cache_identity(
            row,
            view=view,
            protocol=protocol,
            protocol_sha256=protocol_sha256,
            runner_sha256=runner_sha256,
            implementation_sha256=implementation_sha256,
            runtime=runtime,
        )
        cache_path = descriptor_cache_path(cache_root, identity)
        if cache_path.exists():
            try:
                descriptor, invalid, total = load_descriptor_cache(cache_path, identity)
                hits += 1
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
                descriptor, invalid, total = _extract_descriptor(
                    Path(str(row["path"])),
                    view=view,
                    predictor=predictor,
                    p0_protocol=p0_protocol,
                    protocol=protocol,
                )
                save_descriptor_cache_atomic(
                    cache_path, identity, descriptor, invalid, total
                )
        else:
            descriptor, invalid, total = _extract_descriptor(
                Path(str(row["path"])),
                view=view,
                predictor=predictor,
                p0_protocol=p0_protocol,
                protocol=protocol,
            )
            save_descriptor_cache_atomic(cache_path, identity, descriptor, invalid, total)
        descriptors.append(descriptor)
        invalid_rows.append(invalid)
        total_rows.append(total)
        if index % 16 == 0 or index == len(records):
            print(f"  {view}: {index}/{len(records)} (cache hits {hits})", flush=True)

    invalid = np.stack(invalid_rows)
    total = np.stack(total_rows)
    by_band_invalid = invalid.sum(axis=0)
    by_band_total = total.sum(axis=0)
    return np.stack(descriptors), {
        "view": view,
        "images": len(records),
        "cache_hits": hits,
        "cache_misses": len(records) - hits,
        "invalid_by_band": by_band_invalid.tolist(),
        "total_by_band": by_band_total.tolist(),
        "invalid_ratio_by_band": (by_band_invalid / by_band_total).tolist(),
        "overall_invalid_ratio": float(invalid.sum() / total.sum()),
        "elapsed_seconds": time.perf_counter() - started,
    }


def evaluate_view(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, object]:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(frame),) or not np.all(np.isfinite(values)):
        raise ValueError("evaluation scores are invalid")
    labels = frame["label"].astype(str).to_numpy()
    generators = frame["generator"].astype(str).to_numpy()
    real = labels == "real"
    fake = labels == "fake"
    if int(real.sum()) != 128 or int(fake.sum()) != 768:
        raise RuntimeError("evaluation class counts changed")
    auc_by_generator: dict[str, float] = {}
    tpr_by_generator: dict[str, float] = {}
    for generator in FAKE_GENERATORS:
        selected = real | ((labels == "fake") & (generators == generator))
        auc_by_generator[generator] = float(
            binary_auc(labels[selected], values[selected], positive_label="fake")
        )
        generator_fake = (labels == "fake") & (generators == generator)
        tpr_by_generator[generator] = float(np.mean(values[generator_fake] > threshold))
    auc_values = np.asarray(list(auc_by_generator.values()), dtype=np.float64)
    return {
        "auc_by_generator": auc_by_generator,
        "macro_auc": float(np.mean(auc_values)),
        "minimum_generator_auc": float(np.min(auc_values)),
        "fixed_threshold": float(threshold),
        "real_fpr": float(np.mean(values[real] > threshold)),
        "fake_tpr_overall": float(np.mean(values[fake] > threshold)),
        "fake_tpr_by_generator": tpr_by_generator,
        "positive_comparison": "score > threshold",
        "orientation": "fixed_signed_higher_is_fake",
    }


def success_decision(primary: Mapping[str, object], protocol: Mapping[str, object]) -> dict[str, object]:
    rule = protocol["success_rule"]
    macro = float(primary["macro_auc"])
    minimum = float(primary["minimum_generator_auc"])
    macro_pass = macro > float(rule["macro_auc_strictly_greater_than"])
    minimum_pass = minimum >= float(rule["minimum_generator_auc_at_least"])
    passed = bool(macro_pass and minimum_pass)
    return {
        "passed": passed,
        "macro_auc_passed": bool(macro_pass),
        "minimum_generator_auc_passed": bool(minimum_pass),
        "required_macro_auc_strictly_greater_than": float(
            rule["macro_auc_strictly_greater_than"]
        ),
        "required_minimum_generator_auc_at_least": float(
            rule["minimum_generator_auc_at_least"]
        ),
        "failure_action": (
            None if passed else "stop LPICS/NODC; no fake-directed repair"
        ),
        "chameleon_unlock_allowed": passed,
    }


def _runtime_identity(device: str) -> dict[str, str]:
    import pywt
    import scipy
    import torch

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pillow": PILLOW_VERSION,
        "scipy": scipy.__version__,
        "pywavelets": pywt.__version__,
        "torch": torch.__version__,
        "torch_cuda": str(torch.version.cuda),
        "cudnn": str(torch.backends.cudnn.version()),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(torch.device(device))
            if torch.device(device).type == "cuda"
            else "cpu"
        ),
    }


def acquire_one_shot_lock(
    output: Path, *, protocol_sha256: str, runner_sha256: str
) -> Path:
    """Atomically claim the sole formal evaluation process.

    A stale lock after an abnormal process death is intentionally not removed
    automatically; it must be audited before a cache-resume attempt.
    """

    output.mkdir(parents=True, exist_ok=True)
    path = output / "evaluation.lock"
    payload = json.dumps(
        {
            "pid": os.getpid(),
            "protocol_sha256": protocol_sha256,
            "runner_sha256": runner_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as error:
        raise RuntimeError(
            "formal evaluation lock already exists; refusing concurrent or unaudited resume"
        ) from error
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def write_report(path: Path, metrics: Mapping[str, object]) -> None:
    primary = metrics["primary_native"]
    diagnostic = metrics["diagnostic_q75"]
    decision = metrics["decision"]
    lines = [
        "# LPICS P0b frozen GenImage v1 evaluation",
        "",
        f"Decision: **{'GO' if decision['passed'] else 'NO-GO'}**.",
        "",
        "Native is the sole primary endpoint. Q75 is a non-selective codec sensitivity diagnostic.",
        "No GenImage fitting, calibration, sign flip, threshold update, or feature selection was performed.",
        "",
        f"Native macro AUROC: {primary['macro_auc']}",
        f"Native minimum-generator AUROC: {primary['minimum_generator_auc']}",
        f"Native fixed-threshold real FPR: {primary['real_fpr']}",
        f"Native fixed-threshold overall fake TPR: {primary['fake_tpr_overall']}",
        "",
        f"Q75 diagnostic macro AUROC: {diagnostic['macro_auc']}",
        f"Q75 diagnostic minimum-generator AUROC: {diagnostic['minimum_generator_auc']}",
        "",
        "This cohort is content-disjoint and generator-unseen, but not claimed as strict real-domain zero-shot.",
        "Chameleon was unavailable to this executable.",
        "",
    ]
    _atomic_write_bytes(path, "\n".join(lines).encode("utf-8"))


def _run_claimed(
    protocol: Mapping[str, object],
    protocol_sha: str,
    output: Path,
    *,
    device: str,
    runner_sha: str,
) -> dict[str, object]:
    started = time.perf_counter()
    metrics_path = output / "metrics.json"
    scores_path = output / "scores.csv"
    if metrics_path.exists() or scores_path.exists():
        raise RuntimeError("one-shot GenImage result already materialized; refusing rerun")

    # Complete every model/code/environment check before target image bytes are
    # opened.  The manifest is intentionally loaded only after this block.
    freeze_audit = verify_real_only_freeze(protocol)
    implementation = verify_implementation_hashes(protocol)
    model = load_frozen_model(protocol)
    p0_path = verify_registered_file(protocol["parents"]["p0_protocol"], name="P0 protocol")
    p0_protocol = p0.load_protocol(p0_path)
    checkpoint = verify_registered_file(
        protocol["parents"]["predictor_checkpoint"], name="predictor checkpoint"
    )
    predictor = load_full_map_predictor_checkpoint(
        checkpoint, project_root=PROJECT_ROOT, device=device
    )
    expected_predictor_protocol = str(
        protocol["operator"]["predictor_internal_protocol_sha256"]
    )
    if predictor.protocol_sha256 != expected_predictor_protocol:
        raise RuntimeError("predictor checkpoint internal protocol binding changed")
    runtime = _runtime_identity(device)

    # This is the first operation that re-opens registered target image bytes.
    frame, manifest_audit = load_and_verify_manifest(protocol)
    cache_root = output / "cache_descriptors"
    descriptors: dict[str, np.ndarray] = {}
    cache_audits: dict[str, object] = {}
    for view in VIEWS:
        descriptors[view], cache_audits[view] = collect_descriptors(
            frame,
            view=view,
            cache_root=cache_root,
            predictor=predictor,
            p0_protocol=p0_protocol,
            protocol=protocol,
            protocol_sha256=protocol_sha,
            runner_sha256=runner_sha,
            implementation_sha256=implementation,
            runtime=runtime,
        )

    threshold = float(freeze_audit["fixed_threshold"])
    view_scores = {name: model.score(value) for name, value in descriptors.items()}
    primary = evaluate_view(frame, view_scores["native"], threshold=threshold)
    diagnostic = evaluate_view(frame, view_scores["q75"], threshold=threshold)
    decision = success_decision(primary, protocol)

    score_frame = frame.loc[:, list(EXPECTED_COLUMNS)].copy()
    score_frame["native_score"] = view_scores["native"]
    score_frame["native_positive"] = view_scores["native"] > threshold
    score_frame["q75_score"] = view_scores["q75"]
    score_frame["q75_positive_at_native_threshold"] = view_scores["q75"] > threshold
    write_frame_atomic(scores_path, score_frame)

    metrics: dict[str, object] = {
        "schema_version": "lpics_p0b_genimage_evaluation_v1",
        "protocol_sha256": protocol_sha,
        "runner_sha256": runner_sha,
        "real_only_freeze": freeze_audit,
        "manifest_audit": manifest_audit,
        "implementation_sha256": implementation,
        "runtime": runtime,
        "cache_audit": cache_audits,
        "primary_native": primary,
        "diagnostic_q75": diagnostic,
        "decision": decision,
        "scores_csv_sha256": sha256_file(scores_path),
        "genimage_fit_count": 0,
        "genimage_calibration_count": 0,
        "score_sign_flip_count": 0,
        "chameleon_filesystem_access_count": 0,
        "dda_coco_access_count": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json_atomic(metrics_path, metrics)
    write_report(output / "report.md", metrics)
    print(
        f"LPICS P0b GenImage v1 {'GO' if decision['passed'] else 'NO-GO'}; "
        f"macro={primary['macro_auc']:.6f}, min={primary['minimum_generator_auc']:.6f}",
        flush=True,
    )
    return metrics


def run(protocol_path: Path, output: Path, *, device: str) -> dict[str, object]:
    protocol, protocol_sha = load_protocol(protocol_path)
    _forbid_chameleon(output, name="output path")
    expected_output = resolve_project_path(str(protocol["output"]["directory"]))
    if output.resolve() != expected_output:
        raise RuntimeError("formal one-shot output directory changed")
    runner_sha = sha256_file(Path(__file__).resolve())
    lock = acquire_one_shot_lock(
        output, protocol_sha256=protocol_sha, runner_sha256=runner_sha
    )
    try:
        return _run_claimed(
            protocol,
            protocol_sha,
            output,
            device=device,
            runner_sha=runner_sha,
        )
    finally:
        lock.unlink(missing_ok=True)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    run(args.protocol.resolve(), args.output.resolve(), device=str(args.device))


if __name__ == "__main__":
    main()
