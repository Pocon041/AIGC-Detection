"""Read-only integrity amendment before any LPICS-P0b evaluation.

This program does not construct descriptors, fit a model, calibrate a threshold,
or accept a dataset path.  It only verifies the already-frozen real-only P0b
artifacts and re-aggregates invalid-patch counts from the strict descriptor
cache.  Its sole write is an atomic JSON amendment at ``--output``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
FORMAL_ROOT = PROJECT_ROOT / "outputs" / "realonly_lpics_p0b"
DEFAULT_OUTPUT = FORMAL_ROOT / "evaluation_freeze_v1.json"
CACHE_ROOT = FORMAL_ROOT / "cache_descriptors"
CACHE_SCHEMA = "lpics-p0b-descriptor-v1"

P0B_PROTOCOL_SHA256 = (
    "36d264a6c90bece26dda8c9c2ca8531815daefbf26ebb2c747bf86e8043b1fc3"
)
P0_PROTOCOL_SHA256 = (
    "a8030b1d37a46240951dec27ee581af1b05650e4a7f6d3db3efadb50a8d92425"
)
P0B_RUNNER_SHA256 = (
    "97b7e026507db466afe75889712b08f3d82ce99dd0dcd558aab813425aa0dabe"
)
P0B_NODC_SHA256 = (
    "18c68291c63d901447db94598cbdcaac412c11334a30e14e2b5d304424846ba8"
)
LPICS_CONTRAST_SHA256 = (
    "9862320724f84103d340e23e10ac5bacf3c3c4cbf533d13f9d95bbfe5f14ed5a"
)
P0B_MODEL_SHA256 = (
    "dfcb224ac8f63d5b0dfa3b84d6d4cefce365323e8b0196dd2a9d7a1d149a6b4d"
)
P0B_METRICS_SHA256 = (
    "352b59265e302e0a5b944a17ea0e30584d36982813ebaf5388632e545b43742d"
)

FORMAL_CSV_SHA256 = {
    "outputs/realonly_lpics_p0b/heldout_real_scores.csv": (
        "31fd3fa432384d212f56c47ef15e6eeedfaf89a4e65286ca15f785de46bbd8af"
    ),
    "outputs/realonly_lpics_p0b/loso_source_phase_gate.csv": (
        "f138699a889f754c9406e66de519b22699df26647e49ce9156f54437b2c21b94"
    ),
    "outputs/realonly_lpics_p0b/mechanism_gate_scores.csv": (
        "0e13d7e020c9ec0316ce82383da340d587042b06a9b58aeefc03a7717297e076"
    ),
    "outputs/realonly_lpics_p0b/real_crosswalk.csv": (
        "64a076aecd148d5b0f3fb1d1d62b1ed493ceff69430079716495d34c4c48f6de"
    ),
    "outputs/realonly_lpics_p0b/threshold_calibration_scores.csv": (
        "befc2dc9282aba1abdd253b044f16e7af151992f7be56fdeddb2534d2a926623"
    ),
    "outputs/realonly_lpics_p0b/translation_audit.csv": (
        "88a0027367dbfa8e8c95412dc53143e66496c8761036263b1a9d1bded2d42968"
    ),
}

# Every file that can affect the frozen operator or its formal real-only gate is
# hard-anchored here. lpics_contrast.py is intentionally explicit: the P0b
# runner imports it, but the original metrics implementation map omitted it.
EXPECTED_ARTIFACT_SHA256 = {
    "lpics_p0_protocol_v1.json": P0_PROTOCOL_SHA256,
    "lpics_p0b_protocol_v1.json": P0B_PROTOCOL_SHA256,
    "run_realonly_lpics_p0.py": (
        "f8035ccdc048091c8ab7b9bf1fc250022436117ace33d874774e664547757511"
    ),
    "run_realonly_lpics_p0b.py": P0B_RUNNER_SHA256,
    "cyclo_pilot/lpics.py": (
        "686a39d3a0c675b6964ef804a885c2f6b10015c28abf841e49d11834753fda2c"
    ),
    "cyclo_pilot/lpics_features.py": (
        "574ee4cf74982e0a6de10f70e8b389d5764fdfc64376bada6d6bc17423724d41"
    ),
    "cyclo_pilot/lpics_multirate.py": (
        "4a32897c775f2efb117c3c5dcb0cbe2e8f67356352785b07501fe1a6230cbef7"
    ),
    "cyclo_pilot/lpics_nodc.py": P0B_NODC_SHA256,
    "cyclo_pilot/lpics_contrast.py": LPICS_CONTRAST_SHA256,
    "outputs/realonly_lpics_p0b/lpics_nodc_model.npz": P0B_MODEL_SHA256,
    "outputs/realonly_lpics_p0b/real_only_metrics.json": P0B_METRICS_SHA256,
    "outputs/realonly_lpics_p0b/report.md": (
        "1988b11ab4c9d55e0876ae338f7f7449bbad95dc00070279e48d7f98cb3cee39"
    ),
    **FORMAL_CSV_SHA256,
}

CACHE_IMPLEMENTATION_SHA256 = {
    "cyclo_pilot\\lpics.py": EXPECTED_ARTIFACT_SHA256["cyclo_pilot/lpics.py"],
    "cyclo_pilot\\lpics_features.py": EXPECTED_ARTIFACT_SHA256[
        "cyclo_pilot/lpics_features.py"
    ],
    "cyclo_pilot\\lpics_multirate.py": EXPECTED_ARTIFACT_SHA256[
        "cyclo_pilot/lpics_multirate.py"
    ],
    "cyclo_pilot\\lpics_nodc.py": P0B_NODC_SHA256,
    "run_realonly_lpics_p0.py": EXPECTED_ARTIFACT_SHA256[
        "run_realonly_lpics_p0.py"
    ],
    "run_realonly_lpics_p0b.py": P0B_RUNNER_SHA256,
}

ROLE_SPECS = {
    "scale_fit": {
        "images": 320,
        "kind": "original",
        "stride": 4,
        "metrics_key": "scale_fit",
    },
    "direction_fit": {
        "images": 80,
        "kind": "analytic",
        "stride": 4,
        "metrics_key": "direction_fit",
    },
    "intervention_gate": {
        "images": 80,
        "kind": "analytic",
        "stride": 1,
        "metrics_key": "intervention_gate_descriptor_audit",
    },
    "reference_fit": {
        "images": 80,
        "kind": "original",
        "stride": 1,
        "metrics_key": "reference_fit_descriptor_audit",
    },
    "predictor_gate": {
        "images": 160,
        "kind": "original",
        "stride": 1,
        "metrics_key": "predictor_gate_descriptor_audit",
    },
}

EXPECTED_SOURCE_COUNTS = {
    "coco_train": 144,
    "div2k_train_hr": 144,
    "flickr2k_hr": 144,
    "imagenet": 144,
    "lsun": 144,
}

REQUIRED_CACHE_KEYS = {
    "identity_json",
    "identity_sha256",
    "descriptors",
    "invalid_by_band",
    "total_by_band",
    "artifact_fingerprint",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(
        json.dumps(list(array.shape), separators=(",", ":")).encode("ascii")
    )
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def artifact_fingerprint(
    identity: Mapping[str, object],
    descriptors: np.ndarray,
    invalid_by_band: np.ndarray,
    total_by_band: np.ndarray,
) -> str:
    return canonical_json_sha256(
        {
            "identity_sha256": canonical_json_sha256(identity),
            "descriptors_sha256": array_sha256(descriptors),
            "invalid_by_band_sha256": array_sha256(invalid_by_band),
            "total_by_band_sha256": array_sha256(total_by_band),
        }
    )


def verify_artifact_hashes(
    root: Path = PROJECT_ROOT,
    expected: Mapping[str, str] = EXPECTED_ARTIFACT_SHA256,
) -> dict[str, dict[str, object]]:
    observed: dict[str, dict[str, object]] = {}
    for relative, expected_sha in sorted(expected.items()):
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"frozen artifact is missing: {relative}")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"frozen artifact SHA-256 mismatch: {relative}: "
                f"expected {expected_sha}, observed {actual_sha}"
            )
        observed[relative] = {
            "expected_sha256": expected_sha,
            "observed_sha256": actual_sha,
            "bytes": path.stat().st_size,
            "verified": True,
        }
    if root.resolve() == PROJECT_ROOT.resolve() and dict(expected) == dict(
        EXPECTED_ARTIFACT_SHA256
    ):
        actual_csv = {
            path.relative_to(root).as_posix()
            for path in FORMAL_ROOT.glob("*.csv")
        }
        if actual_csv != set(FORMAL_CSV_SHA256):
            raise RuntimeError(
                "formal CSV inventory changed: "
                f"expected {sorted(FORMAL_CSV_SHA256)}, observed {sorted(actual_csv)}"
            )
    return observed


def _load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return value


def expected_representation(
    p0_protocol: Mapping[str, object],
    p0b_protocol: Mapping[str, object],
) -> dict[str, object]:
    representation = p0_protocol["representation"]
    multirate = p0_protocol["matched_multirate_control"]
    descriptor = p0b_protocol["descriptor"]
    if not isinstance(representation, Mapping):
        raise RuntimeError("P0 representation is malformed")
    if not isinstance(multirate, Mapping):
        raise RuntimeError("P0 multirate control is malformed")
    if not isinstance(descriptor, Mapping):
        raise RuntimeError("P0b descriptor section is malformed")
    quantiles = descriptor.get(
        "descriptor_quantiles",
        descriptor.get(
            "quantiles",
            p0_protocol["registered_diagnostics"]["descriptor_quantiles"],
        ),
    )
    return {
        "residual_center": representation["frozen_residual_center"],
        "residual_scale": representation["frozen_residual_mad_scale"],
        "central_border_crop_each_side": representation[
            "central_border_crop_each_side"
        ],
        "partition_origins_yx": representation["partition_origins_yx"],
        "partition_boundary": representation["partition_boundary"],
        "range_null_basis": representation["range_null_basis"],
        "local_covariance_window": representation["local_covariance_window"],
        "local_covariance_boundary": representation["local_covariance_boundary"],
        "local_covariance_unbiased_denominator": representation[
            "local_covariance_unbiased_denominator"
        ],
        "trace_preserving_shrinkage_rho": representation[
            "trace_preserving_shrinkage_rho"
        ],
        "trace_valid_minimum": representation["trace_valid_minimum"],
        "shape_coordinate": representation["shape_coordinate"],
        "descriptor_quantiles": quantiles,
        "descriptor_bank": "shape",
        "descriptor_kind": "raw_shape_alr_quantiles",
        "descriptor_layout": descriptor["layout"],
        "descriptor_quantile_method": descriptor["quantile_method"],
        "raw_descriptor_coordinate_standardization": False,
        "parent_p0_protocol_sha256": P0_PROTOCOL_SHA256,
        "analysis_kernel_1d": multirate["analysis_kernel_1d"],
        "synthesis_kernel_1d": multirate["synthesis_kernel_1d"],
        "multirate_boundary": multirate["boundary"],
        "numeric_dtype": "float64",
    }


def expected_cache_identity(
    content_sha256: str,
    *,
    kind: str,
    stride: int,
    representation: Mapping[str, object],
) -> dict[str, object]:
    content_sha = content_sha256.casefold()
    if not SHA256_RE.fullmatch(content_sha):
        raise RuntimeError("crosswalk content SHA-256 is malformed")
    return {
        "schema": CACHE_SCHEMA,
        "content_sha256": content_sha,
        "kind": kind,
        "stride": int(stride),
        "representation": dict(representation),
        "implementation_sha256": dict(sorted(CACHE_IMPLEMENTATION_SHA256.items())),
    }


def expected_cache_path(identity: Mapping[str, object]) -> Path:
    identity_sha = canonical_json_sha256(identity)
    return (
        CACHE_ROOT
        / str(identity["kind"])
        / f"stride_{int(identity['stride'])}"
        / identity_sha[:2]
        / f"{identity['content_sha256']}_{identity_sha}.npz"
    )


def validate_cache_artifact(
    path: Path,
    identity: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    expected_identity_sha = canonical_json_sha256(identity)
    if path != expected_cache_path(identity):
        raise RuntimeError(f"cache path is not the canonical identity path: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != REQUIRED_CACHE_KEYS:
            raise RuntimeError(f"cache key inventory mismatch: {path}")
        identity_json = str(np.asarray(archive["identity_json"]).item())
        observed_identity = json.loads(identity_json)
        observed_identity_sha = str(np.asarray(archive["identity_sha256"]).item())
        observed_fingerprint = str(
            np.asarray(archive["artifact_fingerprint"]).item()
        )
        descriptors = np.asarray(archive["descriptors"])
        invalid = np.asarray(archive["invalid_by_band"])
        total = np.asarray(archive["total_by_band"])

    if canonical_json_sha256(observed_identity) != observed_identity_sha:
        raise RuntimeError(f"cache stored identity SHA-256 mismatch: {path}")
    if observed_identity_sha != expected_identity_sha:
        raise RuntimeError(f"cache identity does not match the frozen identity: {path}")
    if observed_identity != identity:
        raise RuntimeError(f"cache identity JSON does not match the frozen identity: {path}")

    kind = str(identity["kind"])
    descriptor_shape = (90,) if kind == "original" else (6, 90)
    audit_shape = (9,) if kind == "original" else (6, 9)
    if descriptors.shape != descriptor_shape or descriptors.dtype != np.float64:
        raise RuntimeError(f"cache descriptor shape or dtype mismatch: {path}")
    if invalid.shape != audit_shape or invalid.dtype != np.int64:
        raise RuntimeError(f"cache invalid-count shape or dtype mismatch: {path}")
    if total.shape != audit_shape or total.dtype != np.int64:
        raise RuntimeError(f"cache total-count shape or dtype mismatch: {path}")
    if not np.all(np.isfinite(descriptors)):
        raise RuntimeError(f"cache contains a non-finite descriptor: {path}")
    if np.any(invalid < 0) or np.any(total <= 0) or np.any(invalid > total):
        raise RuntimeError(f"cache contains inconsistent invalid counts: {path}")
    expected_fingerprint = artifact_fingerprint(
        identity,
        descriptors,
        invalid,
        total,
    )
    if observed_fingerprint != expected_fingerprint:
        raise RuntimeError(f"cache payload fingerprint mismatch: {path}")
    return invalid, total, {
        "identity_sha256": expected_identity_sha,
        "artifact_fingerprint": observed_fingerprint,
    }


def load_registered_real_rows() -> list[dict[str, str]]:
    path = FORMAL_ROOT / "real_crosswalk.csv"
    required = {"content_sha256", "source", "lpics_role", "label"}
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError("formal real crosswalk is missing required columns")
        for raw in reader:
            row = {name: str(raw[name]) for name in required}
            if row["label"].casefold() != "real":
                raise RuntimeError("formal P0b crosswalk contains a non-real label")
            if row["lpics_role"] not in ROLE_SPECS:
                raise RuntimeError("formal P0b crosswalk contains an unknown role")
            if not SHA256_RE.fullmatch(row["content_sha256"].casefold()):
                raise RuntimeError("formal P0b crosswalk contains a malformed hash")
            rows.append(row)
    if len(rows) != 720:
        raise RuntimeError("formal P0b crosswalk row count changed")
    content = [row["content_sha256"].casefold() for row in rows]
    if len(set(content)) != len(content):
        raise RuntimeError("formal P0b crosswalk content hashes are not unique")
    roles = Counter(row["lpics_role"] for row in rows)
    expected_roles = {
        role: int(spec["images"]) for role, spec in ROLE_SPECS.items()
    }
    if dict(roles) != expected_roles:
        raise RuntimeError(
            f"formal P0b role counts changed: {dict(roles)} != {expected_roles}"
        )
    sources = Counter(row["source"] for row in rows)
    if dict(sources) != EXPECTED_SOURCE_COUNTS:
        raise RuntimeError("formal P0b source counts changed")
    return rows


def verify_metrics_and_model(
    metrics: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    required_flags = {
        "passed": metrics.get("passed") is True,
        "later_evaluation_unlock_allowed": (
            metrics.get("later_evaluation_unlock_allowed") is True
        ),
        "external_or_generator_access_count_zero": (
            metrics.get("external_or_generator_access_count") == 0
        ),
        "protocol_sha256_bound": metrics.get("protocol_sha256")
        == P0B_PROTOCOL_SHA256,
        "parent_protocol_sha256_bound": metrics.get("parent_p0_protocol_sha256")
        == P0_PROTOCOL_SHA256,
        "runner_sha256_bound": metrics.get("runner_sha256") == P0B_RUNNER_SHA256,
    }
    if not all(required_flags.values()):
        raise RuntimeError(f"formal metrics gate or parent binding failed: {required_flags}")
    expected_metrics_impl = dict(CACHE_IMPLEMENTATION_SHA256)
    if metrics.get("implementation_sha256") != expected_metrics_impl:
        raise RuntimeError("formal metrics implementation hash map changed")

    model_path = FORMAL_ROOT / "lpics_nodc_model.npz"
    with np.load(model_path, allow_pickle=False) as model:
        protocol_sha = str(np.asarray(model["protocol_sha256"]).item())
        parent_sha = str(np.asarray(model["parent_protocol_sha256"]).item())
        direction = np.asarray(model["common_direction"])
        center = np.asarray(model["whitener_center"])
        whitening = np.asarray(model["whitening_matrix"])
        nuisance = np.asarray(model["nuisance_basis"])
        nuisance_rank = int(np.asarray(model["nuisance_rank"]).item())
    model_checks = {
        "protocol_sha256": protocol_sha,
        "parent_p0_protocol_sha256": parent_sha,
        "protocol_sha256_bound": protocol_sha == P0B_PROTOCOL_SHA256,
        "parent_p0_protocol_sha256_bound": parent_sha == P0_PROTOCOL_SHA256,
        "common_direction_shape": list(direction.shape),
        "common_direction_l2_norm": float(np.linalg.norm(direction)),
        "whitener_center_shape": list(center.shape),
        "whitening_matrix_shape": list(whitening.shape),
        "nuisance_basis_shape": list(nuisance.shape),
        "nuisance_rank": nuisance_rank,
    }
    if not (
        model_checks["protocol_sha256_bound"]
        and model_checks["parent_p0_protocol_sha256_bound"]
        and direction.shape == (90,)
        and center.shape == (90,)
        and whitening.shape == (90, 90)
        and nuisance.shape == (5, 90)
        and nuisance_rank == 5
        and np.all(np.isfinite(direction))
        and math.isclose(float(np.linalg.norm(direction)), 1.0, abs_tol=1e-12)
    ):
        raise RuntimeError("frozen model structure or protocol binding failed")
    return required_flags, model_checks


def _assert_numeric_matches_metrics(
    audit: Mapping[str, object],
    formal: Mapping[str, object],
    role: str,
) -> None:
    for key in ("invalid_by_band", "total_by_band"):
        if audit[key] != formal.get(key):
            raise RuntimeError(f"{role} {key} does not match formal metrics")
    for key in ("overall_invalid_ratio",):
        if not math.isclose(
            float(audit[key]),
            float(formal.get(key, math.nan)),
            rel_tol=0.0,
            abs_tol=1e-18,
        ):
            raise RuntimeError(f"{role} {key} does not match formal metrics")
    formal_ratios = formal.get("invalid_ratio_by_band")
    if not isinstance(formal_ratios, Sequence) or len(formal_ratios) != 9:
        raise RuntimeError(f"{role} formal ratio vector is malformed")
    if not np.allclose(
        np.asarray(audit["invalid_ratio_by_band"], dtype=np.float64),
        np.asarray(formal_ratios, dtype=np.float64),
        rtol=0.0,
        atol=1e-18,
    ):
        raise RuntimeError(f"{role} band ratios do not match formal metrics")


def audit_cache_by_role(
    rows: Sequence[Mapping[str, str]],
    *,
    representation: Mapping[str, object],
    metrics: Mapping[str, object],
    maximum_subband_ratio: float,
    maximum_overall_ratio: float,
) -> tuple[dict[str, dict[str, object]], dict[str, object], list[dict[str, str]]]:
    stages: dict[str, dict[str, object]] = {}
    inventory: list[dict[str, str]] = []
    expected_paths: set[Path] = set()
    all_invalid: list[np.ndarray] = []
    all_total: list[np.ndarray] = []

    for role, spec in ROLE_SPECS.items():
        role_invalid: list[np.ndarray] = []
        role_total: list[np.ndarray] = []
        selected = [row for row in rows if row["lpics_role"] == role]
        for row in selected:
            identity = expected_cache_identity(
                row["content_sha256"],
                kind=str(spec["kind"]),
                stride=int(spec["stride"]),
                representation=representation,
            )
            cache_path = expected_cache_path(identity)
            if cache_path in expected_paths:
                raise RuntimeError("two registered rows resolve to the same cache artifact")
            expected_paths.add(cache_path)
            if not cache_path.is_file():
                raise RuntimeError(f"strict cache artifact is missing: {cache_path}")
            invalid, total, cache_meta = validate_cache_artifact(cache_path, identity)
            role_invalid.append(invalid)
            role_total.append(total)
            relative = cache_path.relative_to(PROJECT_ROOT).as_posix()
            inventory.append(
                {
                    "role": role,
                    "relative_path": relative,
                    "file_sha256": sha256_file(cache_path),
                    "identity_sha256": cache_meta["identity_sha256"],
                    "artifact_fingerprint": cache_meta["artifact_fingerprint"],
                    "content_sha256": row["content_sha256"].casefold(),
                }
            )

        invalid_array = np.stack(role_invalid)
        total_array = np.stack(role_total)
        collapsed_invalid = invalid_array.reshape(-1, 9).sum(axis=0)
        collapsed_total = total_array.reshape(-1, 9).sum(axis=0)
        ratios = collapsed_invalid / collapsed_total
        overall = float(collapsed_invalid.sum() / collapsed_total.sum())
        stage = {
            "images": len(selected),
            "kind": spec["kind"],
            "stride": spec["stride"],
            "cache_artifacts_validated": len(selected),
            "invalid_by_band": collapsed_invalid.astype(int).tolist(),
            "total_by_band": collapsed_total.astype(int).tolist(),
            "invalid_ratio_by_band": ratios.tolist(),
            "maximum_invalid_ratio_any_subband": float(np.max(ratios)),
            "overall_invalid_ratio": overall,
            "maximum_subband_ratio_allowed": maximum_subband_ratio,
            "maximum_overall_ratio_allowed": maximum_overall_ratio,
            "subband_gate_passed": bool(np.max(ratios) <= maximum_subband_ratio),
            "overall_gate_passed": bool(overall <= maximum_overall_ratio),
        }
        stage["passed"] = bool(
            stage["subband_gate_passed"] and stage["overall_gate_passed"]
        )
        formal_node = metrics.get(str(spec["metrics_key"]))
        if not isinstance(formal_node, Mapping):
            raise RuntimeError(f"formal metrics node is missing for {role}")
        _assert_numeric_matches_metrics(stage, formal_node, role)
        stage["matches_formal_metrics"] = True
        if not stage["passed"]:
            raise RuntimeError(f"recomputed numerical gate failed for {role}")
        stages[role] = stage
        all_invalid.append(invalid_array)
        all_total.append(total_array)

    actual_paths = set(CACHE_ROOT.rglob("*.npz"))
    if actual_paths != expected_paths:
        missing = sorted(str(path) for path in expected_paths - actual_paths)
        extra = sorted(str(path) for path in actual_paths - expected_paths)
        raise RuntimeError(
            f"strict cache inventory changed; missing={missing[:3]}, extra={extra[:3]}"
        )

    aggregate_invalid = np.concatenate(
        [values.reshape(-1, 9) for values in all_invalid], axis=0
    ).sum(axis=0)
    aggregate_total = np.concatenate(
        [values.reshape(-1, 9) for values in all_total], axis=0
    ).sum(axis=0)
    aggregate_ratios = aggregate_invalid / aggregate_total
    overall = float(aggregate_invalid.sum() / aggregate_total.sum())
    maximum_stage_subband = max(
        float(stage["maximum_invalid_ratio_any_subband"])
        for stage in stages.values()
    )
    formal_numeric = metrics.get("numerical_gate")
    if not isinstance(formal_numeric, Mapping):
        raise RuntimeError("formal numerical gate is missing")
    registered_roles = ("scale_fit", "direction_fit", "intervention_gate")
    registered_invalid = np.asarray(
        [
            stages[role]["invalid_by_band"]
            for role in registered_roles
        ],
        dtype=np.int64,
    ).sum(axis=0)
    registered_total = np.asarray(
        [
            stages[role]["total_by_band"]
            for role in registered_roles
        ],
        dtype=np.int64,
    ).sum(axis=0)
    registered_overall = float(registered_invalid.sum() / registered_total.sum())
    registered_maximum = max(
        float(stages[role]["maximum_invalid_ratio_any_subband"])
        for role in registered_roles
    )
    if not math.isclose(
        registered_maximum,
        float(formal_numeric.get("maximum_invalid_ratio_any_stage_subband", math.nan)),
        rel_tol=0.0,
        abs_tol=1e-18,
    ) or not math.isclose(
        registered_overall,
        float(formal_numeric.get("overall_invalid_ratio", math.nan)),
        rel_tol=0.0,
        abs_tol=1e-18,
    ):
        raise RuntimeError("recomputed aggregate invalid audit differs from formal metrics")
    aggregate = {
        "cache_artifacts_validated": len(expected_paths),
        "invalid_by_band": aggregate_invalid.astype(int).tolist(),
        "total_by_band": aggregate_total.astype(int).tolist(),
        "invalid_ratio_by_band": aggregate_ratios.tolist(),
        "maximum_invalid_ratio_any_stage_subband": maximum_stage_subband,
        "overall_invalid_ratio": overall,
        "maximum_subband_ratio_allowed": maximum_subband_ratio,
        "maximum_overall_ratio_allowed": maximum_overall_ratio,
        "subband_gate_passed": maximum_stage_subband <= maximum_subband_ratio,
        "overall_gate_passed": overall <= maximum_overall_ratio,
        "scope": "all five registered roles; extends the original pre-threshold numerical aggregate without changing its rule",
        "registered_prethreshold_gate": {
            "roles": list(registered_roles),
            "invalid_by_band": registered_invalid.astype(int).tolist(),
            "total_by_band": registered_total.astype(int).tolist(),
            "maximum_invalid_ratio_any_stage_subband": registered_maximum,
            "overall_invalid_ratio": registered_overall,
            "matches_formal_metrics": True,
            "passed": formal_numeric.get("passed") is True,
        },
    }
    aggregate["passed"] = bool(
        aggregate["subband_gate_passed"]
        and aggregate["overall_gate_passed"]
        and formal_numeric.get("passed") is True
    )
    if not aggregate["passed"]:
        raise RuntimeError("aggregate numerical gate failed")
    inventory.sort(key=lambda item: item["relative_path"])
    return stages, aggregate, inventory


def _safe_output_path(output: Path) -> Path:
    resolved = output.resolve()
    if resolved.suffix.casefold() != ".json":
        raise RuntimeError("freeze amendment output must be a JSON file")
    inputs = {(PROJECT_ROOT / relative).resolve() for relative in EXPECTED_ARTIFACT_SHA256}
    if resolved in inputs or CACHE_ROOT.resolve() in resolved.parents:
        raise RuntimeError("freeze amendment output may not overwrite a frozen input")
    return resolved


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    try:
        temporary.write_text(encoded, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    destination = _safe_output_path(output)
    artifact_hashes = verify_artifact_hashes()
    p0_protocol = _load_json(PROJECT_ROOT / "lpics_p0_protocol_v1.json")
    p0b_protocol = _load_json(PROJECT_ROOT / "lpics_p0b_protocol_v1.json")
    metrics = _load_json(FORMAL_ROOT / "real_only_metrics.json")

    parent = p0b_protocol.get("parents")
    if not isinstance(parent, Mapping):
        raise RuntimeError("P0b parent section is missing")
    p0_parent = parent.get("lpics_p0_protocol")
    if not isinstance(p0_parent, Mapping) or p0_parent.get("sha256") != P0_PROTOCOL_SHA256:
        raise RuntimeError("P0b protocol does not bind the frozen P0 protocol")

    metrics_checks, model_checks = verify_metrics_and_model(metrics)
    rows = load_registered_real_rows()
    representation = expected_representation(p0_protocol, p0b_protocol)
    numerical = p0b_protocol.get("numerical_gate")
    if not isinstance(numerical, Mapping):
        raise RuntimeError("P0b numerical gate is missing")
    maximum_subband_ratio = float(
        numerical["maximum_invalid_ratio_any_subband_on_fit_or_gate"]
    )
    maximum_overall_ratio = float(
        numerical["maximum_invalid_ratio_all_image_subband_patch_combinations"]
    )
    stages, aggregate, cache_inventory = audit_cache_by_role(
        rows,
        representation=representation,
        metrics=metrics,
        maximum_subband_ratio=maximum_subband_ratio,
        maximum_overall_ratio=maximum_overall_ratio,
    )

    threshold_node = metrics.get("threshold")
    if not isinstance(threshold_node, Mapping):
        raise RuntimeError("formal threshold is missing")
    fixed_threshold = float(threshold_node["fixed_threshold"])
    heldout_node = metrics.get("heldout_real_gate")
    if not isinstance(heldout_node, Mapping) or not math.isclose(
        fixed_threshold,
        float(heldout_node.get("fixed_threshold", math.nan)),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise RuntimeError("formal fixed threshold is internally inconsistent")

    script_relative = Path(__file__).resolve().relative_to(PROJECT_ROOT).as_posix()
    payload: dict[str, object] = {
        "name": "LPICS-P0b evaluation freeze amendment v1",
        "version": 1,
        "amendment_type": "evaluation_freeze_integrity_only",
        "method_change": False,
        "model_recomputed": False,
        "threshold_recomputed": False,
        "descriptor_recomputed": False,
        "cache_access_mode": "read_only_strict_fingerprint_validation",
        "dataset_content_access_count": 0,
        "preflight_script": {
            "path": script_relative,
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "artifact_hashes": artifact_hashes,
        "formal_csv_inventory": {
            "count": len(FORMAL_CSV_SHA256),
            "paths": sorted(FORMAL_CSV_SHA256),
            "all_hard_anchored": True,
        },
        "dependency_amendment": {
            "path": "cyclo_pilot/lpics_contrast.py",
            "sha256": LPICS_CONTRAST_SHA256,
            "reason": (
                "imported by the frozen P0b runner but omitted from its original "
                "implementation_sha256 map"
            ),
            "changes_method": False,
        },
        "formal_metrics_gate": metrics_checks,
        "model_protocol_binding": model_checks,
        "frozen_operator": {
            "model_sha256": P0B_MODEL_SHA256,
            "fixed_threshold": fixed_threshold,
            "threshold_source": "existing formal real-only metrics",
            "model_or_threshold_mutation_allowed": False,
        },
        "five_stage_numerical_audit": stages,
        "aggregate_numerical_gate": aggregate,
        "cache_inventory": {
            "artifacts": cache_inventory,
            "count": len(cache_inventory),
            "canonical_manifest_sha256": canonical_json_sha256(cache_inventory),
            "all_identity_and_payload_fingerprints_verified": True,
            "all_binary_sha256_recorded": True,
        },
        "existing_later_evaluation_unlock_verified": True,
        "amendment_changes_unlock_decision": False,
        "passed": True,
    }
    write_json_atomic(destination, payload)
    return payload


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only integrity preflight for the frozen LPICS-P0b real-only result."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="JSON amendment path; no dataset argument is supported.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    payload = run(args.output)
    print(
        "LPICS-P0b evaluation freeze preflight: "
        f"PASS ({payload['cache_inventory']['count']} strict cache artifacts)"
    )


if __name__ == "__main__":
    main()
