"""Frozen LPICS P0b nuisance-orthogonal descriptor pilot.

The executable accepts only a frozen protocol and an output directory.  Its
data surface is the registered real crosswalk inherited from LPICS P0; every
non-passive view is an analytic matched multirate surrogate derived from one
of those real residuals.  Any later generator or external-domain evaluation
must live in a separate executable and is unavailable here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import run_realonly_lpics_p0 as p0
from cyclo_pilot.lpics_contrast import fixed_higher_quantile, paired_win_rate
from cyclo_pilot.lpics_nodc import (
    DescriptorWhitener,
    NuisanceOrthogonalContrast,
    fit_descriptor_whitener,
    fit_nuisance_orthogonal_contrast,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "lpics_p0b_protocol_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_lpics_p0b"
PHASE_NAMES = p0.PHASE_NAMES
VIEW_NAMES = ("original", "direct") + PHASE_NAMES
CACHE_SCHEMA = "lpics-p0b-descriptor-v1"


def sha256_file(path: Path) -> str:
    return p0.sha256_file(path)


def canonical_json_sha256(value: object) -> str:
    return p0.canonical_json_sha256(value)


def resolve_path(value: str | Path) -> Path:
    return p0.resolve_path(value)


def _section(protocol: Mapping[str, object], *names: str) -> Mapping[str, object]:
    for name in names:
        value = protocol.get(name)
        if isinstance(value, Mapping):
            return value
    raise RuntimeError(f"P0b protocol lacks required section {names}")


def _value(
    section: Mapping[str, object],
    *names: str,
    default: object | None = None,
) -> object:
    for name in names:
        if name in section:
            return section[name]
    if default is not None:
        return default
    raise RuntimeError(f"P0b protocol lacks required field {names}")


def _parent_protocol_node(protocol: Mapping[str, object]) -> Mapping[str, object]:
    parents = _section(protocol, "parents")
    for key in ("lpics_p0_protocol", "lpics_p0_protocol_v1", "p0_protocol"):
        value = parents.get(key)
        if isinstance(value, Mapping):
            return value
    raise RuntimeError("P0b protocol does not register its frozen P0 parent")


def load_protocol(path: Path) -> tuple[dict[str, object], dict[str, object], Path]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not protocol.get("locked") or protocol.get("short_name") != "realonly_lpics_p0b":
        raise RuntimeError("LPICS P0b protocol is not the frozen v1 definition")
    parent = _parent_protocol_node(protocol)
    parent_path = resolve_path(str(parent["path"]))
    p0.verify_parent(parent_path, str(parent["sha256"]))
    p0_protocol = p0.load_protocol(parent_path)

    descriptor_config = _section(protocol, "descriptor")
    quantiles = np.asarray(
        _value(
            descriptor_config,
            "descriptor_quantiles",
            "quantiles",
            default=p0_protocol["registered_diagnostics"]["descriptor_quantiles"],
        ),
        dtype=np.float64,
    )
    if not np.array_equal(
        quantiles,
        np.asarray(
            p0_protocol["registered_diagnostics"]["descriptor_quantiles"],
            dtype=np.float64,
        ),
    ):
        raise RuntimeError("P0b descriptor quantiles drifted from the registered P0 shape bank")
    if int(_value(descriptor_config, "descriptor_dimension", "dimension", default=90)) != 90:
        raise RuntimeError("P0b shape descriptor must remain 90-dimensional")
    if str(descriptor_config.get("primary_bank")) != "shape_only":
        raise RuntimeError("P0b must use the raw shape-only descriptor bank")
    if bool(descriptor_config.get("energy_or_logtrace_features_in_primary_score", True)):
        raise RuntimeError("P0b primary descriptor must exclude energy/log-trace features")
    whitener = _section(protocol, "real_whitener")
    if float(whitener["trace_preserving_shrinkage_rho"]) != 0.2:
        raise RuntimeError("P0b raw-covariance whitener shrinkage changed")
    if float(whitener["covariance_trace_minimum"]) != 1e-12:
        raise RuntimeError("P0b covariance trace failure constant changed")
    if bool(whitener.get("coordinate_standardization", True)) or float(
        whitener.get("ridge", float("nan"))
    ) != 0.0:
        raise RuntimeError("P0b forbids descriptor z-scoring and ridge regularization")
    if float(protocol["nuisance_span"]["effect_norm_tolerance"]) != 1e-12:
        raise RuntimeError("P0b nuisance effect tolerance changed")
    if float(protocol["alias_direction"]["effect_norm_tolerance"]) != 1e-12:
        raise RuntimeError("P0b alias effect tolerance changed")
    if len(protocol["data"]["sources"]) != 5:
        raise RuntimeError("P0b full model requires exactly five registered real sources")
    if tuple(map(str, protocol["data"]["sources"])) != tuple(
        map(str, p0_protocol["data"]["sources"])
    ):
        raise RuntimeError("P0b source order drifted from its P0 parent")
    if protocol["data"]["roles_per_source"] != p0_protocol["data"]["roles_per_source"]:
        raise RuntimeError("P0b registered-real roles drifted from its P0 parent")
    expected_strides = {
        "scale_fit_original": 4,
        "direction_fit_x_B_R": 4,
        "intervention_gate_x_B_R": 1,
        "reference_fit_original": 1,
        "predictor_gate_original_and_translation": 1,
    }
    if descriptor_config["spatial_stride_on_coarse_grid"] != expected_strides:
        raise RuntimeError("P0b role-specific descriptor strides changed")
    cache = _section(protocol, "descriptor_cache")
    if str(cache.get("version")) != CACHE_SCHEMA:
        raise RuntimeError("P0b descriptor cache schema changed")
    if str(cache.get("root")) != "outputs/realonly_lpics_p0b/cache_descriptors":
        raise RuntimeError("P0b formal descriptor cache root changed")
    return protocol, p0_protocol, parent_path


def verify_registered_real_parent_artifacts(
    protocol: Mapping[str, object],
    crosswalk: pd.DataFrame,
) -> dict[str, object]:
    """Verify the P0 result/crosswalk registered by the frozen P0b protocol."""

    parents = protocol["parents"]
    metrics_parent = parents["lpics_p0_real_metrics"]
    metrics_path = resolve_path(str(metrics_parent["path"]))
    observed_metrics_sha = sha256_file(metrics_path)
    if observed_metrics_sha.casefold() != str(metrics_parent["sha256"]).casefold():
        raise RuntimeError("registered P0 real-only metrics hash mismatch")
    parent_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if int(parent_metrics.get("fake_or_chameleon_access_count", -1)) != 0:
        raise RuntimeError("P0 parent did not preserve the registered-real-only boundary")

    crosswalk_parent = parents["lpics_p0_real_crosswalk"]
    crosswalk_path = resolve_path(str(crosswalk_parent["path"]))
    observed_file_sha = sha256_file(crosswalk_path)
    if observed_file_sha.casefold() != str(crosswalk_parent["file_sha256"]).casefold():
        raise RuntimeError("registered P0 real crosswalk file hash mismatch")
    if len(crosswalk) != int(crosswalk_parent["rows"]):
        raise RuntimeError("registered P0 real crosswalk row count mismatch")
    registered_sha = canonical_json_sha256(
        crosswalk[
            ["content_sha256", "source", "lpics_role", "cits_role"]
        ].to_dict("records")
    )
    if registered_sha.casefold() != str(
        crosswalk_parent["registered_manifest_sha256"]
    ).casefold():
        raise RuntimeError("registered P0 real crosswalk semantic hash mismatch")
    if not crosswalk["label"].astype(str).str.casefold().eq("real").all():
        raise RuntimeError("P0b crosswalk contains a non-real sample")

    scale = crosswalk.loc[crosswalk["lpics_role"].astype(str).eq("scale_fit")]
    direction = crosswalk.loc[
        crosswalk["lpics_role"].astype(str).eq("direction_fit")
    ]
    scale_counts = scale.groupby("source").size()
    if len(scale_counts) != 5 or scale_counts.nunique() != 1:
        raise RuntimeError("P0b scale-fit rows are not equally source balanced")
    overlap = set(scale["content_sha256"].astype(str).str.casefold()) & set(
        direction["content_sha256"].astype(str).str.casefold()
    )
    if overlap:
        raise RuntimeError("P0b scale-fit and direction-fit content overlap")
    return {
        "p0_real_metrics_sha256": observed_metrics_sha,
        "p0_real_crosswalk_file_sha256": observed_file_sha,
        "registered_manifest_sha256": registered_sha,
        "rows": int(len(crosswalk)),
        "all_registered_real": True,
        "scale_fit_source_counts": scale_counts.astype(int).to_dict(),
        "scale_fit_source_balanced": True,
        "scale_fit_direction_fit_content_overlap_count": 0,
    }


def implementation_hashes() -> dict[str, str]:
    paths = (
        Path(__file__).resolve(),
        PROJECT_ROOT / "run_realonly_lpics_p0.py",
        PROJECT_ROOT / "cyclo_pilot" / "lpics.py",
        PROJECT_ROOT / "cyclo_pilot" / "lpics_features.py",
        PROJECT_ROOT / "cyclo_pilot" / "lpics_multirate.py",
        PROJECT_ROOT / "cyclo_pilot" / "lpics_nodc.py",
    )
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def representation_fingerprint_subset(
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
) -> dict[str, object]:
    """Return every frozen choice capable of changing a cached descriptor."""

    representation = p0_protocol["representation"]
    multirate = p0_protocol["matched_multirate_control"]
    descriptor_config = _section(protocol, "descriptor")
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
        "descriptor_quantiles": _value(
            descriptor_config,
            "descriptor_quantiles",
            "quantiles",
            default=p0_protocol["registered_diagnostics"]["descriptor_quantiles"],
        ),
        "descriptor_bank": "shape",
        "descriptor_kind": "raw_shape_alr_quantiles",
        "descriptor_layout": descriptor_config["layout"],
        "descriptor_quantile_method": descriptor_config["quantile_method"],
        "raw_descriptor_coordinate_standardization": False,
        "parent_p0_protocol_sha256": sha256_file(
            resolve_path(str(_parent_protocol_node(protocol)["path"]))
        ),
        "analysis_kernel_1d": multirate["analysis_kernel_1d"],
        "synthesis_kernel_1d": multirate["synthesis_kernel_1d"],
        "multirate_boundary": multirate["boundary"],
        "numeric_dtype": "float64",
    }


def descriptor_cache_identity(
    row: Mapping[str, object],
    *,
    kind: str,
    stride: int,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
    hashes: Mapping[str, str],
) -> dict[str, object]:
    if kind not in {"original", "analytic"}:
        raise ValueError("descriptor cache kind must be original or analytic")
    if int(stride) < 1:
        raise ValueError("descriptor cache stride must be positive")
    content_sha = str(row["content_sha256"]).casefold()
    if len(content_sha) != 64:
        raise ValueError("registered content SHA-256 is malformed")
    return {
        "schema": CACHE_SCHEMA,
        "content_sha256": content_sha,
        "kind": kind,
        "stride": int(stride),
        "representation": representation_fingerprint_subset(p0_protocol, protocol),
        "implementation_sha256": dict(sorted(hashes.items())),
    }


def descriptor_cache_path(
    cache_root: Path,
    identity: Mapping[str, object],
) -> Path:
    fingerprint = canonical_json_sha256(identity)
    return (
        cache_root
        / str(identity["kind"])
        / f"stride_{int(identity['stride'])}"
        / fingerprint[:2]
        / f"{identity['content_sha256']}_{fingerprint}.npz"
    )


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def descriptor_artifact_fingerprint(
    identity: Mapping[str, object],
    descriptors: np.ndarray,
    invalid_by_band: np.ndarray,
    total_by_band: np.ndarray,
) -> str:
    return canonical_json_sha256(
        {
            "identity_sha256": canonical_json_sha256(identity),
            "descriptors_sha256": _array_sha256(descriptors),
            "invalid_by_band_sha256": _array_sha256(invalid_by_band),
            "total_by_band_sha256": _array_sha256(total_by_band),
        }
    )


def _validate_descriptor_artifact(
    *,
    identity: Mapping[str, object],
    observed_identity: Mapping[str, object],
    descriptors: np.ndarray,
    invalid_by_band: np.ndarray,
    total_by_band: np.ndarray,
    fingerprint: str,
) -> dict[str, np.ndarray]:
    if canonical_json_sha256(identity) != canonical_json_sha256(observed_identity):
        raise RuntimeError("descriptor cache identity mismatch")
    kind = str(identity["kind"])
    expected_descriptor_shape = (90,) if kind == "original" else (6, 90)
    expected_audit_shape = (9,) if kind == "original" else (6, 9)
    descriptor_values = np.asarray(descriptors, dtype=np.float64)
    invalid_values = np.asarray(invalid_by_band, dtype=np.int64)
    total_values = np.asarray(total_by_band, dtype=np.int64)
    if descriptor_values.shape != expected_descriptor_shape:
        raise RuntimeError("descriptor cache has the wrong descriptor shape")
    if invalid_values.shape != expected_audit_shape or total_values.shape != expected_audit_shape:
        raise RuntimeError("descriptor cache has the wrong audit shape")
    if not np.all(np.isfinite(descriptor_values)):
        raise RuntimeError("descriptor cache contains non-finite values")
    if np.any(invalid_values < 0) or np.any(total_values <= 0) or np.any(invalid_values > total_values):
        raise RuntimeError("descriptor cache invalid counts are inconsistent")
    expected_fingerprint = descriptor_artifact_fingerprint(
        identity,
        descriptor_values,
        invalid_values,
        total_values,
    )
    if str(fingerprint) != expected_fingerprint:
        raise RuntimeError("descriptor cache payload fingerprint mismatch")
    return {
        "descriptors": descriptor_values,
        "invalid_by_band": invalid_values,
        "total_by_band": total_values,
    }


def load_descriptor_artifact(
    path: Path,
    identity: Mapping[str, object],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "identity_json",
            "identity_sha256",
            "descriptors",
            "invalid_by_band",
            "total_by_band",
            "artifact_fingerprint",
        }
        if not required.issubset(archive.files):
            raise RuntimeError("descriptor cache is incomplete")
        identity_json = str(np.asarray(archive["identity_json"]).item())
        observed_identity = json.loads(identity_json)
        observed_identity_sha = str(np.asarray(archive["identity_sha256"]).item())
        if observed_identity_sha != canonical_json_sha256(observed_identity):
            raise RuntimeError("descriptor cache identity fingerprint mismatch")
        return _validate_descriptor_artifact(
            identity=identity,
            observed_identity=observed_identity,
            descriptors=archive["descriptors"],
            invalid_by_band=archive["invalid_by_band"],
            total_by_band=archive["total_by_band"],
            fingerprint=str(np.asarray(archive["artifact_fingerprint"]).item()),
        )


def save_descriptor_artifact_atomic(
    path: Path,
    identity: Mapping[str, object],
    descriptors: np.ndarray,
    invalid_by_band: np.ndarray,
    total_by_band: np.ndarray,
) -> None:
    validated = _validate_descriptor_artifact(
        identity=identity,
        observed_identity=identity,
        descriptors=descriptors,
        invalid_by_band=invalid_by_band,
        total_by_band=total_by_band,
        fingerprint=descriptor_artifact_fingerprint(
            identity,
            np.asarray(descriptors),
            np.asarray(invalid_by_band),
            np.asarray(total_by_band),
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    fingerprint = descriptor_artifact_fingerprint(
        identity,
        validated["descriptors"],
        validated["invalid_by_band"],
        validated["total_by_band"],
    )
    try:
        np.savez_compressed(
            temporary,
            identity_json=np.asarray(
                json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
            ),
            identity_sha256=np.asarray(canonical_json_sha256(identity)),
            descriptors=validated["descriptors"],
            invalid_by_band=validated["invalid_by_band"],
            total_by_band=validated["total_by_band"],
            artifact_fingerprint=np.asarray(fingerprint),
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _compute_descriptor_artifact(
    row: Mapping[str, object],
    *,
    kind: str,
    stride: int,
    cits_cache_root: Path,
    p0_protocol: Mapping[str, object],
) -> dict[str, np.ndarray]:
    residual = p0.load_residual(row, cits_cache_root)
    if kind == "original":
        fields = (p0.original_field(residual, p0_protocol, stride=stride),)
    elif kind == "analytic":
        original, direct, reconstructed = p0.analytic_fields(
            residual,
            p0_protocol,
            stride=stride,
        )
        fields = (original, direct) + reconstructed
    else:
        raise ValueError("descriptor artifact kind must be original or analytic")
    descriptors = np.stack(
        [p0.descriptor(field, p0_protocol).shape for field in fields],
        axis=0,
    )
    invalid_rows = []
    total_rows = []
    for field in fields:
        invalid, total = p0.field_invalid_counts(field)
        invalid_rows.append(invalid)
        total_rows.append(total)
    if kind == "original":
        descriptors = descriptors[0]
        invalid_by_band = invalid_rows[0]
        total_by_band = total_rows[0]
    else:
        invalid_by_band = np.stack(invalid_rows)
        total_by_band = np.stack(total_rows)
    return {
        "descriptors": np.asarray(descriptors, dtype=np.float64),
        "invalid_by_band": np.asarray(invalid_by_band, dtype=np.int64),
        "total_by_band": np.asarray(total_by_band, dtype=np.int64),
    }


def get_descriptor_artifact(
    row: Mapping[str, object],
    *,
    kind: str,
    stride: int,
    descriptor_cache_root: Path,
    cits_cache_root: Path,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
    hashes: Mapping[str, str],
) -> tuple[dict[str, np.ndarray], bool]:
    identity = descriptor_cache_identity(
        row,
        kind=kind,
        stride=stride,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
    )
    path = descriptor_cache_path(descriptor_cache_root, identity)
    if path.exists():
        try:
            return load_descriptor_artifact(path, identity), True
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
            # A stale or interrupted cache never changes the experiment.  It
            # is deterministically recomputed and atomically replaced.
            pass
    artifact = _compute_descriptor_artifact(
        row,
        kind=kind,
        stride=stride,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
    )
    save_descriptor_artifact_atomic(path, identity, **artifact)
    return artifact, False


def _audit_from_counts(invalid: np.ndarray, total: np.ndarray) -> dict[str, object]:
    invalid_values = np.asarray(invalid, dtype=np.int64)
    total_values = np.asarray(total, dtype=np.int64)
    collapsed_invalid = invalid_values.reshape(-1, 9).sum(axis=0)
    collapsed_total = total_values.reshape(-1, 9).sum(axis=0)
    return {
        "invalid_by_band": collapsed_invalid.tolist(),
        "total_by_band": collapsed_total.tolist(),
        "invalid_ratio_by_band": (collapsed_invalid / collapsed_total).tolist(),
        "overall_invalid_ratio": float(np.sum(collapsed_invalid) / np.sum(collapsed_total)),
    }


def collect_descriptors(
    rows: pd.DataFrame,
    *,
    kind: str,
    stride: int,
    descriptor_cache_root: Path,
    cits_cache_root: Path,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
    hashes: Mapping[str, str],
    stage: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    descriptors: list[np.ndarray] = []
    invalid: list[np.ndarray] = []
    total: list[np.ndarray] = []
    hits = 0
    records = rows.to_dict("records")
    started = time.perf_counter()
    for index, row in enumerate(records, 1):
        artifact, hit = get_descriptor_artifact(
            row,
            kind=kind,
            stride=stride,
            descriptor_cache_root=descriptor_cache_root,
            cits_cache_root=cits_cache_root,
            p0_protocol=p0_protocol,
            protocol=protocol,
            hashes=hashes,
        )
        hits += int(hit)
        descriptors.append(artifact["descriptors"])
        invalid.append(artifact["invalid_by_band"])
        total.append(artifact["total_by_band"])
        if index % 16 == 0 or index == len(records):
            print(f"  {stage}: {index}/{len(records)} (cache hits {hits})", flush=True)
    if not descriptors:
        raise RuntimeError(f"{stage} received no registered-real rows")
    audit = _audit_from_counts(np.stack(invalid), np.stack(total))
    audit.update(
        {
            "images": len(records),
            "kind": kind,
            "stride": int(stride),
            "cache_hits": hits,
            "cache_misses": len(records) - hits,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    return (
        np.stack(descriptors),
        rows["source"].astype(str).to_numpy(),
        audit,
    )


def _nodc_config(protocol: Mapping[str, object]) -> Mapping[str, object]:
    return _section(protocol, "nuisance_span")


def fit_whitener_from_scale(
    descriptors: np.ndarray,
    protocol: Mapping[str, object],
) -> DescriptorWhitener:
    config = _section(protocol, "real_whitener")
    return fit_descriptor_whitener(
        descriptors,
        covariance_shrinkage=float(
            _value(config, "trace_preserving_shrinkage_rho")
        ),
        covariance_trace_minimum=float(
            _value(config, "covariance_trace_minimum", "trace_minimum")
        ),
    )


def fit_nodc(
    whitener: DescriptorWhitener,
    analytic_descriptors: np.ndarray,
    source_labels: np.ndarray,
    protocol: Mapping[str, object],
    *,
    expected_source_count: int,
) -> NuisanceOrthogonalContrast:
    config = _nodc_config(protocol)
    values = np.asarray(analytic_descriptors, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (6, 90):
        raise RuntimeError("analytic descriptor tensor must have shape [n,6,90]")
    return fit_nuisance_orthogonal_contrast(
        whitener,
        values[:, 0],
        values[:, 1],
        values[:, 2:],
        source_labels,
        expected_source_count=expected_source_count,
        effect_norm_tolerance=float(
            _value(config, "effect_norm_tolerance", "minimum_effect_norm")
        ),
    )


def model_audit(model: NuisanceOrthogonalContrast) -> dict[str, object]:
    valid_retention = model.retention[model.raw_effect_valid]
    valid_common_cosine = model.common_cosine[model.projected_effect_valid]
    valid_loo = model.leave_one_cell_out_cosine[model.leave_one_cell_out_valid]
    valid_orthogonality = model.nuisance_orthogonality_error[
        model.projected_effect_valid
    ]
    cells = []
    for source_index, source in enumerate(model.source_order):
        for phase_index, phase in enumerate(PHASE_NAMES):
            cells.append(
                {
                    "source": str(source),
                    "phase": phase,
                    "raw_alias_norm": float(model.raw_alias_norms[source_index, phase_index]),
                    "projected_alias_norm": float(
                        model.projected_alias_norms[source_index, phase_index]
                    ),
                    "retention": float(model.retention[source_index, phase_index]),
                    "common_cosine": float(
                        model.common_cosine[source_index, phase_index]
                    ),
                    "leave_one_cell_out_cosine": float(
                        model.leave_one_cell_out_cosine[source_index, phase_index]
                    ),
                    "nuisance_orthogonality_error": float(
                        model.nuisance_orthogonality_error[
                            source_index, phase_index
                        ]
                    ),
                    "raw_effect_valid": bool(
                        model.raw_effect_valid[source_index, phase_index]
                    ),
                    "projected_effect_valid": bool(
                        model.projected_effect_valid[source_index, phase_index]
                    ),
                    "leave_one_cell_out_valid": bool(
                        model.leave_one_cell_out_valid[source_index, phase_index]
                    ),
                }
            )
    return {
        "descriptor_kind": "raw_shape_alr_quantiles",
        "descriptor_dimension": 90,
        "coordinate_standardization": False,
        "source_order": list(map(str, model.source_order)),
        "source_counts": model.source_counts.tolist(),
        "nuisance_rank": int(model.nuisance_rank),
        "nuisance_rank_threshold": float(model.nuisance_rank_threshold),
        "nuisance_singular_values": model.nuisance_singular_values.tolist(),
        "source_loss_norms": model.source_loss_norms.tolist(),
        "raw_alias_norms": model.raw_alias_norms.tolist(),
        "projected_alias_norms": model.projected_alias_norms.tolist(),
        "retention": model.retention.tolist(),
        "minimum_retention": float(np.min(valid_retention)) if valid_retention.size else None,
        "common_cosine": model.common_cosine.tolist(),
        "minimum_common_cosine": (
            float(np.min(valid_common_cosine)) if valid_common_cosine.size else None
        ),
        "leave_one_cell_out_cosine": model.leave_one_cell_out_cosine.tolist(),
        "leave_one_cell_out_valid": model.leave_one_cell_out_valid.tolist(),
        "minimum_leave_one_cell_out_cosine": (
            float(np.min(valid_loo)) if valid_loo.size else None
        ),
        "nuisance_orthogonality_error": model.nuisance_orthogonality_error.tolist(),
        "maximum_nuisance_orthogonality_error": (
            float(np.max(valid_orthogonality)) if valid_orthogonality.size else 0.0
        ),
        "all_raw_effects_valid": bool(np.all(model.raw_effect_valid)),
        "all_projected_effects_valid": bool(np.all(model.projected_effect_valid)),
        "all_leave_one_cell_out_valid": bool(np.all(model.leave_one_cell_out_valid)),
        "common_effect_norm": float(model.common_effect_norm),
        "source_phase_cells": cells,
    }


def direction_gate(
    audit: Mapping[str, object],
    protocol: Mapping[str, object],
) -> dict[str, object]:
    minimum_retention = float(
        protocol["alias_direction"][
            "minimum_retention_each_of_20_source_phase_cells"
        ]
    )
    minimum_loo = float(
        protocol["direction_stability_gate"][
            "minimum_leave_one_cell_out_cosine_each_cell"
        ]
    )
    maximum_orthogonality = float(
        protocol["nuisance_span"][
            "maximum_absolute_projector_orthogonality_error"
        ]
    )
    observed_retention = audit.get("minimum_retention")
    observed_loo = audit.get("minimum_leave_one_cell_out_cosine")
    observed_orthogonality = float(audit["maximum_nuisance_orthogonality_error"])
    passed = bool(
        audit["all_raw_effects_valid"]
        and audit["all_projected_effects_valid"]
        and audit["all_leave_one_cell_out_valid"]
        and observed_retention is not None
        and float(observed_retention) >= minimum_retention
        and observed_loo is not None
        and float(observed_loo) >= minimum_loo
        and observed_orthogonality <= maximum_orthogonality
    )
    return {
        "minimum_retention": observed_retention,
        "required_minimum_retention": minimum_retention,
        "minimum_leave_one_cell_out_cosine": observed_loo,
        "required_minimum_leave_one_cell_out_cosine": minimum_loo,
        "maximum_nuisance_orthogonality_error": observed_orthogonality,
        "required_maximum_nuisance_orthogonality_error": maximum_orthogonality,
        "all_raw_effects_valid": bool(audit["all_raw_effects_valid"]),
        "all_projected_effects_valid": bool(audit["all_projected_effects_valid"]),
        "all_leave_one_cell_out_valid": bool(
            audit["all_leave_one_cell_out_valid"]
        ),
        "passed": passed,
    }


def score_analytic_frame(
    rows: pd.DataFrame,
    descriptors: np.ndarray,
    model: NuisanceOrthogonalContrast,
) -> pd.DataFrame:
    scores = np.asarray(model.score(descriptors), dtype=np.float64)
    records: list[dict[str, object]] = []
    for index, row in enumerate(rows.to_dict("records")):
        output: dict[str, object] = {
            "path": str(row["path"]),
            "content_sha256": str(row["content_sha256"]),
            "source": str(row["source"]),
        }
        for name, value in zip(VIEW_NAMES, scores[index]):
            output[name] = float(value)
        records.append(output)
    return pd.DataFrame.from_records(records)


def independent_effect_alignment(
    model: NuisanceOrthogonalContrast,
    descriptors: np.ndarray,
    labels: np.ndarray,
) -> dict[str, object]:
    values = np.asarray(descriptors, dtype=np.float64)
    sources = tuple(map(str, model.source_order))
    white = model.whitener.transform(values)
    effects = np.stack(
        [
            np.mean(
                white[np.asarray(labels).astype(str) == source, 2:]
                - white[np.asarray(labels).astype(str) == source, 1, None, :],
                axis=0,
            )
            for source in sources
        ]
    )
    projected = model.project_whitened(effects)
    norms = np.linalg.norm(projected, axis=-1)
    tolerance = float(model.effect_norm_tolerance)
    valid = norms > tolerance
    cosine = np.zeros_like(norms)
    np.divide(
        np.einsum("spd,d->sp", projected, model.common_direction, optimize=True),
        norms,
        out=cosine,
        where=valid,
    )
    cosine = np.clip(cosine, -1.0, 1.0)
    if model.nuisance_rank:
        orthogonality = np.max(
            np.abs(
                np.einsum(
                    "spd,kd->spk",
                    projected,
                    model.nuisance_basis,
                    optimize=True,
                )
            ),
            axis=-1,
        ) / np.maximum(norms, tolerance)
    else:
        orthogonality = np.zeros_like(norms)
    valid_values = cosine[valid]
    return {
        "source_order": list(sources),
        "projected_effect_norms": norms.tolist(),
        "source_phase_cosine": cosine.tolist(),
        "effect_valid": valid.tolist(),
        "minimum_source_phase_cosine": (
            float(np.min(valid_values)) if valid_values.size else None
        ),
        "maximum_nuisance_orthogonality_error": float(np.max(orthogonality)),
    }


def fit_and_evaluate_loso(
    scale_descriptors: np.ndarray,
    scale_labels: np.ndarray,
    direction_descriptors: np.ndarray,
    direction_labels: np.ndarray,
    gate_descriptors: np.ndarray,
    gate_labels: np.ndarray,
    protocol: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows: list[dict[str, object]] = []
    source_summaries: dict[str, object] = {}
    sources = tuple(map(str, protocol["data"]["sources"]))
    scale_labels_text = np.asarray(scale_labels).astype(str)
    direction_labels_text = np.asarray(direction_labels).astype(str)
    gate_labels_text = np.asarray(gate_labels).astype(str)
    for held_source in sources:
        scale_keep = scale_labels_text != held_source
        direction_keep = direction_labels_text != held_source
        held_gate = gate_labels_text == held_source
        whitener = fit_whitener_from_scale(scale_descriptors[scale_keep], protocol)
        model = fit_nodc(
            whitener,
            direction_descriptors[direction_keep],
            direction_labels_text[direction_keep],
            protocol,
            expected_source_count=len(sources) - 1,
        )
        held_direction = direction_descriptors[~direction_keep]
        held_values = gate_descriptors[held_gate]
        held_scores = model.score(held_values)
        # Protocol separation: held direction-fit images audit transfer of the
        # effect direction, while held intervention-gate images audit paired
        # score wins.  Neither set participates in fold fitting.
        white_direction = model.whitener.transform(held_direction)
        effects = np.mean(
            white_direction[:, 2:] - white_direction[:, 1, None, :],
            axis=0,
        )
        projected = model.project_whitened(effects)
        norms = np.linalg.norm(projected, axis=-1)
        valid = norms > model.effect_norm_tolerance
        cosine = np.zeros(4, dtype=np.float64)
        np.divide(
            projected @ model.common_direction,
            norms,
            out=cosine,
            where=valid,
        )
        win_rates = np.asarray(
            [
                paired_win_rate(held_scores[:, phase + 2], held_scores[:, 1])
                for phase in range(4)
            ],
            dtype=np.float64,
        )
        for phase_index, phase_name in enumerate(PHASE_NAMES):
            rows.append(
                {
                    "held_source": held_source,
                    "phase": phase_name,
                    "projected_effect_norm": float(norms[phase_index]),
                    "effect_valid": bool(valid[phase_index]),
                    "cosine": float(np.clip(cosine[phase_index], -1.0, 1.0)),
                    "paired_win_rate": float(win_rates[phase_index]),
                }
            )
        source_summaries[held_source] = {
            "training_sources": [source for source in sources if source != held_source],
            "whitener_fit_images": int(np.sum(scale_keep)),
            "direction_fit_images": int(np.sum(direction_keep)),
            "held_direction_audit_images": int(np.sum(~direction_keep)),
            "gate_images": int(np.sum(held_gate)),
            "nuisance_rank": int(model.nuisance_rank),
            "minimum_cosine": float(np.min(cosine[valid])) if np.any(valid) else None,
            "minimum_paired_win_rate": float(np.min(win_rates)),
            "held_source_excluded_from_all_fitting": True,
        }
    frame = pd.DataFrame.from_records(rows)
    config = _section(protocol, "loso_gate")
    minimum_cosine = float(
        _value(config, "minimum_held_source_phase_cosine", "minimum_cosine")
    )
    minimum_win = float(
        _value(
            config,
            "minimum_held_source_phase_paired_win_rate",
        )
    )
    all_valid = bool(frame["effect_valid"].all())
    observed_cosine = float(frame["cosine"].min()) if len(frame) else None
    observed_win = float(frame["paired_win_rate"].min()) if len(frame) else None
    summary = {
        "folds": source_summaries,
        "all_effects_valid": all_valid,
        "minimum_held_source_phase_cosine": observed_cosine,
        "required_minimum_held_source_phase_cosine": minimum_cosine,
        "minimum_paired_win_rate": observed_win,
        "required_minimum_paired_win_rate": minimum_win,
        "passed": bool(
            all_valid
            and observed_cosine is not None
            and observed_cosine >= minimum_cosine
            and observed_win is not None
            and observed_win >= minimum_win
        ),
    }
    return frame, summary


def mechanism_gate(
    score_frame: pd.DataFrame,
    descriptors: np.ndarray,
    labels: np.ndarray,
    model: NuisanceOrthogonalContrast,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
) -> dict[str, object]:
    config = _section(protocol, "independent_mechanism_gate")
    p0_gate = {
        "minimum_alias_auc_each_phase": config["minimum_alias_auc_each_phase"],
        "minimum_alias_auc_minus_generic_lowpass": config[
            "minimum_alias_auc_minus_generic_lowpass"
        ],
        "maximum_median_direct_shift_over_alias_shift": config[
            "maximum_movement_ratio"
        ],
        "minimum_paired_win_rate_each_source_phase": config[
            "minimum_paired_win_rate_each_source_phase"
        ],
    }
    summary = p0.mechanism_summary(
        score_frame,
        tuple(map(str, p0_protocol["data"]["sources"])),
        p0_gate,
    )
    alignment = independent_effect_alignment(model, descriptors, labels)
    # This is a registered audit, not an additional mechanism gate.  P0b's
    # independent hard gate is exactly the score geometry above.
    alignment["gate_role"] = "diagnostic_only"
    return {
        "score_mechanism": summary,
        "independent_effect_alignment": alignment,
        "passed": bool(summary["passed"]),
    }


def translation_audit(
    rows: pd.DataFrame,
    cits_cache_root: Path,
    p0_protocol: Mapping[str, object],
    protocol: Mapping[str, object],
    model: NuisanceOrthogonalContrast,
) -> tuple[pd.DataFrame, dict[str, object]]:
    config = protocol["numerical_gate"]
    border = int(p0_protocol["representation"]["central_border_crop_each_side"])
    differences: list[float] = []
    records: list[dict[str, object]] = []
    for source in p0_protocol["data"]["sources"]:
        subset = rows.loc[rows["source"].astype(str).eq(str(source))].head(2)
        for row in subset.to_dict("records"):
            analysis = p0.central_crop(
                p0.standardize_residual(
                    p0.load_residual(row, cits_cache_root),
                    p0_protocol,
                ),
                border,
            )
            field = p0.field_from_analysis_maps(analysis, p0_protocol, stride=1)
            baseline = float(model.score(p0.descriptor(field, p0_protocol).shape))
            for shift in config["translation_shifts_yx"]:
                shift_yx = tuple(map(int, shift))
                shifted = np.roll(analysis, shift=shift_yx, axis=(1, 2))
                shifted_field = p0.field_from_analysis_maps(
                    shifted,
                    p0_protocol,
                    stride=1,
                )
                shifted_score = float(
                    model.score(p0.descriptor(shifted_field, p0_protocol).shape)
                )
                difference = abs(shifted_score - baseline)
                differences.append(difference)
                records.append(
                    {
                        "source": str(source),
                        "content_sha256": str(row["content_sha256"]),
                        "shift_y": shift_yx[0],
                        "shift_x": shift_yx[1],
                        "baseline_score": baseline,
                        "shifted_score": shifted_score,
                        "absolute_difference": difference,
                    }
                )
    maximum = float(max(differences, default=float("inf")))
    tolerance = float(config["maximum_absolute_passive_score_difference"])
    return pd.DataFrame.from_records(records), {
        "maximum_absolute_score_difference": maximum,
        "tolerance": tolerance,
        "passed": maximum <= tolerance,
    }


def score_original_frame(
    rows: pd.DataFrame,
    descriptors: np.ndarray,
    model: NuisanceOrthogonalContrast,
) -> pd.DataFrame:
    scores = np.asarray(model.score(descriptors), dtype=np.float64)
    frame = rows[["path", "content_sha256", "source", "lpics_role"]].copy()
    frame = frame.rename(columns={"lpics_role": "role"})
    frame["score"] = scores
    return frame


def calibrate_threshold(
    frame: pd.DataFrame,
    protocol: Mapping[str, object],
) -> dict[str, object]:
    config = protocol["threshold"]
    quantile = float(config["source_quantile"])
    by_source = {
        str(source): fixed_higher_quantile(
            frame.loc[frame["source"].astype(str).eq(str(source)), "score"].to_numpy(),
            quantile=quantile,
        )
        for source in protocol["data"]["sources"]
    }
    return {
        "source_quantiles": by_source,
        "fixed_threshold": float(max(by_source.values())),
        "quantile": quantile,
        "quantile_method": "higher",
    }


def heldout_real_gate(
    frame: pd.DataFrame,
    threshold: float,
    protocol: Mapping[str, object],
) -> dict[str, object]:
    by_source = {
        str(source): float(
            np.mean(
                frame.loc[
                    frame["source"].astype(str).eq(str(source)), "score"
                ].to_numpy(dtype=np.float64)
                > threshold
            )
        )
        for source in protocol["data"]["sources"]
    }
    macro = float(np.mean(list(by_source.values())))
    config = protocol["heldout_real_gate"]
    passed = bool(
        macro <= float(config["source_macro_fpr_at_most"])
        and max(by_source.values()) <= float(config["each_source_fpr_at_most"])
    )
    return {
        "source_fpr": by_source,
        "source_macro_fpr": macro,
        "fixed_threshold": float(threshold),
        "passed": passed,
    }


def save_model(
    path: Path,
    model: NuisanceOrthogonalContrast,
    *,
    protocol_sha256: str,
    parent_protocol_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            protocol_sha256=np.asarray(protocol_sha256),
            parent_protocol_sha256=np.asarray(parent_protocol_sha256),
            source_order=np.asarray(model.source_order),
            whitener_center=model.whitener.center,
            whitener_empirical_covariance=model.whitener.empirical_covariance,
            whitener_regularized_covariance=model.whitener.regularized_covariance,
            whitening_matrix=model.whitener.whitening_matrix,
            covariance_shrinkage=np.asarray(model.whitener.covariance_shrinkage),
            covariance_trace_minimum=np.asarray(
                model.whitener.covariance_trace_minimum
            ),
            source_loss_effects=model.source_loss_effects,
            unit_source_loss_effects=model.unit_source_loss_effects,
            nuisance_basis=model.nuisance_basis,
            nuisance_singular_values=model.nuisance_singular_values,
            nuisance_rank=np.asarray(model.nuisance_rank),
            raw_alias_effects=model.raw_alias_effects,
            projected_alias_effects=model.projected_alias_effects,
            unit_projected_alias_effects=model.unit_projected_alias_effects,
            retention=model.retention,
            common_cosine=model.common_cosine,
            leave_one_cell_out_cosine=model.leave_one_cell_out_cosine,
            nuisance_orthogonality_error=model.nuisance_orthogonality_error,
            common_direction=model.common_direction,
            common_effect_norm=np.asarray(model.common_effect_norm),
            effect_norm_tolerance=np.asarray(model.effect_norm_tolerance),
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_report(path: Path, metrics: Mapping[str, object]) -> None:
    direction = metrics.get("direction_gate", {})
    mechanism = metrics.get("mechanism_gate", {})
    score_mechanism = (
        mechanism.get("score_mechanism", {}) if isinstance(mechanism, Mapping) else {}
    )
    loso = metrics.get("loso_gate", {})
    heldout = metrics.get("heldout_real_gate")
    lines = [
        "# LPICS P0b real-only nuisance-orthogonal descriptor report",
        "",
        f"P0b result: **{'PASS' if metrics.get('passed') else 'FAIL'}**.",
        "",
        f"Direction geometry gate: `{direction.get('passed', False)}`.",
        f"Independent mechanism gate: `{mechanism.get('passed', False)}`.",
        f"Five-fold source-held-out gate: `{loso.get('passed', False)}`.",
        f"Numerical gate: `{metrics.get('numerical_gate', {}).get('passed', False)}`.",
        f"Translation gate: `{metrics.get('translation_gate', {}).get('passed', False)}`.",
        "",
        f"Minimum retained alias fraction: {direction.get('minimum_retention')}",
        "Minimum leave-one-cell-out direction cosine: "
        f"{direction.get('minimum_leave_one_cell_out_cosine')}",
        "Maximum nuisance orthogonality error: "
        f"{direction.get('maximum_nuisance_orthogonality_error')}",
        f"Minimum independent phase AUROC: {score_mechanism.get('minimum_alias_auc')}",
        "Minimum independent alias-minus-generic-LP margin: "
        f"{score_mechanism.get('minimum_alias_auc_minus_generic_lowpass')}",
        f"Minimum LOSO cosine: {loso.get('minimum_held_source_phase_cosine')}",
        f"Minimum LOSO paired win: {loso.get('minimum_paired_win_rate')}",
    ]
    if heldout is not None:
        lines.extend(
            [
                "",
                f"Held-out real gate: `{heldout.get('passed', False)}`.",
                f"Source-macro FPR: {heldout.get('source_macro_fpr')}",
            ]
        )
    lines.extend(
        [
            "",
            "This runner accessed registered real residuals and deterministic matched surrogates only.",
            "Threshold calibration was deferred unless every pre-threshold gate passed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _role_rows(crosswalk: pd.DataFrame, role: str) -> pd.DataFrame:
    selected = crosswalk.loc[crosswalk["lpics_role"].astype(str).eq(role)]
    if selected.empty:
        raise RuntimeError(f"registered real crosswalk has no {role} rows")
    return selected.reset_index(drop=True)


def run(protocol_path: Path, output: Path) -> dict[str, object]:
    protocol, p0_protocol, parent_protocol_path = load_protocol(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    parent_protocol_sha = sha256_file(parent_protocol_path)
    hashes = implementation_hashes()
    output.mkdir(parents=True, exist_ok=True)
    descriptor_cache_root = output / "cache_descriptors"
    crosswalk = p0.load_real_crosswalk(p0_protocol)
    parent_audit = verify_registered_real_parent_artifacts(protocol, crosswalk)
    crosswalk.to_csv(output / "real_crosswalk.csv", index=False)
    cits_cache_root = resolve_path(p0_protocol["parents"]["cits_cache"])
    sources = tuple(map(str, p0_protocol["data"]["sources"]))

    metrics: dict[str, object] = {
        "protocol_sha256": protocol_sha,
        "parent_p0_protocol_sha256": parent_protocol_sha,
        "runner_sha256": sha256_file(Path(__file__)),
        "implementation_sha256": hashes,
        "crosswalk": {
            "rows": int(len(crosswalk)),
            "sources": crosswalk.groupby("source").size().astype(int).to_dict(),
            "roles": crosswalk.groupby("lpics_role").size().astype(int).to_dict(),
            "manifest_sha256": canonical_json_sha256(
                crosswalk[
                    ["content_sha256", "source", "lpics_role", "cits_role"]
                ].to_dict("records")
            ),
            "all_registered_real": True,
        },
        "external_or_generator_access_count": 0,
        "registered_parent_audit": parent_audit,
        "frozen_constants": {
            "descriptor_kind": "raw_shape_alr_quantiles",
            "descriptor_dimension": 90,
            "coordinate_standardization": False,
            "whitener_covariance_shrinkage": 0.2,
            "covariance_trace_minimum": 1e-12,
            "effect_norm_tolerance": 1e-12,
            "full_source_count": 5,
        },
    }

    direction_rows = _role_rows(crosswalk, "direction_fit")
    first_residual = p0.load_residual(direction_rows.iloc[0].to_dict(), cits_cache_root)
    metrics["analytic_identity"] = p0.analytic_identity_audit(
        first_residual,
        p0_protocol,
    )
    if not metrics["analytic_identity"]["passed"]:
        metrics["passed"] = False
        metrics["threshold_and_heldout_deferred"] = True
        write_json(output / "real_only_metrics.json", metrics)
        write_report(output / "report.md", metrics)
        return metrics

    scale_rows = _role_rows(crosswalk, "scale_fit")
    strides = protocol["descriptor"]["spatial_stride_on_coarse_grid"]
    print("Extracting/fetching scale-fit original descriptors...", flush=True)
    scale_descriptors, scale_labels, scale_audit = collect_descriptors(
        scale_rows,
        kind="original",
        stride=int(strides["scale_fit_original"]),
        descriptor_cache_root=descriptor_cache_root,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
        stage="scale fit descriptors",
    )
    whitener = fit_whitener_from_scale(scale_descriptors, protocol)
    metrics["scale_fit"] = {
        **scale_audit,
        "descriptor_dimension": int(whitener.descriptor_dimension),
        "covariance_trace": float(np.trace(whitener.empirical_covariance)),
        "regularized_minimum_eigenvalue": float(
            np.min(np.linalg.eigvalsh(whitener.regularized_covariance))
        ),
        "covariance_shrinkage": float(whitener.covariance_shrinkage),
    }

    print("Extracting/fetching direction-fit analytic descriptors...", flush=True)
    direction_descriptors, direction_labels, direction_cache_audit = collect_descriptors(
        direction_rows,
        kind="analytic",
        stride=int(strides["direction_fit_x_B_R"]),
        descriptor_cache_root=descriptor_cache_root,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
        stage="direction fit descriptors",
    )
    model = fit_nodc(
        whitener,
        direction_descriptors,
        direction_labels,
        protocol,
        expected_source_count=len(sources),
    )
    model_details = model_audit(model)
    metrics["direction_fit"] = {**direction_cache_audit, **model_details}
    metrics["direction_gate"] = direction_gate(model_details, protocol)
    save_model(
        output / "lpics_nodc_model.npz",
        model,
        protocol_sha256=protocol_sha,
        parent_protocol_sha256=parent_protocol_sha,
    )

    gate_rows = _role_rows(crosswalk, "intervention_gate")
    print("Running independent dense mechanism gate...", flush=True)
    gate_descriptors, gate_labels, gate_cache_audit = collect_descriptors(
        gate_rows,
        kind="analytic",
        stride=int(strides["intervention_gate_x_B_R"]),
        descriptor_cache_root=descriptor_cache_root,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
        stage="independent mechanism descriptors",
    )
    gate_frame = score_analytic_frame(gate_rows, gate_descriptors, model)
    gate_frame.to_csv(output / "mechanism_gate_scores.csv", index=False)
    metrics["mechanism_gate"] = mechanism_gate(
        gate_frame,
        gate_descriptors,
        gate_labels,
        model,
        p0_protocol,
        protocol,
    )
    metrics["intervention_gate_descriptor_audit"] = gate_cache_audit

    print("Running five complete source-held-out refits...", flush=True)
    loso_frame, loso_summary = fit_and_evaluate_loso(
        scale_descriptors,
        scale_labels,
        direction_descriptors,
        direction_labels,
        gate_descriptors,
        gate_labels,
        protocol,
    )
    loso_frame.to_csv(output / "loso_source_phase_gate.csv", index=False)
    metrics["loso_gate"] = loso_summary

    numerical_protocol = dict(p0_protocol)
    numerical_protocol["numerical_gate"] = protocol["numerical_gate"]
    metrics["numerical_gate"] = p0.numerical_gate(
        numerical_protocol,
        scale_audit,
        direction_cache_audit,
        gate_cache_audit,
    )

    predictor_rows = _role_rows(crosswalk, "predictor_gate")
    print("Auditing actual one-pixel translation...", flush=True)
    translation_frame, translation = translation_audit(
        predictor_rows,
        cits_cache_root,
        p0_protocol,
        protocol,
        model,
    )
    translation_frame.to_csv(output / "translation_audit.csv", index=False)
    metrics["translation_gate"] = translation

    pre_threshold_pass = bool(
        metrics["direction_gate"]["passed"]
        and metrics["mechanism_gate"]["passed"]
        and metrics["loso_gate"]["passed"]
        and metrics["numerical_gate"]["passed"]
        and metrics["translation_gate"]["passed"]
    )
    if not pre_threshold_pass:
        metrics["passed"] = False
        metrics["threshold_and_heldout_deferred"] = True
        metrics["later_evaluation_unlock_allowed"] = False
        write_json(output / "real_only_metrics.json", metrics)
        write_report(output / "report.md", metrics)
        return metrics

    print("Calibrating the frozen internal-real threshold...", flush=True)
    reference_rows = _role_rows(crosswalk, "reference_fit")
    reference_descriptors, _, reference_audit = collect_descriptors(
        reference_rows,
        kind="original",
        stride=int(strides["reference_fit_original"]),
        descriptor_cache_root=descriptor_cache_root,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
        stage="threshold calibration descriptors",
    )
    reference_frame = score_original_frame(reference_rows, reference_descriptors, model)
    reference_frame.to_csv(output / "threshold_calibration_scores.csv", index=False)
    threshold = calibrate_threshold(reference_frame, protocol)
    metrics["threshold"] = threshold
    metrics["reference_fit_descriptor_audit"] = reference_audit

    print("Running held-out internal-real FPR gate...", flush=True)
    predictor_descriptors, _, predictor_audit = collect_descriptors(
        predictor_rows,
        kind="original",
        stride=int(strides["predictor_gate_original_and_translation"]),
        descriptor_cache_root=descriptor_cache_root,
        cits_cache_root=cits_cache_root,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
        stage="heldout real descriptors",
    )
    predictor_frame = score_original_frame(predictor_rows, predictor_descriptors, model)
    predictor_frame.to_csv(output / "heldout_real_scores.csv", index=False)
    metrics["predictor_gate_descriptor_audit"] = predictor_audit
    metrics["heldout_real_gate"] = heldout_real_gate(
        predictor_frame,
        float(threshold["fixed_threshold"]),
        protocol,
    )
    metrics["passed"] = bool(metrics["heldout_real_gate"]["passed"])
    metrics["later_evaluation_unlock_allowed"] = bool(metrics["passed"])
    write_json(output / "real_only_metrics.json", metrics)
    write_report(output / "report.md", metrics)
    return metrics


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    metrics = run(arguments.protocol.resolve(), arguments.output.resolve())
    print(json.dumps({"passed": metrics.get("passed", False)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
