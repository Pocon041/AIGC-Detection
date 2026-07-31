"""Frozen real-only LPICS P0 mechanism runner.

This executable has no fake or external-test input surface.  It reads only the
two frozen real manifests and their already extracted conditional-residual
artifacts.  GenImage fake and Chameleon can only be opened by a later runner
after this program records a complete PASS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

import run_realonly_conditional_tail_scan as cits
from cyclo_pilot.lpics_alias import (
    AliasDirectionModel,
    fit_alias_directions,
    score_alias_direction,
)
from cyclo_pilot.lpics_contrast import (
    binary_auc,
    fit_paired_fisher,
    fixed_higher_quantile,
    paired_win_rate,
)
from cyclo_pilot.lpics_density import ReferenceDensity, fit_reference_density
from cyclo_pilot.lpics_features import (
    LPICSDescriptor,
    LPICSPatchField,
    extract_lpics_patch_field,
    summarize_lpics_patch_field,
)
from cyclo_pilot.lpics_multirate import central_crop, matched_polyphase_family


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "lpics_p0_protocol_v1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_lpics_p0"
PHASE_NAMES = ("r00", "r01", "r10", "r11")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_protocol(path: Path) -> dict[str, object]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not protocol.get("locked") or protocol.get("short_name") != "realonly_lpics_p0":
        raise RuntimeError("LPICS P0 protocol is not the frozen v1 definition")
    representation = protocol["representation"]
    if int(representation["polyphase_factor"]) != 2:
        raise RuntimeError("LPICS P0 factor changed")
    if float(representation["trace_preserving_shrinkage_rho"]) != 0.1:
        raise RuntimeError("LPICS P0 covariance shrinkage changed")
    if int(representation["test_score_spatial_stride_on_coarse_grid"]) != 1:
        raise RuntimeError("LPICS P0 dense test pooling changed")
    if float(representation["image_pooling"]["alpha"]) != 0.9:
        raise RuntimeError("LPICS P0 CVaR changed")
    return protocol


def verify_parent(path: Path, expected_sha256: str) -> str:
    observed = sha256_file(path)
    if observed.casefold() != expected_sha256.casefold():
        raise RuntimeError(f"Frozen parent hash mismatch: {path}")
    return observed


def load_real_crosswalk(protocol: Mapping[str, object]) -> pd.DataFrame:
    parents = protocol["parents"]
    cits_path = resolve_path(parents["cits_manifest"]["path"])
    mechanism_path = resolve_path(parents["cimc_mechanism_manifest"]["path"])
    verify_parent(cits_path, str(parents["cits_manifest"]["sha256"]))
    cits_metrics_path = resolve_path(parents["cits_real_metrics"]["path"])
    verify_parent(
        cits_metrics_path,
        str(parents["cits_real_metrics"]["sha256"]),
    )
    verify_parent(
        mechanism_path,
        str(parents["cimc_mechanism_manifest"]["sha256"]),
    )
    verify_parent(
        resolve_path(parents["predictor_checkpoint"]["path"]),
        str(parents["predictor_checkpoint"]["sha256"]),
    )
    cits_metrics = json.loads(cits_metrics_path.read_text(encoding="utf-8"))
    frozen_center = np.asarray(
        protocol["representation"]["frozen_residual_center"],
        dtype=np.float64,
    )
    frozen_scale = np.asarray(
        protocol["representation"]["frozen_residual_mad_scale"],
        dtype=np.float64,
    )
    if not np.array_equal(
        frozen_center,
        np.asarray(cits_metrics["residual_normalizer"]["center"], dtype=np.float64),
    ) or not np.array_equal(
        frozen_scale,
        np.asarray(cits_metrics["residual_normalizer"]["scale"], dtype=np.float64),
    ):
        raise RuntimeError("Embedded LPICS residual normalizer drifted from CITS parent")

    cits_manifest = pd.read_csv(cits_path)
    mechanism = pd.read_csv(mechanism_path)
    required = {
        "path",
        "source",
        "role",
        "label",
        "content_sha256",
        "selection_order",
    }
    for name, frame in (("CITS", cits_manifest), ("CIMC mechanism", mechanism)):
        missing = required - set(frame.columns)
        if missing:
            raise RuntimeError(f"{name} manifest lacks columns: {sorted(missing)}")
        if not frame["label"].astype(str).str.casefold().eq("real").all():
            raise RuntimeError(f"{name} manifest contains a non-real row")
        if frame["content_sha256"].astype(str).str.casefold().duplicated().any():
            raise RuntimeError(f"{name} manifest repeats registered content")

    sources = tuple(map(str, protocol["data"]["sources"]))
    roles = protocol["data"]["roles_per_source"]
    if set(mechanism["source"].astype(str)) != set(sources):
        raise RuntimeError("Mechanism manifest source set changed")
    observed = mechanism.groupby(["source", "role"]).size()
    for source in sources:
        for role, expected in roles.items():
            count = int(observed.get((source, role), 0))
            if count != int(expected):
                raise RuntimeError(
                    f"Mechanism manifest count mismatch for {source}/{role}: {count}"
                )

    cits_columns = cits_manifest[
        ["content_sha256", "path", "source", "role", "label"]
    ].rename(
        columns={
            "path": "cits_path",
            "source": "cits_source",
            "role": "cits_role",
            "label": "cits_label",
        }
    )
    crosswalk = mechanism.rename(
        columns={"path": "path", "role": "lpics_role"}
    ).merge(
        cits_columns,
        on="content_sha256",
        how="left",
        validate="one_to_one",
    )
    if len(crosswalk) != len(mechanism) or crosswalk["cits_path"].isna().any():
        raise RuntimeError("Not every LPICS real image has one CITS artifact parent")
    if not (
        crosswalk["source"].astype(str).to_numpy()
        == crosswalk["cits_source"].astype(str).to_numpy()
    ).all():
        raise RuntimeError("CITS/CIMC source identity mismatch")
    if not crosswalk["cits_label"].astype(str).str.casefold().eq("real").all():
        raise RuntimeError("CITS crosswalk contains a non-real row")
    if crosswalk["path"].astype(str).str.casefold().str.contains("chameleon").any():
        raise RuntimeError("Chameleon path reached the forbidden P0 surface")
    if crosswalk["lpics_role"].astype(str).str.casefold().str.contains("fake").any():
        raise RuntimeError("Fake role reached the forbidden P0 surface")
    return crosswalk.sort_values(
        ["lpics_role", "source", "role_rank"],
        kind="mergesort",
    ).reset_index(drop=True)


def cits_row(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "path": str(row["cits_path"]),
        "content_sha256": str(row["content_sha256"]),
        "source": str(row["cits_source"]),
        "role": str(row["cits_role"]),
    }


def load_residual(row: Mapping[str, object], cache_root: Path) -> np.ndarray:
    parent = cits_row(row)
    artifact = cits.load_artifact(cits.artifact_path(cache_root, parent), parent)
    residual = np.asarray(artifact["residual"], dtype=np.float64)
    if residual.shape != (9, 192, 192) or not np.all(np.isfinite(residual)):
        raise RuntimeError("CITS residual artifact changed")
    return residual


def representation_parameters(protocol: Mapping[str, object]) -> dict[str, object]:
    representation = protocol["representation"]
    return {
        "covariance_shrinkage": float(
            representation["trace_preserving_shrinkage_rho"]
        ),
        "trace_minimum": float(representation["trace_valid_minimum"]),
    }


def standardize_residual(
    residual: np.ndarray,
    protocol: Mapping[str, object],
) -> np.ndarray:
    representation = protocol["representation"]
    center = np.asarray(representation["frozen_residual_center"], dtype=np.float64)
    scale = np.asarray(representation["frozen_residual_mad_scale"], dtype=np.float64)
    values = np.asarray(residual, dtype=np.float64)
    if values.shape[0] != center.size or center.shape != scale.shape:
        raise RuntimeError("Frozen residual normalizer shape changed")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise RuntimeError("Frozen residual normalizer is invalid")
    return (values - center[:, None, None]) / scale[:, None, None]


def field_from_analysis_maps(
    maps: np.ndarray,
    protocol: Mapping[str, object],
    *,
    stride: int,
) -> LPICSPatchField:
    return extract_lpics_patch_field(
        maps,
        spatial_stride=int(stride),
        **representation_parameters(protocol),
    )


def original_field(
    residual: np.ndarray,
    protocol: Mapping[str, object],
    *,
    stride: int,
) -> LPICSPatchField:
    border = int(protocol["representation"]["central_border_crop_each_side"])
    normalized = standardize_residual(residual, protocol)
    return field_from_analysis_maps(
        central_crop(normalized, border),
        protocol,
        stride=stride,
    )


def analytic_fields(
    residual: np.ndarray,
    protocol: Mapping[str, object],
    *,
    stride: int,
) -> tuple[LPICSPatchField, LPICSPatchField, tuple[LPICSPatchField, ...]]:
    border = int(protocol["representation"]["central_border_crop_each_side"])
    normalized = standardize_residual(residual, protocol)
    families = [matched_polyphase_family(band) for band in normalized]
    direct_maps = central_crop(
        np.stack([family.direct for family in families], axis=0),
        border,
    )
    reconstruction_maps = central_crop(
        np.stack([family.reconstructions for family in families], axis=1),
        border,
    )
    base_maps = central_crop(normalized, border)
    base = field_from_analysis_maps(base_maps, protocol, stride=stride)
    direct = field_from_analysis_maps(direct_maps, protocol, stride=stride)
    reconstructed = tuple(
        field_from_analysis_maps(view, protocol, stride=stride)
        for view in reconstruction_maps
    )
    return base, direct, reconstructed


def field_density_layout(
    field: LPICSPatchField,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = np.moveaxis(np.asarray(field.shape), 1, 0)
    context = np.moveaxis(np.asarray(field.logtrace), 1, 0)
    valid = np.moveaxis(np.asarray(field.valid), 1, 0)
    n_bands = shape.shape[0]
    return (
        shape.reshape(n_bands, -1, 2),
        context.reshape(n_bands, -1),
        valid.reshape(n_bands, -1),
    )


def descriptor(field: LPICSPatchField, protocol: Mapping[str, object]) -> LPICSDescriptor:
    return summarize_lpics_patch_field(
        field,
        quantiles=protocol["registered_diagnostics"]["descriptor_quantiles"],
    )


def field_invalid_counts(field: LPICSPatchField) -> tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(field.valid, dtype=bool)
    invalid_by_band = np.sum(~valid, axis=(0, 2, 3), dtype=np.int64)
    total_by_band = np.full(
        valid.shape[1],
        valid.shape[0] * valid.shape[2] * valid.shape[3],
        dtype=np.int64,
    )
    return invalid_by_band, total_by_band


def fit_real_reference(
    rows: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
) -> tuple[ReferenceDensity, dict[str, object]]:
    stride = int(
        protocol["representation"]["reference_fit_spatial_stride_on_coarse_grid"]
    )
    shape_parts: list[np.ndarray] = []
    context_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    invalid = np.zeros(9, dtype=np.int64)
    total = np.zeros(9, dtype=np.int64)
    started = time.perf_counter()
    records = rows.to_dict("records")
    for index, row in enumerate(records, 1):
        field = original_field(
            load_residual(row, cache_root),
            protocol,
            stride=stride,
        )
        shape, context, valid = field_density_layout(field)
        shape_parts.append(shape)
        context_parts.append(context)
        valid_parts.append(valid)
        bad, count = field_invalid_counts(field)
        invalid += bad
        total += count
        if index % 32 == 0 or index == len(records):
            print(f"  reference: {index}/{len(records)}", flush=True)
    shape = np.concatenate(shape_parts, axis=1)
    context = np.concatenate(context_parts, axis=1)
    valid = np.concatenate(valid_parts, axis=1)
    config = protocol["reference_density"]
    reference = fit_reference_density(
        shape,
        context,
        valid=valid,
        n_context_bins=int(protocol["representation"]["reference_context_bins"]),
        shrinkage=float(
            protocol["representation"]["trace_preserving_shrinkage_rho"]
        ),
        minimum_count=int(
            config["minimum_patches_per_subband_context_cell"]
        ),
        quantile_method=str(
            protocol["representation"]["reference_context_quantile_method"]
        ),
    )
    audit = {
        "images": len(records),
        "stride": stride,
        "reference_counts": reference.counts.tolist(),
        "invalid_by_band": invalid.tolist(),
        "total_by_band": total.tolist(),
        "invalid_ratio_by_band": (invalid / total).tolist(),
        "overall_invalid_ratio": float(np.sum(invalid) / np.sum(total)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return reference, audit


def fit_alias_model(
    rows: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    reference: ReferenceDensity,
) -> tuple[AliasDirectionModel, dict[str, object], dict[str, object]]:
    stride = int(
        protocol["representation"]["direction_fit_spatial_stride_on_coarse_grid"]
    )
    direct_fields: list[LPICSPatchField] = []
    base_fields: list[LPICSPatchField] = []
    reconstruction_fields: list[LPICSPatchField] = []
    descriptor_direct: dict[str, list[np.ndarray]] = {
        "shape": [], "energy": [], "combined": []
    }
    descriptor_phase: dict[str, list[np.ndarray]] = {
        "shape": [], "energy": [], "combined": []
    }
    invalid = np.zeros(9, dtype=np.int64)
    total = np.zeros(9, dtype=np.int64)
    started = time.perf_counter()
    records = rows.to_dict("records")
    for index, row in enumerate(records, 1):
        original, direct, reconstructed = analytic_fields(
            load_residual(row, cache_root),
            protocol,
            stride=stride,
        )
        # Fit alias and matched-direct nuisance effects on the exact same
        # x/B/R patch triples.  The untouched x field fixes both context and
        # validity before precision-metric nuisance projection.
        base_fields.extend([original] * len(reconstructed))
        direct_fields.extend([direct] * len(reconstructed))
        reconstruction_fields.extend(reconstructed)
        direct_descriptor = descriptor(direct, protocol)
        reconstructed_descriptors = [descriptor(field, protocol) for field in reconstructed]
        for bank in descriptor_direct:
            descriptor_direct[bank].append(getattr(direct_descriptor, bank))
            descriptor_phase[bank].append(
                np.stack([getattr(value, bank) for value in reconstructed_descriptors])
            )
        for field in (direct,) + reconstructed:
            bad, count = field_invalid_counts(field)
            invalid += bad
            total += count
        if index % 10 == 0 or index == len(records):
            print(f"  alias fit: {index}/{len(records)}", flush=True)

    config = protocol["alias_direction"]
    model = fit_alias_directions(
        reference,
        direct_fields,
        reconstruction_fields,
        minimum_count=int(
            config["minimum_paired_patches_per_subband_context_cell"]
        ),
        minimum_direction_norm=float(config["minimum_direction_precision_norm"]),
        base_fields=base_fields,
        nuisance_projection=True,
        # Retention is evaluated below as an explicit reportable hard gate so
        # all cells remain auditable even when one fails.  The fitter still
        # rejects an absolutely degenerate projected norm.
        minimum_retained_fraction=0.0,
    )
    fisher_models: dict[str, object] = {}
    fisher_config = protocol["registered_diagnostics"]
    for bank in descriptor_direct:
        fisher_models[bank] = fit_paired_fisher(
            np.stack(descriptor_direct[bank]),
            np.stack(descriptor_phase[bank]),
            shrinkage=float(fisher_config["fisher_shrinkage"]),
            ridge=float(fisher_config["fisher_ridge"]),
            scale_floor=float(fisher_config["fisher_scale_floor"]),
            degeneracy_tolerance=float(
                fisher_config["fisher_degeneracy_tolerance"]
            ),
        )
    audit = {
        "images": len(records),
        "paired_field_count": len(direct_fields),
        "stride": stride,
        "direction_counts": model.counts.tolist(),
        "direction_precision_norms": model.norms.tolist(),
        "minimum_direction_precision_norm_observed": float(np.min(model.norms)),
        "raw_alias_precision_norms": model.raw_alias_norms.tolist(),
        "matched_direct_nuisance_precision_norms": model.nuisance_norms.tolist(),
        "retained_precision_norm_fraction": model.retained_norm_fraction.tolist(),
        "minimum_retained_precision_norm_fraction": float(
            np.min(model.retained_norm_fraction)
        ),
        "alias_nuisance_precision_cosine": model.alias_nuisance_cosine.tolist(),
        "maximum_absolute_alias_nuisance_cosine": float(
            np.max(np.abs(model.alias_nuisance_cosine))
        ),
        "maximum_normalized_precision_orthogonality_error": float(
            np.max(model.orthogonality_error)
        ),
        "orthogonality_error_passed": bool(
            np.max(model.orthogonality_error)
            <= float(config["maximum_normalized_precision_orthogonality_error"])
        ),
        "retention_passed": bool(
            np.min(model.retained_norm_fraction)
            >= float(
                config[
                    "minimum_retained_precision_norm_fraction_after_nuisance_projection"
                ]
            )
        ),
        "invalid_by_band": invalid.tolist(),
        "total_by_band": total.tolist(),
        "invalid_ratio_by_band": (invalid / total).tolist(),
        "overall_invalid_ratio": float(np.sum(invalid) / np.sum(total)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return model, fisher_models, audit


def mechanism_summary(
    score_frame: pd.DataFrame,
    sources: Sequence[str],
    gate: Mapping[str, object],
    *,
    prefix: str = "",
) -> dict[str, object]:
    base_column = f"{prefix}original"
    direct_column = f"{prefix}direct"
    phase_columns = [f"{prefix}{name}" for name in PHASE_NAMES]
    original = score_frame[base_column].to_numpy(dtype=np.float64)
    direct = score_frame[direct_column].to_numpy(dtype=np.float64)
    lowpass_auc = binary_auc(
        np.concatenate((np.zeros(len(original)), np.ones(len(direct)))),
        np.concatenate((original, direct)),
        positive_label=1.0,
    )
    generic_lowpass = max(lowpass_auc, 1.0 - lowpass_auc)
    phase_auc: dict[str, float] = {}
    paired: dict[str, dict[str, float]] = {}
    for phase_column, phase_name in zip(phase_columns, PHASE_NAMES):
        phase_scores = score_frame[phase_column].to_numpy(dtype=np.float64)
        phase_auc[phase_name] = binary_auc(
            np.concatenate((np.zeros(len(direct)), np.ones(len(phase_scores)))),
            np.concatenate((direct, phase_scores)),
            positive_label=1.0,
        )
        paired[phase_name] = {}
        for source in sources:
            selected = score_frame["source"].astype(str).eq(source).to_numpy()
            paired[phase_name][source] = paired_win_rate(
                phase_scores[selected],
                direct[selected],
            )

    alias_values = np.asarray(list(phase_auc.values()), dtype=np.float64)
    paired_values = np.asarray(
        [value for phase in paired.values() for value in phase.values()],
        dtype=np.float64,
    )
    direct_movement = float(np.median(np.abs(direct - original)))
    alias_movement = float(
        np.median(
            np.abs(
                score_frame[phase_columns].to_numpy(dtype=np.float64)
                - direct[:, None]
            )
        )
    )
    movement_ratio = (
        float(direct_movement / alias_movement)
        if alias_movement > 0.0
        else None
    )
    passed = bool(
        np.min(alias_values) >= float(gate["minimum_alias_auc_each_phase"])
        and np.min(alias_values) - generic_lowpass
        >= float(gate["minimum_alias_auc_minus_generic_lowpass"])
        and movement_ratio is not None
        and movement_ratio <= float(gate["maximum_median_direct_shift_over_alias_shift"])
        and np.min(paired_values)
        >= float(gate["minimum_paired_win_rate_each_source_phase"])
    )
    return {
        "lowpass_auc_original_vs_direct": float(lowpass_auc),
        "generic_lowpass_discriminability": float(generic_lowpass),
        "alias_auc_by_phase": phase_auc,
        "minimum_alias_auc": float(np.min(alias_values)),
        "minimum_alias_auc_minus_generic_lowpass": float(
            np.min(alias_values) - generic_lowpass
        ),
        "paired_win_rate_by_phase_source": paired,
        "minimum_paired_win_rate": float(np.min(paired_values)),
        "median_absolute_original_to_direct_shift": direct_movement,
        "median_absolute_direct_to_reconstruction_shift": alias_movement,
        "direct_over_alias_movement_ratio": movement_ratio,
        "passed": passed,
    }


def run_mechanism_gate(
    rows: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    reference: ReferenceDensity,
    model: AliasDirectionModel,
    fisher_models: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    alpha = float(protocol["representation"]["image_pooling"]["alpha"])
    stride = int(
        protocol["representation"]["test_score_spatial_stride_on_coarse_grid"]
    )
    records: list[dict[str, object]] = []
    invalid = np.zeros(9, dtype=np.int64)
    total = np.zeros(9, dtype=np.int64)
    started = time.perf_counter()
    source_rows = rows.to_dict("records")
    for index, row in enumerate(source_rows, 1):
        original, direct, reconstructed = analytic_fields(
            load_residual(row, cache_root),
            protocol,
            stride=stride,
        )
        fields = (original, direct) + reconstructed
        aliases = [score_alias_direction(reference, model, field, alpha=alpha) for field in fields]
        output: dict[str, object] = {
            "path": str(row["path"]),
            "content_sha256": str(row["content_sha256"]),
            "source": str(row["source"]),
            "original": aliases[0].score,
            "direct": aliases[1].score,
        }
        for phase_name, scored in zip(PHASE_NAMES, aliases[2:]):
            output[phase_name] = scored.score
        descriptors = [descriptor(field, protocol) for field in fields]
        for bank, fisher in fisher_models.items():
            scores = fisher.score(
                np.stack([getattr(value, bank) for value in descriptors])
            )
            output[f"fisher_{bank}_original"] = float(scores[0])
            output[f"fisher_{bank}_direct"] = float(scores[1])
            for phase_name, value in zip(PHASE_NAMES, scores[2:]):
                output[f"fisher_{bank}_{phase_name}"] = float(value)
        records.append(output)
        for field in fields:
            bad, count = field_invalid_counts(field)
            invalid += bad
            total += count
        if index % 10 == 0 or index == len(source_rows):
            print(f"  mechanism gate: {index}/{len(source_rows)}", flush=True)
    frame = pd.DataFrame.from_records(records)
    sources = tuple(map(str, protocol["data"]["sources"]))
    gate = protocol["mechanism_gate"]
    main = mechanism_summary(frame, sources, gate)
    diagnostics = {
        bank: mechanism_summary(frame, sources, gate, prefix=f"fisher_{bank}_")
        for bank in fisher_models
    }
    numerical = {
        "invalid_by_band": invalid.tolist(),
        "total_by_band": total.tolist(),
        "invalid_ratio_by_band": (invalid / total).tolist(),
        "overall_invalid_ratio": float(np.sum(invalid) / np.sum(total)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return frame, main, {"fisher": diagnostics, "numerical": numerical}


def analytic_identity_audit(
    residual: np.ndarray,
    protocol: Mapping[str, object],
) -> dict[str, object]:
    border = int(protocol["representation"]["central_border_crop_each_side"])
    mean_errors = []
    alias_errors = []
    for band in residual:
        family = matched_polyphase_family(band)
        mean_errors.append(
            np.max(
                np.abs(
                    central_crop(np.mean(family.reconstructions, axis=0), border)
                    - central_crop(family.direct, border)
                )
            )
        )
        alias_errors.append(
            np.max(np.abs(central_crop(np.sum(family.aliases, axis=0), border)))
        )
    tolerance = float(
        protocol["matched_multirate_control"]["required_fp64_identity_tolerance"]
    )
    maximum_mean_error = float(np.max(mean_errors))
    maximum_alias_error = float(np.max(alias_errors))
    return {
        "maximum_mean_reconstruction_minus_direct": maximum_mean_error,
        "maximum_alias_sum": maximum_alias_error,
        "tolerance": tolerance,
        "passed": maximum_mean_error <= tolerance and maximum_alias_error <= tolerance,
    }


def numerical_gate(
    protocol: Mapping[str, object],
    *audits: Mapping[str, object],
) -> dict[str, object]:
    config = protocol["numerical_gate"]
    per_band = np.concatenate(
        [np.asarray(audit["invalid_ratio_by_band"], dtype=np.float64) for audit in audits]
    )
    invalid = sum(int(np.sum(audit["invalid_by_band"])) for audit in audits)
    total = sum(int(np.sum(audit["total_by_band"])) for audit in audits)
    overall = float(invalid / total)
    maximum = float(np.max(per_band))
    passed = bool(
        maximum <= float(config["maximum_invalid_ratio_any_subband_on_fit_or_gate"])
        and overall
        <= float(config["maximum_invalid_ratio_all_image_subband_patch_combinations"])
    )
    return {
        "maximum_invalid_ratio_any_stage_subband": maximum,
        "overall_invalid_ratio": overall,
        "passed": passed,
    }


def translation_audit(
    rows: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    reference: ReferenceDensity,
    model: AliasDirectionModel,
) -> dict[str, object]:
    config = protocol["numerical_gate"]
    alpha = float(protocol["representation"]["image_pooling"]["alpha"])
    border = int(protocol["representation"]["central_border_crop_each_side"])
    shifts = [tuple(map(int, value)) for value in config["translation_shifts_yx"]]
    differences: list[float] = []
    records: list[dict[str, object]] = []
    for source in protocol["data"]["sources"]:
        subset = rows.loc[rows["source"].astype(str).eq(str(source))].head(2)
        for row in subset.to_dict("records"):
            analysis = central_crop(
                standardize_residual(load_residual(row, cache_root), protocol),
                border,
            )
            baseline_field = field_from_analysis_maps(
                analysis,
                protocol,
                stride=1,
            )
            baseline = score_alias_direction(
                reference, model, baseline_field, alpha=alpha
            ).score
            for shift in shifts:
                shifted = np.roll(analysis, shift=shift, axis=(1, 2))
                shifted_field = field_from_analysis_maps(
                    shifted,
                    protocol,
                    stride=1,
                )
                shifted_score = score_alias_direction(
                    reference, model, shifted_field, alpha=alpha
                ).score
                difference = abs(shifted_score - baseline)
                differences.append(difference)
                records.append(
                    {
                        "source": str(source),
                        "content_sha256": str(row["content_sha256"]),
                        "shift_y": shift[0],
                        "shift_x": shift[1],
                        "baseline_score": baseline,
                        "shifted_score": shifted_score,
                        "absolute_difference": difference,
                    }
                )
    maximum = float(max(differences, default=float("inf")))
    tolerance = float(config["maximum_absolute_passive_score_difference"])
    return {
        "rows": records,
        "maximum_absolute_score_difference": maximum,
        "tolerance": tolerance,
        "passed": maximum <= tolerance,
    }


def score_original_rows(
    rows: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    reference: ReferenceDensity,
    model: AliasDirectionModel,
    *,
    stage: str,
) -> pd.DataFrame:
    alpha = float(protocol["representation"]["image_pooling"]["alpha"])
    output: list[dict[str, object]] = []
    records = rows.to_dict("records")
    for index, row in enumerate(records, 1):
        field = original_field(
            load_residual(row, cache_root),
            protocol,
            stride=1,
        )
        scored = score_alias_direction(reference, model, field, alpha=alpha)
        output.append(
            {
                "path": str(row["path"]),
                "content_sha256": str(row["content_sha256"]),
                "source": str(row["source"]),
                "role": str(row["lpics_role"]),
                "score": scored.score,
                "invalid_ratio": scored.invalid_ratio,
            }
        )
        if index % 16 == 0 or index == len(records):
            print(f"  {stage}: {index}/{len(records)}", flush=True)
    return pd.DataFrame.from_records(output)


def calibrate_threshold(
    frame: pd.DataFrame,
    protocol: Mapping[str, object],
) -> dict[str, object]:
    quantile = float(protocol["threshold"]["source_quantile"])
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
    reference: ReferenceDensity,
    model: AliasDirectionModel,
    protocol_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        protocol_sha256=np.asarray(protocol_sha256),
        context_edges=reference.context_edges,
        means=reference.means,
        covariances=reference.covariances,
        precisions=reference.precisions,
        reference_counts=reference.counts,
        reference_shrinkage=np.asarray(reference.shrinkage),
        alias_directions=model.directions,
        alias_norms=model.norms,
        alias_counts=model.counts,
        alias_minimum_count=np.asarray(model.minimum_count),
        alias_minimum_direction_norm=np.asarray(model.minimum_direction_norm),
        alias_raw_norms=model.raw_alias_norms,
        matched_direct_nuisance_norms=model.nuisance_norms,
        alias_retained_norm_fraction=model.retained_norm_fraction,
        alias_nuisance_cosine=model.alias_nuisance_cosine,
        alias_nuisance_projection_coefficients=model.nuisance_projection_coefficients,
        alias_nuisance_orthogonality_error=model.orthogonality_error,
    )
    temporary.replace(path)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_report(path: Path, metrics: Mapping[str, object]) -> None:
    mechanism = metrics.get("mechanism_gate", {})
    numerical = metrics.get("numerical_gate", {})
    translation = metrics.get("translation_gate", {})
    heldout = metrics.get("heldout_real_gate")
    lines = [
        "# LPICS P0 real-only mechanism report",
        "",
        f"P0 result: **{'PASS' if metrics.get('passed') else 'FAIL'}**.",
        "",
        f"Analytic identity gate: `{metrics.get('analytic_identity', {}).get('passed', False)}`.",
        f"Matched-specificity gate: `{mechanism.get('passed', False)}`.",
        f"Numerical gate: `{numerical.get('passed', False)}`.",
        f"Translation gate: `{translation.get('passed', False)}`.",
        f"Direct-nuisance projection gate: `{metrics.get('direction_projection_gate', {}).get('passed', False)}`.",
    ]
    if mechanism:
        lines.extend(
            [
                "",
                f"Minimum phase alias AUROC: {mechanism.get('minimum_alias_auc')}",
                "Minimum alias-minus-generic-LP margin: "
                f"{mechanism.get('minimum_alias_auc_minus_generic_lowpass')}",
                "Direct/alias movement ratio: "
                f"{mechanism.get('direct_over_alias_movement_ratio')}",
                f"Minimum source-phase paired win: {mechanism.get('minimum_paired_win_rate')}",
            ]
        )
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
            "No fake, Chameleon, or DDA-COCO sample was accessed by this runner.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(protocol_path: Path, output: Path) -> dict[str, object]:
    protocol = load_protocol(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    output.mkdir(parents=True, exist_ok=True)
    crosswalk = load_real_crosswalk(protocol)
    crosswalk.to_csv(output / "real_crosswalk.csv", index=False)
    cache_root = resolve_path(protocol["parents"]["cits_cache"])

    metrics: dict[str, object] = {
        "protocol_sha256": protocol_sha,
        "runner_sha256": sha256_file(Path(__file__)),
        "implementation_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in (
                PROJECT_ROOT / "cyclo_pilot" / "lpics.py",
                PROJECT_ROOT / "cyclo_pilot" / "lpics_density.py",
                PROJECT_ROOT / "cyclo_pilot" / "lpics_features.py",
                PROJECT_ROOT / "cyclo_pilot" / "lpics_alias.py",
                PROJECT_ROOT / "cyclo_pilot" / "lpics_contrast.py",
                PROJECT_ROOT / "cyclo_pilot" / "lpics_multirate.py",
            )
        },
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
        "fake_or_chameleon_access_count": 0,
    }

    direction_rows = crosswalk.loc[crosswalk["lpics_role"].eq("direction_fit")]
    first_residual = load_residual(direction_rows.iloc[0].to_dict(), cache_root)
    metrics["analytic_identity"] = analytic_identity_audit(first_residual, protocol)
    if not metrics["analytic_identity"]["passed"]:
        metrics["passed"] = False
        write_json(output / "real_only_metrics.json", metrics)
        write_report(output / "report.md", metrics)
        return metrics

    print("Fitting real reference...", flush=True)
    reference, reference_audit = fit_real_reference(
        crosswalk.loc[crosswalk["lpics_role"].eq("scale_fit")],
        cache_root,
        protocol,
    )
    metrics["reference_fit"] = reference_audit
    print("Fitting matched alias direction...", flush=True)
    model, fisher_models, direction_audit = fit_alias_model(
        direction_rows,
        cache_root,
        protocol,
        reference,
    )
    metrics["direction_fit"] = direction_audit
    metrics["direction_projection_gate"] = {
        "minimum_retained_precision_norm_fraction": direction_audit[
            "minimum_retained_precision_norm_fraction"
        ],
        "required_minimum_retained_precision_norm_fraction": float(
            protocol["alias_direction"][
                "minimum_retained_precision_norm_fraction_after_nuisance_projection"
            ]
        ),
        "maximum_normalized_precision_orthogonality_error": direction_audit[
            "maximum_normalized_precision_orthogonality_error"
        ],
        "required_maximum_normalized_precision_orthogonality_error": float(
            protocol["alias_direction"][
                "maximum_normalized_precision_orthogonality_error"
            ]
        ),
        "passed": bool(
            direction_audit["retention_passed"]
            and direction_audit["orthogonality_error_passed"]
        ),
    }
    save_model(output / "lpics_alias_model.npz", reference, model, protocol_sha)

    print("Running independent mechanism gate...", flush=True)
    gate_frame, mechanism, diagnostics = run_mechanism_gate(
        crosswalk.loc[crosswalk["lpics_role"].eq("intervention_gate")],
        cache_root,
        protocol,
        reference,
        model,
        fisher_models,
    )
    gate_frame.to_csv(output / "mechanism_gate_scores.csv", index=False)
    metrics["mechanism_gate"] = mechanism
    metrics["registered_diagnostics"] = diagnostics
    metrics["numerical_gate"] = numerical_gate(
        protocol,
        reference_audit,
        direction_audit,
        diagnostics["numerical"],
    )

    print("Auditing actual one-pixel translation...", flush=True)
    translation = translation_audit(
        crosswalk.loc[crosswalk["lpics_role"].eq("predictor_gate")],
        cache_root,
        protocol,
        reference,
        model,
    )
    metrics["translation_gate"] = {
        key: value for key, value in translation.items() if key != "rows"
    }
    pd.DataFrame.from_records(translation["rows"]).to_csv(
        output / "translation_audit.csv",
        index=False,
    )

    pre_threshold_pass = bool(
        metrics["direction_projection_gate"]["passed"]
        and mechanism["passed"]
        and metrics["numerical_gate"]["passed"]
        and metrics["translation_gate"]["passed"]
    )
    if not pre_threshold_pass:
        metrics["passed"] = False
        metrics["threshold_and_heldout_deferred"] = True
        write_json(output / "real_only_metrics.json", metrics)
        write_report(output / "report.md", metrics)
        return metrics

    print("Calibrating fixed internal-real threshold...", flush=True)
    calibration = score_original_rows(
        crosswalk.loc[crosswalk["lpics_role"].eq("reference_fit")],
        cache_root,
        protocol,
        reference,
        model,
        stage="threshold calibration",
    )
    calibration.to_csv(output / "threshold_calibration_scores.csv", index=False)
    threshold = calibrate_threshold(calibration, protocol)
    metrics["threshold"] = threshold

    print("Running held-out real FPR gate...", flush=True)
    heldout = score_original_rows(
        crosswalk.loc[crosswalk["lpics_role"].eq("predictor_gate")],
        cache_root,
        protocol,
        reference,
        model,
        stage="heldout real",
    )
    heldout.to_csv(output / "heldout_real_scores.csv", index=False)
    metrics["heldout_real_gate"] = heldout_real_gate(
        heldout,
        float(threshold["fixed_threshold"]),
        protocol,
    )
    metrics["passed"] = bool(metrics["heldout_real_gate"]["passed"])
    metrics["genimage_unlock_allowed"] = bool(metrics["passed"])
    metrics["chameleon_access_allowed_in_this_runner"] = False
    write_json(output / "real_only_metrics.json", metrics)
    write_report(output / "report.md", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    metrics = run(arguments.protocol.resolve(), arguments.output.resolve())
    print(json.dumps({"passed": metrics.get("passed", False)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
