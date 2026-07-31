"""Frozen, staged real-only runner for the phase-closure deficit pilot.

The module has one deliberately narrow downstream boundary: no deferred score
CSV is resolved, stat'ed, hashed, opened, or parsed until *every* real-only
gate has passed.  The default stops at that boundary even after a pass;
``--unlock-downstream`` is the sole explicit opt-in beyond it.

All expensive feature artifacts are content-addressed and written atomically,
so an interrupted run can safely resume without relaxing the frozen order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import phase_closure as pc


SCORE = pc.SCORE_NAME
DIAGNOSTIC = "D_phase_closure_two_sided"
FEATURE_COLUMNS = tuple(pc.FEATURE_NAMES)
REAL_GATE_NAMES = (
    "direction_gate",
    "surrogate_gate",
    "gaussian_gate",
    "heldout_gate",
)
FEATURE_CACHE_SCHEMA = 1


class ProtocolViolation(RuntimeError):
    """The locked protocol or one of its identities no longer matches."""


class RealOnlyGateFailure(RuntimeError):
    """A blocking real-only gate failed before deferred evaluation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
    )


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


@dataclass
class StageLedger:
    """Small atomic run-state ledger; feature caches provide actual resumption."""

    path: Path
    stages: dict[str, dict[str, object]] = field(default_factory=dict)
    current_stage: str | None = None
    status: str = "running"

    def _save(self) -> None:
        atomic_write_json(
            self.path,
            {
                "status": self.status,
                "current_stage": self.current_stage,
                "stages": self.stages,
            },
        )

    def start(self, name: str) -> None:
        self.current_stage = name
        self.status = "running"
        self.stages[name] = {"status": "running"}
        self._save()

    def complete(self, name: str, summary: Mapping[str, object] | None = None) -> None:
        self.stages[name] = {"status": "complete", **dict(summary or {})}
        self.current_stage = None
        self._save()

    def fail(self, name: str, error: str) -> None:
        self.current_stage = name
        self.status = "failed"
        self.stages[name] = {"status": "failed", "error": error}
        self._save()

    def finish(self) -> None:
        self.current_stage = None
        self.status = "complete"
        self._save()


def load_protocol(path: Path) -> dict[str, object]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not protocol.get("locked") or protocol.get("short_name") != "realonly_phase_closure":
        raise ProtocolViolation("Not the locked realonly_phase_closure protocol")
    return protocol


def _bank_payload() -> list[dict[str, object]]:
    return [
        {
            "name": group.name,
            "radial_family": group.radial_family,
            "input_scales": list(group.input_scales),
            "angle_relation": group.angle_relation,
            "triplets": [
                [[int(v) for v in w1], [int(v) for v in w2], [int(v) for v in w3]]
                for w1, w2, w3 in group.triplets
            ],
        }
        for group in pc.GROUPS
    ]


def bank_sha256() -> str:
    payload = json.dumps(_bank_payload(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


BANK_SHA256 = bank_sha256()
MODULE_SHA256 = sha256_file(Path(pc.__file__).resolve())
RUNNER_SOURCE_SHA256 = sha256_file(Path(__file__).resolve())


def feature_cache_definition_sha256(protocol: Mapping[str, object]) -> str:
    """Bind caches to code plus the exact frozen transform/preprocess schema."""

    payload = {
        "schema": FEATURE_CACHE_SCHEMA,
        "runner_source_sha256": RUNNER_SOURCE_SHA256,
        "module_sha256": MODULE_SHA256,
        "bank_sha256": BANK_SHA256,
        "preprocessing": protocol["preprocessing"],
        "phase_jitter": protocol["phase_jitter"],
        "feature_bank": protocol["phase_closure_feature_bank"],
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def verify_frozen_definition(protocol: Mapping[str, object]) -> None:
    bank = protocol["phase_closure_feature_bank"]
    preprocessing = protocol["preprocessing"]
    if tuple(bank["image_shape_yx"]) != pc.IMAGE_SHAPE:
        raise ProtocolViolation("Phase-closure image shape changed")
    if str(bank["serialized_bank_sha256"]).lower() != BANK_SHA256:
        raise ProtocolViolation("Serialized phase-closure bank SHA256 changed")
    if tuple(bank["group_names_and_feature_columns"]) != FEATURE_COLUMNS:
        raise ProtocolViolation("Protocol/module phase-closure group order differs")
    if int(bank["group_count"]) != len(pc.GROUPS) or float(
        bank["triplet_normalization"]["epsilon"]
    ) != pc.EPSILON:
        raise ProtocolViolation("Frozen group count or epsilon changed")
    group_feature = str(bank["group_feature"])
    if "arithmetic mean of Re(q)" not in group_feature or "canonical" not in group_feature:
        raise ProtocolViolation("Frozen canonical group feature changed")
    observed_counts = [len(group.triplets) for group in pc.GROUPS]
    if list(bank["triplet_counts_in_group_order"]) != observed_counts:
        raise ProtocolViolation("Frozen triplet counts changed")
    reuse = pc.frequency_reuse_audit()
    frozen_reuse = bank["frequency_reuse_audit"]
    if (
        int(frozen_reuse["unique_signed_bins"]) != int(reuse["unique_frequency_count"])
        or int(frozen_reuse["maximum_reuse_count"]) != int(reuse["max_frequency_reuse"])
        or list(frozen_reuse["reuse_histogram_count_to_bins"])
        != [list(value) for value in reuse["reuse_histogram"]]
    ):
        raise ProtocolViolation("Frozen frequency-reuse audit changed")
    if str(preprocessing["resize"]).casefold() != "none" or preprocessing["window"] != "none":
        raise ProtocolViolation("Frozen no-resize/no-window preprocessing changed")
    if list(protocol["direction_fit"]["strengths"]) != [0.25, 0.5]:
        raise ProtocolViolation("Direction-fit strengths changed")
    if list(protocol["direction_fit"]["seeds"]) != [1729, 2718]:
        raise ProtocolViolation("Direction-fit seeds changed")
    surrogate = protocol["surrogate_gate"]
    if (
        float(surrogate["primary_strength"]) != 0.5
        or float(surrogate["sensitivity_strength"]) != 0.25
        or int(surrogate["seed"]) != 31415
    ):
        raise ProtocolViolation("Disjoint phase-jitter control changed")
    if list(protocol["negative_control"]["sigmas_pixels"]) != [1.0, 2.0]:
        raise ProtocolViolation("Gaussian negative-control sigmas changed")
    stable = protocol["direction_fit"]["stable_group_rule"]
    direction = protocol["direction_fit"]["strength_effect_direction_gate"]
    translation = protocol["translation_invariance_gate"]
    if (
        float(stable["minimum_effect_strictly_above"]) != 0.0
        or int(stable["selected_groups_at_least"]) != 4
        or int(stable["represented_radial_families_at_least"]) != 3
        or float(direction["minimum"]) != 0.9
        or not bool(direction["zero_norm_is_failure"])
        or float(translation["maximum_absolute_feature_error_strictly_below"]) != 1e-10
    ):
        raise ProtocolViolation("Direction/stability gate definition changed")
    if (
        float(surrogate["auc"]["minimum"]) != 0.8
        or float(surrogate["paired_win"]["minimum_within_every_source"]) != 0.75
    ):
        raise ProtocolViolation("Surrogate positive-control gates changed")
    negative_pass = protocol["negative_control"]["pass"]
    if (
        float(negative_pass["each_sigma_auc_at_most"]) != 0.6
        or float(
            negative_pass[
                "each_sigma_median_absolute_paired_score_difference_in_calibration_mad_units_at_most"
            ]
        )
        != 0.25
    ):
        raise ProtocolViolation("Gaussian negative-control gates changed")
    if (
        float(protocol["threshold"]["per_source_quantile"]) != 0.95
        or str(protocol["threshold"]["empirical_quantile_method"]) != "higher"
    ):
        raise ProtocolViolation("Threshold definition changed")
    gate = protocol["real_only_gate"]["pass"]
    if (
        float(gate["source_balanced_overall_false_positive_rate_at_most"]) != 0.05
        or float(gate["each_source_false_positive_rate_at_most"]) != 0.10
        or float(gate["each_leave_one_source_out_false_positive_rate_at_most"]) != 0.10
    ):
        raise ProtocolViolation("Heldout FPR gates changed")
    downstream = protocol["downstream_evaluation"]
    if (
        downstream.get("manual_unlock_required_after_pass") is not True
        or downstream.get("pre_gate_file_access_allowed") is not False
        or downstream["dda"].get("enabled") is not False
        or downstream["dda"].get("file_access_allowed") is not False
    ):
        raise ProtocolViolation("Manual downstream/DDA isolation changed")
    pc.validate_triplet_bank()


def load_and_validate_manifest(
    protocol: Mapping[str, object], project_root: Path
) -> tuple[pd.DataFrame, list[str], Path, str]:
    plan = protocol["manifest_plan"]
    manifest_path = resolve_path(project_root, str(plan["path"]))
    observed_hash = sha256_file(manifest_path)
    if observed_hash.lower() != str(plan["sha256"]).lower():
        raise ProtocolViolation("Frozen CITS real manifest SHA256 mismatch")
    manifest = pd.read_csv(manifest_path)
    required = set(str(value) for value in plan["required_columns"])
    missing = required - set(manifest)
    if missing:
        raise ProtocolViolation(f"Real manifest missing columns: {sorted(missing)}")
    if not manifest["label"].astype(str).str.casefold().eq("real").all():
        raise ProtocolViolation("Real manifest contains a non-real row")
    if manifest["path"].astype(str).str.replace("\\", "/", regex=False).str.casefold().duplicated().any():
        raise ProtocolViolation("Real manifest contains a duplicate normalized path")
    if manifest["content_sha256"].astype(str).str.casefold().duplicated().any():
        raise ProtocolViolation("Real manifest contains duplicate exact content")
    if not manifest["content_sha256"].astype(str).str.fullmatch(r"[0-9a-fA-F]{64}").all():
        raise ProtocolViolation("Real manifest has an invalid content SHA256")
    sources = [str(value) for value in plan["sources"]]
    if set(manifest["source"].astype(str)) != set(sources):
        raise ProtocolViolation("Real manifest source set changed")
    aliases = plan["role_aliases"]
    expected_roles = {str(config["manifest_role"]): int(config["images_per_source"]) for config in aliases.values()}
    if set(manifest["role"].astype(str)) != set(expected_roles):
        raise ProtocolViolation("Real manifest role set changed")
    counts = manifest.groupby(["source", "role"]).size()
    for source in sources:
        for role, count in expected_roles.items():
            observed = int(counts.get((source, role), 0))
            if observed != count:
                raise ProtocolViolation(f"Count mismatch for {source}/{role}: {observed}")
    if len(manifest) != int(plan["required_total_images"]):
        raise ProtocolViolation("Real manifest total row count changed")
    return manifest, sources, manifest_path, observed_hash


def role_rows(
    manifest: pd.DataFrame, protocol: Mapping[str, object], alias: str
) -> pd.DataFrame:
    role = str(protocol["manifest_plan"]["role_aliases"][alias]["manifest_role"])
    rows = manifest.loc[manifest["role"].astype(str).eq(role)].copy()
    return rows.sort_values(["source", "selection_order", "path"], kind="stable").reset_index(drop=True)


def decode_center_luma(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        oriented = ImageOps.exif_transpose(handle)
        width, height = oriented.size
        if width < 256 or height < 256:
            raise ProtocolViolation(f"Image is smaller than the frozen crop: {path}")
        left = (width - 256) // 2
        top = (height - 256) // 2
        rgb = oriented.convert("RGB").crop((left, top, left + 256, top + 256))
        array = np.asarray(rgb, dtype=np.float64) / 255.0
    return (
        0.299 * array[..., 0]
        + 0.587 * array[..., 1]
        + 0.114 * array[..., 2]
    ).astype(np.float64, copy=False)


def bank_near_degeneracy(image: np.ndarray) -> tuple[float, float]:
    spectrum = np.fft.fft2(np.asarray(image, dtype=np.float64))
    magnitudes = []
    for group in pc.GROUPS:
        for w1, w2, w3 in group.triplets:
            for frequency in (w1, w2, w3):
                magnitudes.append(abs(spectrum[frequency[0] % 256, frequency[1] % 256]))
    values = np.asarray(magnitudes, dtype=np.float64)
    dc = float(abs(spectrum[0, 0]))
    return float(np.mean(values < 1e-12)), float(np.mean(values < 1e-9 * dc))


def _keyed_phase_delta(content_sha256: str, seed: int) -> np.ndarray:
    words = [int(content_sha256[index : index + 8], 16) for index in range(0, 64, 8)]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), *words])))
    raw = rng.standard_normal(pc.IMAGE_SHAPE)
    neg_y = (-np.arange(pc.IMAGE_SHAPE[0])) % pc.IMAGE_SHAPE[0]
    neg_x = (-np.arange(pc.IMAGE_SHAPE[1])) % pc.IMAGE_SHAPE[1]
    return (raw - raw[np.ix_(neg_y, neg_x)]) / np.sqrt(2.0)


def _jitter_with_delta(
    image: np.ndarray, delta: np.ndarray, strength: float
) -> tuple[np.ndarray, dict[str, float]]:
    spectrum = np.fft.fft2(image)
    jittered_spectrum = spectrum * np.exp(1j * float(strength) * delta)
    spatial = np.fft.ifft2(jittered_spectrum)
    imaginary_error = float(np.max(np.abs(spatial.imag)))
    tolerance = 1e-11 * max(1.0, float(np.max(np.abs(spatial.real))))
    if imaginary_error > tolerance:
        raise RuntimeError("Keyed phase jitter violated Hermitian symmetry")
    restored = np.fft.fft2(spatial.real)
    magnitude_error = float(
        np.max(np.abs(np.abs(restored) - np.abs(spectrum)))
        / max(1.0, float(np.max(np.abs(spectrum))))
    )
    return spatial.real.astype(np.float64, copy=False), {
        "maximum_imaginary_residual": imaginary_error,
        "relative_maximum_magnitude_error": magnitude_error,
    }


def _verified_token(path: str | Path, content_sha256: str) -> str:
    normalized = str(path).replace("\\", "/").casefold()
    return f"{normalized}|{content_sha256.casefold()}"


def verify_declared_image_contents(metadata: pd.DataFrame) -> set[str]:
    """Hash every image in the current real role once before any cache access."""

    verified: set[str] = set()
    for row in metadata.to_dict("records"):
        image_path = Path(str(row["path"]))
        observed = sha256_file(image_path)
        declared = str(row["content_sha256"])
        if observed.lower() != declared.lower():
            raise ProtocolViolation(f"Real image content hash mismatch: {image_path}")
        verified.add(_verified_token(image_path, observed))
    if len(verified) != len(metadata):
        raise ProtocolViolation("Current role has duplicate verified path/content identities")
    return verified


def _artifact_identity(
    row: Mapping[str, object], transform: str, definition_sha256: str
) -> str:
    payload = "|".join(
        (
            str(FEATURE_CACHE_SCHEMA),
            definition_sha256,
            BANK_SHA256,
            MODULE_SHA256,
            str(row["path"]).replace("\\", "/").casefold(),
            str(row["content_sha256"]).casefold(),
            str(row["role"]),
            transform,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _artifact_path(
    cache_root: Path,
    row: Mapping[str, object],
    transform: str,
    definition_sha256: str,
) -> Path:
    key = _artifact_identity(row, transform, definition_sha256)
    return cache_root / str(row["role"]) / transform.replace(":", "_") / f"{key}.npz"


def _atomic_save_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _load_feature_artifact(
    path: Path, identity: str, transform: str, definition_sha256: str
) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        features = np.asarray(archive["features"], dtype=np.float64)
    if (
        metadata.get("identity") != identity
        or metadata.get("transform") != transform
        or metadata.get("definition_sha256") != definition_sha256
        or metadata.get("bank_sha256") != BANK_SHA256
        or metadata.get("module_sha256") != MODULE_SHA256
        or features.shape != (len(FEATURE_COLUMNS),)
        or not np.all(np.isfinite(features))
    ):
        raise RuntimeError(f"Feature cache identity/schema mismatch: {path}")
    return {"features": features, **metadata}


def feature_artifact(
    row: Mapping[str, object],
    cache_root: Path,
    *,
    definition_sha256: str,
    verified_identities: set[str],
    transform: str = "original",
) -> dict[str, object]:
    verified_token = _verified_token(str(row["path"]), str(row["content_sha256"]))
    if verified_token not in verified_identities:
        raise ProtocolViolation("Artifact access lacks a current-run actual-content verification")
    identity = _artifact_identity(row, transform, definition_sha256)
    path = _artifact_path(cache_root, row, transform, definition_sha256)
    if path.is_file():
        return _load_feature_artifact(path, identity, transform, definition_sha256)
    image_path = Path(str(row["path"]))
    image = decode_center_luma(image_path)
    transform_audit: dict[str, float] = {}
    if transform.startswith("jitter:"):
        _, strength_text, seed_text = transform.split(":")
        delta = _keyed_phase_delta(str(row["content_sha256"]), int(seed_text))
        image, transform_audit = _jitter_with_delta(image, delta, float(strength_text))
    elif transform.startswith("gaussian:"):
        sigma = float(transform.split(":", 1)[1])
        original = np.fft.fft2(image)
        image = pc.circular_gaussian_blur(image, sigma=sigma)
        restored = np.fft.fft2(image)
        response = pc.gaussian_frequency_response(sigma)
        transform_audit = {
            "relative_maximum_frequency_response_error": float(
                np.max(np.abs(restored - original * response))
                / max(1.0, float(np.max(np.abs(original))))
            )
        }
    elif transform != "original":
        raise ValueError(f"Unknown feature transform: {transform}")
    features = pc.extract_phase_closure_features(image)
    near_abs, near_relative = bank_near_degeneracy(image)
    metadata = {
        "schema": FEATURE_CACHE_SCHEMA,
        "identity": identity,
        "transform": transform,
        "definition_sha256": definition_sha256,
        "bank_sha256": BANK_SHA256,
        "module_sha256": MODULE_SHA256,
        "near_zero_absolute_fraction": near_abs,
        "near_zero_relative_dc_fraction": near_relative,
        "transform_audit": transform_audit,
    }
    _atomic_save_npz(
        path,
        features=features,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return {"features": features, **metadata}


def ensure_feature_rows(
    metadata: pd.DataFrame,
    cache_root: Path,
    *,
    definition_sha256: str,
    verified_identities: set[str],
    transform: str = "original",
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in metadata.to_dict("records"):
        artifact = feature_artifact(
            record,
            cache_root,
            definition_sha256=definition_sha256,
            verified_identities=verified_identities,
            transform=transform,
        )
        row = dict(record)
        row.update(dict(zip(FEATURE_COLUMNS, artifact["features"])))
        row["near_zero_absolute_fraction"] = artifact["near_zero_absolute_fraction"]
        row["near_zero_relative_dc_fraction"] = artifact["near_zero_relative_dc_fraction"]
        for key, value in dict(artifact["transform_audit"]).items():
            row[f"transform_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_near_degeneracy(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for source, rows in frame.groupby("source", sort=True):
        result[str(source)] = {
            "bank_coefficient_fraction_below_1e-12": float(rows["near_zero_absolute_fraction"].mean()),
            "bank_coefficient_fraction_below_1e-9_times_image_dc": float(rows["near_zero_relative_dc_fraction"].mean()),
            "image_count": int(len(rows)),
        }
    return result


def _score_features(
    frame: pd.DataFrame,
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection | Sequence[int],
) -> pd.DataFrame:
    scored = frame.copy()
    matrix = scored.loc[:, FEATURE_COLUMNS].to_numpy(np.float64)
    scored[SCORE] = pc.phase_closure_deficit_score(matrix, normalizer, selection)
    z = normalizer.transform(matrix)
    scored[DIAGNOSTIC] = np.mean(np.abs(z), axis=1)
    return scored


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else math.nan


def translation_invariance_audit(
    metadata: pd.DataFrame,
    originals: pd.DataFrame,
    shifts: Sequence[Sequence[int]],
) -> tuple[dict[str, object], pd.DataFrame]:
    base_by_path = {
        str(row["path"]): row.loc[list(FEATURE_COLUMNS)].to_numpy(np.float64)
        for _, row in originals.iterrows()
    }
    audit_rows: list[dict[str, object]] = []
    maximum = 0.0
    for row in metadata.to_dict("records"):
        image = decode_center_luma(Path(str(row["path"])))
        base = base_by_path[str(row["path"])]
        for dy, dx in shifts:
            shifted = np.roll(image, shift=(int(dy), int(dx)), axis=(0, 1))
            error = float(np.max(np.abs(pc.extract_features(shifted) - base)))
            maximum = max(maximum, error)
            audit_rows.append(
                {
                    "path": row["path"],
                    "source": row["source"],
                    "shift_y": int(dy),
                    "shift_x": int(dx),
                    "maximum_absolute_feature_error": error,
                }
            )
    return {"maximum_absolute_feature_error": maximum}, pd.DataFrame(audit_rows)


def fit_direction_stage(
    metadata: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    output: Path,
    definition_sha256: str,
) -> tuple[pc.RobustMADNormalizer, pc.StableGroupSelection, dict[str, object]]:
    verified = verify_declared_image_contents(metadata)
    originals = ensure_feature_rows(
        metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=verified,
    )
    atomic_write_csv(output / "direction_fit_original_features.csv", originals)
    normalizer = pc.fit_robust_mad_normalizer(
        originals.loc[:, FEATURE_COLUMNS].to_numpy(np.float64),
        mad_floor=float(protocol["direction_fit"]["normalizer_fit"]["mad_floor"]),
    )
    repeated_real: list[np.ndarray] = []
    jitter_matrices: list[np.ndarray] = []
    sources: list[str] = []
    strengths: list[float] = []
    seeds: list[int] = []
    audit_frames: list[pd.DataFrame] = []
    original_matrix = originals.loc[:, FEATURE_COLUMNS].to_numpy(np.float64)
    for strength in protocol["direction_fit"]["strengths"]:
        for seed in protocol["direction_fit"]["seeds"]:
            transform = f"jitter:{float(strength):.17g}:{int(seed)}"
            jittered = ensure_feature_rows(
                metadata,
                cache_root,
                definition_sha256=definition_sha256,
                verified_identities=verified,
                transform=transform,
            )
            repeated_real.append(original_matrix)
            jitter_matrices.append(jittered.loc[:, FEATURE_COLUMNS].to_numpy(np.float64))
            sources.extend(originals["source"].astype(str).tolist())
            strengths.extend([float(strength)] * len(originals))
            seeds.extend([int(seed)] * len(originals))
            paired = jittered[["path", "source"]].copy()
            paired["strength"] = float(strength)
            paired["seed"] = int(seed)
            for index, feature in enumerate(FEATURE_COLUMNS):
                paired[f"effect_{feature}"] = original_matrix[:, index] - jitter_matrices[-1][:, index]
            audit_frames.append(paired)
    real_repeated = np.concatenate(repeated_real, axis=0)
    jitter_all = np.concatenate(jitter_matrices, axis=0)
    selection = pc.fit_stable_groups(
        real_repeated,
        jitter_all,
        sources,
        strengths,
        seeds,
        min_effect=float(protocol["direction_fit"]["stable_group_rule"]["minimum_effect_strictly_above"]),
    )
    paired_audit = pd.concat(audit_frames, ignore_index=True)
    atomic_write_csv(output / "direction_fit_paired_effects.csv", paired_audit)

    effect_vectors: dict[str, list[float]] = {}
    for strength in protocol["direction_fit"]["strengths"]:
        vector = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
        for feature_index, feature in enumerate(FEATURE_COLUMNS):
            source_effects = []
            for source in sorted(originals["source"].astype(str).unique()):
                seed_effects = []
                for seed in protocol["direction_fit"]["seeds"]:
                    mask = (
                        paired_audit["source"].astype(str).eq(source)
                        & paired_audit["strength"].eq(float(strength))
                        & paired_audit["seed"].eq(int(seed))
                    )
                    seed_effects.append(float(np.median(paired_audit.loc[mask, f"effect_{feature}"])))
                source_effects.append(float(np.mean(seed_effects)) / normalizer.scale[feature_index])
            vector[feature_index] = float(np.mean(source_effects))
        effect_vectors[str(float(strength))] = vector.tolist()
    cosine = _cosine(
        np.asarray(effect_vectors["0.25"]), np.asarray(effect_vectors["0.5"])
    )

    translation, translation_rows = translation_invariance_audit(
        metadata,
        originals,
        protocol["translation_invariance_gate"]["integer_shifts_yx"],
    )
    atomic_write_csv(output / "translation_invariance_audit.csv", translation_rows)
    families = sorted({pc.GROUPS[index].radial_family for index in selection.indices})
    stable_rule = protocol["direction_fit"]["stable_group_rule"]
    checks = {
        "translation_invariance": translation["maximum_absolute_feature_error"]
        < float(protocol["translation_invariance_gate"]["maximum_absolute_feature_error_strictly_below"]),
        "selected_group_count": len(selection.indices) >= int(stable_rule["selected_groups_at_least"]),
        "represented_radial_families": len(families)
        >= int(stable_rule["represented_radial_families_at_least"]),
        "strength_effect_direction": np.isfinite(cosine)
        and cosine >= float(protocol["direction_fit"]["strength_effect_direction_gate"]["minimum"]),
    }
    gate = {
        "translation": translation,
        "selected_group_indices": list(selection.indices),
        "selected_group_names": list(selection.names),
        "selected_group_count": len(selection.indices),
        "represented_radial_families": families,
        "condition_keys": [list(value) for value in selection.condition_keys],
        "condition_effects": selection.condition_effects.tolist(),
        "standardized_strength_effect_vectors": effect_vectors,
        "strength_effect_cosine_0.25_vs_0.5": cosine,
        "checks": checks,
        "passed": all(checks.values()),
        "near_degeneracy_audit": aggregate_near_degeneracy(originals),
    }
    return normalizer, selection, gate


def save_frozen_reference(
    path: Path,
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection,
    definition_sha256: str,
) -> None:
    metadata = {
        "bank_sha256": BANK_SHA256,
        "module_sha256": MODULE_SHA256,
        "definition_sha256": definition_sha256,
        "feature_names": list(FEATURE_COLUMNS),
        "selected_group_names": list(selection.names),
        "bank": _bank_payload(),
        "frequency_reuse_audit": pc.frequency_reuse_audit(),
    }
    _atomic_save_npz(
        path,
        center=normalizer.center,
        scale=normalizer.scale,
        selected_indices=np.asarray(selection.indices, dtype=np.int64),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, default=_json_default)),
    )


def load_frozen_reference(
    path: Path, *, definition_sha256: str
) -> tuple[pc.RobustMADNormalizer, tuple[int, ...]]:
    with np.load(path, allow_pickle=False) as archive:
        center = np.asarray(archive["center"], dtype=np.float64)
        scale = np.asarray(archive["scale"], dtype=np.float64)
        indices = tuple(np.asarray(archive["selected_indices"], dtype=np.int64).tolist())
        metadata = json.loads(str(archive["metadata_json"].item()))
    if (
        metadata.get("bank_sha256") != BANK_SHA256
        or metadata.get("module_sha256") != MODULE_SHA256
        or metadata.get("definition_sha256") != definition_sha256
        or tuple(metadata.get("feature_names", ())) != FEATURE_COLUMNS
        or tuple(metadata.get("selected_group_names", ()))
        != tuple(FEATURE_COLUMNS[index] for index in indices)
    ):
        raise RealOnlyGateFailure("Persisted phase-closure reference identity mismatch")
    normalizer = pc.RobustMADNormalizer(center=center, scale=scale)
    # The score API accepts an increasing index sequence, so no synthetic
    # direction-fit effects need to be reconstructed during an unlock run.
    if not indices or indices != tuple(sorted(set(indices))):
        raise RealOnlyGateFailure("Persisted selected group indices are invalid")
    return normalizer, indices


def _paired_control_metrics(
    originals: pd.DataFrame,
    transformed: pd.DataFrame,
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection,
) -> tuple[dict[str, object], pd.DataFrame]:
    original_scored = _score_features(originals, normalizer, selection)
    transformed_scored = _score_features(transformed, normalizer, selection)
    rows = original_scored[["path", "source", SCORE, DIAGNOSTIC]].copy()
    rows = rows.rename(columns={SCORE: "original_score", DIAGNOSTIC: "original_two_sided"})
    rows["transformed_score"] = transformed_scored[SCORE].to_numpy(np.float64)
    rows["transformed_two_sided"] = transformed_scored[DIAGNOSTIC].to_numpy(np.float64)
    rows["paired_score_difference"] = rows["transformed_score"] - rows["original_score"]
    labels = np.r_[np.zeros(len(rows), dtype=np.int8), np.ones(len(rows), dtype=np.int8)]
    values = np.r_[rows["original_score"].to_numpy(), rows["transformed_score"].to_numpy()]
    by_source: dict[str, dict[str, float]] = {}
    for source, source_rows in rows.groupby("source", sort=True):
        source_labels = np.r_[np.zeros(len(source_rows)), np.ones(len(source_rows))]
        source_values = np.r_[source_rows["original_score"], source_rows["transformed_score"]]
        by_source[str(source)] = {
            "auroc": float(roc_auc_score(source_labels, source_values)),
            "paired_win_rate": float(
                np.mean(source_rows["transformed_score"] > source_rows["original_score"])
            ),
        }
    return {
        "pooled_auroc": float(roc_auc_score(labels, values)),
        "by_source": by_source,
    }, rows


def surrogate_positive_control_stage(
    metadata: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection,
    output: Path,
    definition_sha256: str,
) -> dict[str, object]:
    config = protocol["surrogate_gate"]
    verified = verify_declared_image_contents(metadata)
    originals = ensure_feature_rows(
        metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=verified,
    )
    all_rows: list[pd.DataFrame] = []
    metrics_by_strength: dict[str, object] = {}
    for strength in (float(config["primary_strength"]), float(config["sensitivity_strength"])):
        transform = f"jitter:{strength:.17g}:{int(config['seed'])}"
        jittered = ensure_feature_rows(
            metadata,
            cache_root,
            definition_sha256=definition_sha256,
            verified_identities=verified,
            transform=transform,
        )
        metrics, rows = _paired_control_metrics(originals, jittered, normalizer, selection)
        rows["strength"] = strength
        rows["seed"] = int(config["seed"])
        all_rows.append(rows)
        metrics["maximum_relative_magnitude_error"] = float(
            jittered.get("transform_relative_maximum_magnitude_error", pd.Series([math.nan])).max()
        )
        metrics["maximum_imaginary_residual"] = float(
            jittered.get("transform_maximum_imaginary_residual", pd.Series([math.nan])).max()
        )
        metrics_by_strength[str(strength)] = metrics
    audit = pd.concat(all_rows, ignore_index=True)
    atomic_write_csv(output / "surrogate_gate_scores.csv", audit)
    primary = metrics_by_strength[str(float(config["primary_strength"]))]
    checks = {
        "primary_pooled_auroc": primary["pooled_auroc"]
        >= float(config["auc"]["minimum"]),
        "primary_every_source_paired_win": min(
            row["paired_win_rate"] for row in primary["by_source"].values()
        )
        >= float(config["paired_win"]["minimum_within_every_source"]),
    }
    return {
        "primary_strength": float(config["primary_strength"]),
        "sensitivity_strength": float(config["sensitivity_strength"]),
        "seed": int(config["seed"]),
        "metrics_by_strength": metrics_by_strength,
        "checks": checks,
        "passed": all(checks.values()),
        "near_degeneracy_audit": aggregate_near_degeneracy(originals),
    }


def gaussian_negative_control_stage(
    metadata: pd.DataFrame,
    cache_root: Path,
    protocol: Mapping[str, object],
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection,
    output: Path,
    definition_sha256: str,
) -> dict[str, object]:
    config = protocol["negative_control"]
    verified = verify_declared_image_contents(metadata)
    originals = ensure_feature_rows(
        metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=verified,
    )
    original_scores = _score_features(originals, normalizer, selection)[SCORE].to_numpy(np.float64)
    center = float(np.median(original_scores))
    calibration_mad = max(
        pc.MAD_GAUSSIAN_FACTOR * float(np.median(np.abs(original_scores - center))),
        pc.MAD_FLOOR,
    )
    rows_by_sigma: list[pd.DataFrame] = []
    metrics_by_sigma: dict[str, object] = {}
    checks: dict[str, bool] = {}
    for sigma in config["sigmas_pixels"]:
        sigma = float(sigma)
        transformed = ensure_feature_rows(
            metadata,
            cache_root,
            definition_sha256=definition_sha256,
            verified_identities=verified,
            transform=f"gaussian:{sigma:.17g}",
        )
        metrics, rows = _paired_control_metrics(originals, transformed, normalizer, selection)
        normalized_difference = float(
            np.median(np.abs(rows["paired_score_difference"].to_numpy(np.float64)))
            / calibration_mad
        )
        metrics["median_absolute_paired_score_difference"] = float(
            np.median(np.abs(rows["paired_score_difference"].to_numpy(np.float64)))
        )
        metrics["median_absolute_paired_score_difference_mad_units"] = normalized_difference
        metrics["maximum_relative_frequency_response_error"] = float(
            transformed.get(
                "transform_relative_maximum_frequency_response_error", pd.Series([math.nan])
            ).max()
        )
        metrics_by_sigma[str(sigma)] = metrics
        rows["sigma_pixels"] = sigma
        rows_by_sigma.append(rows)
        checks[f"sigma_{sigma}_auc"] = metrics["pooled_auroc"] <= float(
            config["pass"]["each_sigma_auc_at_most"]
        )
        checks[f"sigma_{sigma}_paired_difference"] = normalized_difference <= float(
            config["pass"][
                "each_sigma_median_absolute_paired_score_difference_in_calibration_mad_units_at_most"
            ]
        )
    atomic_write_csv(
        output / "gaussian_negative_control_scores.csv",
        pd.concat(rows_by_sigma, ignore_index=True),
    )
    return {
        "calibration_score_center": center,
        "calibration_score_mad": calibration_mad,
        "metrics_by_sigma": metrics_by_sigma,
        "checks": checks,
        "passed": all(checks.values()),
        "near_degeneracy_audit": aggregate_near_degeneracy(originals),
    }


def higher_quantile(values: Sequence[float], probability: float = 0.95) -> float:
    return float(
        np.quantile(np.asarray(values, dtype=np.float64), probability, method="higher")
    )


def freeze_threshold(
    scores: pd.DataFrame, sources: Sequence[str], probability: float = 0.95
) -> tuple[float, dict[str, float]]:
    source_thresholds = {
        source: higher_quantile(
            scores.loc[scores["source"].astype(str).eq(source), SCORE], probability
        )
        for source in sources
    }
    return max(source_thresholds.values()), source_thresholds


def heldout_gate(
    heldout: pd.DataFrame,
    threshold: float,
    source_thresholds: Mapping[str, float],
    sources: Sequence[str],
    protocol: Mapping[str, object],
) -> dict[str, object]:
    by_source = {
        source: float(
            np.mean(
                heldout.loc[heldout["source"].astype(str).eq(source), SCORE].to_numpy(np.float64)
                > threshold
            )
        )
        for source in sources
    }
    loso: dict[str, dict[str, float]] = {}
    for omitted in sources:
        loso_threshold = max(
            value for source, value in source_thresholds.items() if source != omitted
        )
        values = heldout.loc[
            heldout["source"].astype(str).eq(omitted), SCORE
        ].to_numpy(np.float64)
        loso[omitted] = {
            "threshold": float(loso_threshold),
            "fpr": float(np.mean(values > loso_threshold)),
        }
    overall = float(np.mean(list(by_source.values())))
    limits = protocol["real_only_gate"]["pass"]
    checks = {
        "source_balanced_overall_fpr": overall
        <= float(limits["source_balanced_overall_false_positive_rate_at_most"]),
        "each_source_fpr": max(by_source.values())
        <= float(limits["each_source_false_positive_rate_at_most"]),
        "each_loso_fpr": max(row["fpr"] for row in loso.values())
        <= float(limits["each_leave_one_source_out_false_positive_rate_at_most"]),
    }
    return {
        "fixed_threshold_fpr": {
            "source_balanced_overall": overall,
            "by_source": by_source,
        },
        "leave_one_source_out": loso,
        "checks": checks,
        "passed": all(checks.values()),
    }


def classification_metrics(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    labels_text = frame["label"].astype(str).str.strip().str.casefold()
    if set(labels_text.unique()) != {"real", "fake"}:
        raise ProtocolViolation("Downstream labels must be exactly real/fake")
    labels = labels_text.eq("fake").astype(np.int8).to_numpy()
    values = frame[SCORE].to_numpy(np.float64)
    decision = values > threshold
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[labels == 0])),
        "fake_tpr": float(np.mean(decision[labels == 1])),
    }


def generator_aurocs(frame: pd.DataFrame, score_column: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.casefold().eq("real")]
    fake = frame.loc[frame["label"].astype(str).str.casefold().eq("fake")]
    by_generator: dict[str, float] = {}
    for generator, rows in fake.groupby("generator", sort=True):
        pair = pd.concat((real, rows), ignore_index=True)
        labels = pair["label"].astype(str).str.casefold().eq("fake").astype(np.int8)
        by_generator[str(generator)] = float(roc_auc_score(labels, pair[score_column]))
    if len(by_generator) != 6:
        raise ProtocolViolation(f"Expected six GenImage generators, got {len(by_generator)}")
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def all_real_gates_passed(real_metrics: Mapping[str, object]) -> bool:
    return all(
        isinstance(real_metrics.get(name), Mapping)
        and bool(real_metrics[name].get("passed", False))
        for name in REAL_GATE_NAMES
    ) and bool(real_metrics.get("passed", False))


def write_unlock_checkpoint(
    path: Path,
    *,
    real_metrics_path: Path,
    reference_path: Path,
    identities: Mapping[str, str],
    real_metrics: Mapping[str, object],
) -> dict[str, object]:
    if not all_real_gates_passed(real_metrics):
        raise RealOnlyGateFailure("Cannot write an unlock checkpoint before every real gate passes")
    payload: dict[str, object] = {
        "schema": 1,
        "real_only_passed": True,
        "gate_passes": {name: True for name in REAL_GATE_NAMES},
        "identities": {
            **dict(identities),
            "real_only_metrics_sha256": sha256_file(real_metrics_path),
            "reference_sha256": sha256_file(reference_path),
        },
        "threshold": float(real_metrics["threshold"]),
    }
    atomic_write_json(path, payload)
    return payload


def validate_unlock_checkpoint(
    path: Path,
    *,
    expected_identities: Mapping[str, str],
    real_metrics_path: Path,
    reference_path: Path,
) -> dict[str, object]:
    # This file is local real-only output, not a deferred artifact.
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint.get("schema") != 1 or checkpoint.get("real_only_passed") is not True:
        raise RealOnlyGateFailure("Invalid real-only downstream-unlock checkpoint")
    if checkpoint.get("gate_passes") != {name: True for name in REAL_GATE_NAMES}:
        raise RealOnlyGateFailure("Unlock checkpoint does not attest every real-only gate")
    identities = checkpoint.get("identities", {})
    observed = {
        **dict(expected_identities),
        "real_only_metrics_sha256": sha256_file(real_metrics_path),
        "reference_sha256": sha256_file(reference_path),
    }
    if identities != observed:
        raise RealOnlyGateFailure("Unlock checkpoint identity mismatch")
    persisted_real = json.loads(real_metrics_path.read_text(encoding="utf-8"))
    checkpoint_threshold = float(checkpoint.get("threshold", math.nan))
    if (
        not np.isfinite(checkpoint_threshold)
        or checkpoint_threshold != float(persisted_real.get("threshold", math.nan))
    ):
        raise RealOnlyGateFailure("Unlock checkpoint threshold mismatch")
    return checkpoint


def guarded_downstream_dispatch(
    real_metrics: Mapping[str, object],
    *,
    unlock_downstream: bool,
    checkpoint_validator: Callable[[], object],
    downstream_loader: Callable[[], dict[str, object]],
) -> dict[str, object] | None:
    """The sole call edge into deferred data access.

    Default-pass runs intentionally stop here.  Even an explicit unlock first
    re-reads and validates the persisted real-only identity checkpoint.
    """

    if not all_real_gates_passed(real_metrics):
        raise RealOnlyGateFailure("Deferred access forbidden: not every real-only gate passed")
    if not unlock_downstream:
        return None
    checkpoint_validator()
    return downstream_loader()


def _normalize_path_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace("\\", "/", regex=False).str.casefold()


def downstream_datasets(
    protocol: Mapping[str, object], project_root: Path
) -> dict[str, dict[str, object]]:
    """Resolve frozen deferred metadata; call only inside the guarded loader."""

    section = protocol["downstream_evaluation"]
    frozen = section["v1_score_csvs"]
    required_names = {"genimage", "chameleon_a", "chameleon_b"}
    if set(frozen) != required_names:
        raise ProtocolViolation("Deferred CSV set changed")
    datasets: dict[str, dict[str, object]] = {}
    for name, config in frozen.items():
        required_columns = [str(value) for value in config["required_columns"]]
        score_columns = [value for value in required_columns if value.startswith("S_")]
        if len(score_columns) != 1:
            raise ProtocolViolation(f"{name} has no unique frozen v1 score column")
        datasets[str(name)] = {
            "path": resolve_path(project_root, str(config["path"])),
            "required_columns": required_columns,
            "v1_score_column": score_columns[0],
        }
    return datasets


def _fresh_downstream_scores(
    frame: pd.DataFrame,
    *,
    name: str,
    cache_root: Path,
    identity_output: Path,
    definition_sha256: str,
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection | Sequence[int],
) -> pd.DataFrame:
    metadata = frame.copy()
    metadata["_path_key"] = _normalize_path_series(metadata["path"])
    if metadata["_path_key"].duplicated().any():
        raise ProtocolViolation(f"{name} has duplicate normalized paths")
    metadata["source"] = name
    metadata["role"] = f"downstream_{name}"
    # Deferred CSV identity alone does not identify the image bytes.  Hash each
    # image after unlock and bind both the cache and an explicit audit CSV to
    # the actual content.
    metadata["content_sha256"] = [
        sha256_file(Path(str(value))) for value in metadata["path"].tolist()
    ]
    verified = {
        _verified_token(path, digest)
        for path, digest in zip(metadata["path"], metadata["content_sha256"])
    }
    atomic_write_csv(
        identity_output,
        metadata.loc[:, ["path", "_path_key", "content_sha256"]],
    )
    metadata["selection_order"] = np.arange(len(metadata), dtype=np.int64)
    extracted = ensure_feature_rows(
        metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=verified,
        transform="original",
    )
    extracted = _score_features(extracted, normalizer, selection)
    score_columns = ["_path_key", SCORE, DIAGNOSTIC, *FEATURE_COLUMNS]
    joined = frame.assign(_path_key=_normalize_path_series(frame["path"])).merge(
        extracted.loc[:, score_columns],
        on="_path_key",
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(frame):
        raise ProtocolViolation(f"{name} one-to-one fresh-score join lost rows")
    return joined


def run_downstream(
    protocol: Mapping[str, object],
    project_root: Path,
    output: Path,
    normalizer: pc.RobustMADNormalizer,
    selection: pc.StableGroupSelection | Sequence[int],
    threshold: float,
    definition_sha256: str,
) -> dict[str, object]:
    """Hash, parse, and evaluate deferred data after the guarded boundary."""

    datasets = downstream_datasets(protocol, project_root)
    atomic_write_json(
        output / "downstream_access_state.json",
        {
            "unlocked_for_current_run": True,
            "deferred_access_started": True,
            "deferred_files_accessed_in_current_run": False,
        },
    )
    frames: dict[str, pd.DataFrame] = {}
    deferred_hashes: dict[str, str] = {}
    for name, config in datasets.items():
        csv_path = Path(config["path"])
        csv_hash = sha256_file(csv_path)
        deferred_hashes[name] = csv_hash
        # Record identity before opening/parsing the deferred CSV.
        atomic_write_json(output / "deferred_csv_sha256.json", deferred_hashes)
        atomic_write_json(
            output / "downstream_access_state.json",
            {
                "unlocked_for_current_run": True,
                "deferred_access_started": True,
                "deferred_files_accessed_in_current_run": True,
                "hashed_deferred_csvs": deferred_hashes,
            },
        )
        frame = pd.read_csv(csv_path)
        missing = set(config["required_columns"]) - set(frame)
        if missing:
            raise ProtocolViolation(f"{name} missing columns: {sorted(missing)}")
        labels = frame["label"].astype(str).str.strip().str.casefold()
        if set(labels.unique()) != {"real", "fake"}:
            raise ProtocolViolation(f"{name} labels are not exactly real/fake")
        frame = frame.copy()
        frame["label"] = labels
        if name == "genimage" and "generator" not in frame:
            raise ProtocolViolation("GenImage deferred CSV lacks generator")
        frames[name] = _fresh_downstream_scores(
            frame,
            name=name,
            cache_root=output / "cache_downstream",
            identity_output=output / f"{name}_image_sha256.csv",
            definition_sha256=definition_sha256,
            normalizer=normalizer,
            selection=selection,
        )
        atomic_write_csv(output / f"{name}_scores.csv", frames[name])

    overlap = set(frames["chameleon_a"]["_path_key"]) & set(
        frames["chameleon_b"]["_path_key"]
    )
    if overlap:
        raise ProtocolViolation("Chameleon blocks A/B overlap by normalized path")
    combined = pd.concat((frames["chameleon_a"], frames["chameleon_b"]), ignore_index=True)
    gen_pcd = generator_aurocs(frames["genimage"], SCORE)
    metrics: dict[str, object] = {
        "deferred_csv_sha256": deferred_hashes,
        "threshold": float(threshold),
        "genimage": {
            **classification_metrics(frames["genimage"], threshold),
            "by_generator_auroc": gen_pcd["by_generator"],
            "macro_auroc": gen_pcd["macro"],
            "minimum_generator_auroc": gen_pcd["minimum"],
        },
        "chameleon_a": classification_metrics(frames["chameleon_a"], threshold),
        "chameleon_b": classification_metrics(frames["chameleon_b"], threshold),
        "chameleon_combined": classification_metrics(combined, threshold),
        "v1_score_spearman": {},
    }
    for name, config in datasets.items():
        v1_column = str(config["v1_score_column"])
        correlation = spearmanr(frames[name][SCORE], frames[name][v1_column]).statistic
        metrics["v1_score_spearman"][name] = float(correlation)
    chameleon_v1_column = str(datasets["chameleon_a"]["v1_score_column"])
    if chameleon_v1_column != str(datasets["chameleon_b"]["v1_score_column"]):
        raise ProtocolViolation("Chameleon deferred blocks use different v1 columns")
    metrics["v1_score_spearman"]["chameleon_combined"] = float(
        spearmanr(combined[SCORE], combined[chameleon_v1_column]).statistic
    )

    gen_v1_column = str(datasets["genimage"]["v1_score_column"])
    gen_v1 = generator_aurocs(frames["genimage"], gen_v1_column)
    v1_block_aurocs = {
        "genimage_overall": float(
            roc_auc_score(frames["genimage"]["label"].eq("fake"), frames["genimage"][gen_v1_column])
        ),
        **{f"genimage_generator_{key}": value for key, value in gen_v1["by_generator"].items()},
        "genimage_macro": float(gen_v1["macro"]),
        "genimage_minimum": float(gen_v1["minimum"]),
        "chameleon_a": float(
            roc_auc_score(frames["chameleon_a"]["label"].eq("fake"), frames["chameleon_a"][chameleon_v1_column])
        ),
        "chameleon_b": float(
            roc_auc_score(frames["chameleon_b"]["label"].eq("fake"), frames["chameleon_b"][chameleon_v1_column])
        ),
        "chameleon_combined": float(
            roc_auc_score(combined["label"].eq("fake"), combined[chameleon_v1_column])
        ),
    }
    pcd_block_aurocs = {
        "genimage_overall": float(metrics["genimage"]["auroc"]),
        **{
            f"genimage_generator_{key}": value
            for key, value in metrics["genimage"]["by_generator_auroc"].items()
        },
        "genimage_macro": float(metrics["genimage"]["macro_auroc"]),
        "genimage_minimum": float(metrics["genimage"]["minimum_generator_auroc"]),
        "chameleon_a": float(metrics["chameleon_a"]["auroc"]),
        "chameleon_b": float(metrics["chameleon_b"]["auroc"]),
        "chameleon_combined": float(metrics["chameleon_combined"]["auroc"]),
    }
    deltas = {name: pcd_block_aurocs[name] - value for name, value in v1_block_aurocs.items()}
    primary_blocks = {"genimage_macro", "chameleon_combined"}
    other_declines = {
        name: max(0.0, -value) for name, value in deltas.items() if name not in primary_blocks
    }
    promotion = protocol["promotion_gate"]
    correlations = {
        "genimage": abs(float(metrics["v1_score_spearman"]["genimage"])),
        "chameleon_combined": abs(
            float(metrics["v1_score_spearman"]["chameleon_combined"])
        ),
    }
    checks = {
        "genimage_macro": metrics["genimage"]["macro_auroc"]
        >= float(promotion["genimage_six_generator_macro_auroc_at_least"]),
        "chameleon_combined": metrics["chameleon_combined"]["auroc"]
        >= float(promotion["chameleon_historical_combined_auroc_at_least"]),
        "maximum_other_block_decline": max(other_declines.values(), default=0.0)
        <= float(
            promotion[
                "maximum_allowed_auroc_decline_on_any_other_corresponding_reported_downstream_block_relative_to_v1"
            ]
        ),
        "nonredundant": all(np.isfinite(value) for value in correlations.values())
        and max(correlations.values())
        < float(promotion["v1_redundancy"]["maximum_over_blocks_strictly_below"]),
    }
    metrics["v1_baseline_aurocs"] = v1_block_aurocs
    metrics["pcd_aurocs"] = pcd_block_aurocs
    metrics["pcd_minus_v1_auroc"] = deltas
    metrics["promotion_gate"] = {
        "checks": checks,
        "maximum_other_block_decline": max(other_declines.values(), default=0.0),
        "absolute_spearman": correlations,
        "passed": all(checks.values()),
    }
    return metrics


def write_report(
    path: Path,
    real: Mapping[str, object],
    downstream: Mapping[str, object] | None,
) -> None:
    status = "PASS" if real.get("passed") else "FAIL"
    lines = [
        "# Real-only phase-closure deficit pilot",
        "",
        f"Real-only result: **{status}**.",
        "",
    ]
    for name in REAL_GATE_NAMES:
        lines.append(f"{name}: `{real.get(name, {}).get('passed', False)}`.")
    if "direction_gate" in real:
        direction = real["direction_gate"]
        lines.extend(
            [
                "",
                f"Selected groups: {direction['selected_group_count']} across "
                f"{len(direction['represented_radial_families'])} radial families.",
                "Maximum translation feature error: "
                f"{direction['translation']['maximum_absolute_feature_error']:.6g}.",
                "Strength-direction cosine: "
                f"{direction['strength_effect_cosine_0.25_vs_0.5']:.6f}.",
            ]
        )
    if "surrogate_gate" in real:
        primary = real["surrogate_gate"]["metrics_by_strength"]["0.5"]
        lines.append(f"Independent jitter-0.5 pooled AUROC: {primary['pooled_auroc']:.6f}.")
    if "gaussian_gate" in real:
        lines.append(f"Gaussian specificity gate: `{real['gaussian_gate']['passed']}`.")
    if "heldout_gate" in real:
        overall = real["heldout_gate"]["fixed_threshold_fpr"]["source_balanced_overall"]
        lines.append(f"Heldout source-balanced FPR: {overall:.6f}.")
    if real.get("passed"):
        lines.extend(
            [
                "",
                "A persisted real-only pass checkpoint was written. Deferred data remain locked "
                "unless the runner is invoked explicitly with `--unlock-downstream`.",
            ]
        )
    if downstream is not None:
        lines.extend(
            [
                "",
                "## Explicitly unlocked downstream evaluation",
                "",
                f"GenImage macro AUROC: {downstream['genimage']['macro_auroc']:.6f}.",
                f"GenImage minimum-generator AUROC: {downstream['genimage']['minimum_generator_auroc']:.6f}.",
                f"Chameleon combined AUROC: {downstream['chameleon_combined']['auroc']:.6f}.",
                f"Promotion gate: `{downstream['promotion_gate']['passed']}`.",
            ]
        )
    atomic_write_text(path, "\n".join(lines) + "\n")


def _persist_real(output: Path, real_metrics: Mapping[str, object]) -> None:
    atomic_write_json(output / "real_only_metrics.json", real_metrics)
    write_report(output / "report.md", real_metrics, None)


def _fail_real_gate(
    *,
    stage: str,
    message: str,
    real_metrics: dict[str, object],
    output: Path,
    ledger: StageLedger,
) -> None:
    real_metrics["passed"] = False
    real_metrics["failed_stage"] = stage
    _persist_real(output, real_metrics)
    ledger.fail(stage, message)
    raise RealOnlyGateFailure(message)


def _run_pipeline(
    *,
    protocol_path: Path,
    project_root: Path,
    output: Path,
    unlock_downstream: bool,
    startup_checkpoint_sha256: str | None,
    ledger: StageLedger,
) -> tuple[dict[str, object], dict[str, object] | None]:
    ledger.start("protocol_and_manifest")
    protocol = load_protocol(protocol_path)
    verify_frozen_definition(protocol)
    manifest, sources, manifest_path, manifest_hash = load_and_validate_manifest(
        protocol, project_root
    )
    definition_sha256 = feature_cache_definition_sha256(protocol)
    runner_path = Path(__file__).resolve()
    module_path = Path(pc.__file__).resolve()
    identities = {
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(runner_path),
        "phase_closure_module_sha256": sha256_file(module_path),
        "manifest_sha256": manifest_hash,
        "bank_sha256": BANK_SHA256,
        "feature_cache_definition_sha256": definition_sha256,
    }
    real_metrics: dict[str, object] = {
        **identities,
        "manifest_path": str(manifest_path),
        "sources": sources,
        "bank": {
            "group_names": list(FEATURE_COLUMNS),
            "triplet_counts": [len(group.triplets) for group in pc.GROUPS],
            "frequency_reuse_audit": pc.frequency_reuse_audit(),
        },
        "passed": False,
    }
    ledger.complete("protocol_and_manifest", {"manifest_sha256": manifest_hash})

    checkpoint_path = output / "real_only_pass_checkpoint.json"
    real_metrics_path = output / "real_only_metrics.json"
    reference_path = output / "phase_closure_reference.npz"
    if unlock_downstream:
        if startup_checkpoint_sha256 is None:
            raise RealOnlyGateFailure(
                "--unlock-downstream requires a pass checkpoint present at process startup"
            )

        def validate_startup_checkpoint() -> dict[str, object]:
            if sha256_file(checkpoint_path) != startup_checkpoint_sha256:
                raise RealOnlyGateFailure(
                    "The pre-existing unlock checkpoint changed during this invocation"
                )
            return validate_unlock_checkpoint(
                checkpoint_path,
                expected_identities=identities,
                real_metrics_path=real_metrics_path,
                reference_path=reference_path,
            )

        ledger.start("preexisting_real_only_checkpoint")
        checkpoint = validate_startup_checkpoint()
        persisted_real = json.loads(real_metrics_path.read_text(encoding="utf-8"))
        if not all_real_gates_passed(persisted_real):
            raise RealOnlyGateFailure("Persisted real-only metrics do not pass every gate")
        if any(str(persisted_real.get(key, "")) != value for key, value in identities.items()):
            raise RealOnlyGateFailure("Persisted real-only metric identities changed")
        normalizer, selected_indices = load_frozen_reference(
            reference_path, definition_sha256=definition_sha256
        )
        threshold = float(checkpoint["threshold"])
        ledger.complete("preexisting_real_only_checkpoint")
        ledger.start("downstream_boundary")
        downstream = guarded_downstream_dispatch(
            persisted_real,
            unlock_downstream=True,
            checkpoint_validator=validate_startup_checkpoint,
            downstream_loader=lambda: run_downstream(
                protocol,
                project_root,
                output,
                normalizer,
                selected_indices,
                threshold,
                definition_sha256,
            ),
        )
        if downstream is None:  # pragma: no cover - guarded explicit unlock cannot return None
            raise RuntimeError("Explicit downstream unlock returned no result")
        atomic_write_json(output / "metrics.json", downstream)
        write_report(output / "report.md", persisted_real, downstream)
        ledger.complete("downstream_boundary", {"deferred_access": True})
        return persisted_real, downstream

    cache_root = output / "cache_real"

    ledger.start("direction_fit")
    normalizer, selection, direction_gate = fit_direction_stage(
        role_rows(manifest, protocol, "direction_fit"),
        cache_root,
        protocol,
        output,
        definition_sha256,
    )
    real_metrics["direction_gate"] = direction_gate
    if not direction_gate["passed"]:
        _fail_real_gate(
            stage="direction_fit",
            message="Direction/translation/stability gate failed; later real roles and downstream are forbidden",
            real_metrics=real_metrics,
            output=output,
            ledger=ledger,
        )
    save_frozen_reference(reference_path, normalizer, selection, definition_sha256)
    ledger.complete("direction_fit", {"selected_groups": len(selection.indices)})

    ledger.start("surrogate_positive_control")
    surrogate_gate = surrogate_positive_control_stage(
        role_rows(manifest, protocol, "surrogate_gate"),
        cache_root,
        protocol,
        normalizer,
        selection,
        output,
        definition_sha256,
    )
    real_metrics["surrogate_gate"] = surrogate_gate
    if not surrogate_gate["passed"]:
        _fail_real_gate(
            stage="surrogate_positive_control",
            message="Disjoint phase-jitter positive-control gate failed",
            real_metrics=real_metrics,
            output=output,
            ledger=ledger,
        )
    ledger.complete("surrogate_positive_control")

    ledger.start("gaussian_negative_control")
    gaussian_gate = gaussian_negative_control_stage(
        role_rows(manifest, protocol, "negative_control"),
        cache_root,
        protocol,
        normalizer,
        selection,
        output,
        definition_sha256,
    )
    real_metrics["gaussian_gate"] = gaussian_gate
    if not gaussian_gate["passed"]:
        _fail_real_gate(
            stage="gaussian_negative_control",
            message="Circular positive-real Gaussian negative-control gate failed",
            real_metrics=real_metrics,
            output=output,
            ledger=ledger,
        )
    ledger.complete("gaussian_negative_control")

    ledger.start("threshold_calibration")
    threshold_metadata = role_rows(manifest, protocol, "threshold_calibration")
    threshold_verified = verify_declared_image_contents(threshold_metadata)
    threshold_originals = ensure_feature_rows(
        threshold_metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=threshold_verified,
    )
    threshold_scores = _score_features(threshold_originals, normalizer, selection)
    atomic_write_csv(output / "threshold_calibration_scores.csv", threshold_scores)
    threshold, source_thresholds = freeze_threshold(
        threshold_scores,
        sources,
        float(protocol["threshold"]["per_source_quantile"]),
    )
    real_metrics["threshold"] = threshold
    real_metrics["source_thresholds"] = source_thresholds
    real_metrics["threshold_calibration_near_degeneracy_audit"] = aggregate_near_degeneracy(
        threshold_originals
    )
    ledger.complete("threshold_calibration", {"threshold": threshold})

    ledger.start("heldout")
    heldout_metadata = role_rows(manifest, protocol, "heldout")
    heldout_verified = verify_declared_image_contents(heldout_metadata)
    heldout_originals = ensure_feature_rows(
        heldout_metadata,
        cache_root,
        definition_sha256=definition_sha256,
        verified_identities=heldout_verified,
    )
    heldout_scores = _score_features(heldout_originals, normalizer, selection)
    atomic_write_csv(output / "heldout_scores.csv", heldout_scores)
    final_gate = heldout_gate(
        heldout_scores,
        threshold,
        source_thresholds,
        sources,
        protocol,
    )
    final_gate["near_degeneracy_audit"] = aggregate_near_degeneracy(heldout_originals)
    real_metrics["heldout_gate"] = final_gate
    real_metrics["passed"] = bool(final_gate["passed"])
    _persist_real(output, real_metrics)
    if not final_gate["passed"]:
        _fail_real_gate(
            stage="heldout",
            message="Heldout/LOSO FPR gate failed; deferred access is forbidden",
            real_metrics=real_metrics,
            output=output,
            ledger=ledger,
        )
    ledger.complete("heldout")

    checkpoint = write_unlock_checkpoint(
        checkpoint_path,
        real_metrics_path=real_metrics_path,
        reference_path=reference_path,
        identities=identities,
        real_metrics=real_metrics,
    )
    real_metrics["unlock_checkpoint"] = {
        "path": str(checkpoint_path),
        "sha256": sha256_file(checkpoint_path),
        "identities": checkpoint["identities"],
    }
    # The checkpoint identifies the already-persisted gate result.  Record its
    # own identity in a second atomic metrics write; the validator intentionally
    # compares against the checkpoint's earlier metrics hash.
    atomic_write_json(output / "real_only_metrics_with_checkpoint.json", real_metrics)
    write_report(output / "report.md", real_metrics, None)

    ledger.start("downstream_boundary")
    downstream = guarded_downstream_dispatch(
        real_metrics,
        unlock_downstream=False,
        checkpoint_validator=lambda: validate_unlock_checkpoint(
            checkpoint_path,
            expected_identities=identities,
            real_metrics_path=real_metrics_path,
            reference_path=reference_path,
        ),
        downstream_loader=lambda: run_downstream(
            protocol,
            project_root,
            output,
            normalizer,
            selection,
            threshold,
            definition_sha256,
        ),
    )
    if downstream is None:
        ledger.complete("downstream_boundary", {"deferred_access": False})
    else:
        atomic_write_json(output / "metrics.json", downstream)
        write_report(output / "report.md", real_metrics, downstream)
        ledger.complete("downstream_boundary", {"deferred_access": True})
    return real_metrics, downstream


def run_pipeline(
    *,
    protocol_path: Path,
    project_root: Path,
    output: Path,
    unlock_downstream: bool = False,
) -> tuple[dict[str, object], dict[str, object] | None]:
    output.mkdir(parents=True, exist_ok=True)
    startup_checkpoint_sha256: str | None = None
    if unlock_downstream:
        checkpoint_at_start = output / "real_only_pass_checkpoint.json"
        if not checkpoint_at_start.is_file():
            raise RealOnlyGateFailure(
                "--unlock-downstream requires real_only_pass_checkpoint.json "
                "to exist before process startup; run the default real-only stage first"
            )
        startup_checkpoint_sha256 = sha256_file(checkpoint_at_start)
    # A new invocation starts locked even if the directory contains artifacts
    # from an older explicitly-unlocked run.  Consumers must consult this
    # current-run marker rather than infer access from stale file presence.
    atomic_write_json(
        output / "downstream_access_state.json",
        {
            "unlocked_for_current_run": False,
            "deferred_files_accessed_in_current_run": False,
        },
    )
    ledger = StageLedger(output / "run_state.json")
    try:
        result = _run_pipeline(
            protocol_path=protocol_path,
            project_root=project_root,
            output=output,
            unlock_downstream=unlock_downstream,
            startup_checkpoint_sha256=startup_checkpoint_sha256,
            ledger=ledger,
        )
    except Exception as error:
        if ledger.status != "failed":
            ledger.fail(ledger.current_stage or "unknown", f"{type(error).__name__}: {error}")
        atomic_write_json(
            output / "last_error.json",
            {
                "stage": ledger.current_stage,
                "type": type(error).__name__,
                "message": str(error),
            },
        )
        raise
    ledger.finish()
    if result[1] is not None:
        atomic_write_json(
            output / "downstream_access_state.json",
            {
                "unlocked_for_current_run": True,
                "deferred_files_accessed_in_current_run": True,
                "deferred_csv_sha256": result[1]["deferred_csv_sha256"],
            },
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen staged real-only phase-closure pilot"
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("realonly_phase_closure_protocol.json")
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_phase_closure")
    )
    parser.add_argument(
        "--unlock-downstream",
        action="store_true",
        help=(
            "Explicitly unlock deferred GenImage/Chameleon CSV access, but only "
            "after all real gates pass and the persisted identity checkpoint validates"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    protocol_path = resolve_path(project_root, args.protocol).resolve()
    output = resolve_path(project_root, args.output).resolve()
    run_pipeline(
        protocol_path=protocol_path,
        project_root=project_root,
        output=output,
        unlock_downstream=bool(args.unlock_downstream),
    )


if __name__ == "__main__":
    main()
