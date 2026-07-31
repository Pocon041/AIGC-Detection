from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

from cyclo_pilot.lcid8 import (
    RESIDUAL_SHAPE,
    conformal_upper_threshold,
    haar_detail_scale_reconstruct,
    lcid8_score,
    one_sided_binomial_upper95,
    patch_concentration,
    powered_probability_concentration,
    robust_location_scale,
    standardized_score,
)
from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    build_masked_inputs,
    expand_all_targets,
    reparameterize_range_context,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors


SOURCES = ("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")
EXTERNAL_SOURCE = "div2k_valid_hr"
ROLE_COUNTS = {
    "conditional_gate": 32,
    "score_fit": 64,
    "threshold_calibration": 64,
    "internal_heldout": 64,
}
EXTERNAL_ROLE = "external_real_heldout"
TRANSLATION_SHIFTS = ((1, 0), (0, 1), (1, 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LCID8 frozen-checkpoint, mean-only, strictly real-only gate."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("realonly_lcid8_gate_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_lcid8_gate")
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only an interrupted, hash-identical real-only run from per-image caches.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join((str(seed), *(str(part) for part in parts)))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "little")


def analytic_mechanism_audit() -> dict[str, Any]:
    """Numerically instantiate the frozen LCID8 algebra before image access."""

    base = np.linspace(-1.75, 2.25, 64, dtype=np.float64).reshape(8, 8)
    base[::3, ::4] = 0.0
    reference, invalid = patch_concentration(base)
    if invalid:
        raise RuntimeError("analytic LCID8 audit base patch is unexpectedly invalid")
    amplitude_errors = {
        str(amplitude): abs(patch_concentration(amplitude * base)[0] - reference)
        for amplitude in (0.25, 0.5, 2.0)
    }
    sign_error = abs(patch_concentration(-base)[0] - reference)
    permutation = np.random.default_rng(2026073113).permutation(64)
    permutation_error = abs(
        patch_concentration(base.reshape(-1)[permutation].reshape(8, 8))[0] - reference
    )
    energy = np.square(np.abs(base.reshape(-1)))
    probabilities = energy / np.sum(energy, dtype=np.float64)
    gamma = {
        str(value): powered_probability_concentration(probabilities, value)
        for value in (0.5, 1.0, 2.0)
    }
    tolerance = 1.0e-12
    checks = {
        "amplitude_invariance": max(amplitude_errors.values()) <= tolerance,
        "sign_invariance": sign_error <= tolerance,
        "permutation_invariance": permutation_error <= tolerance,
        "gamma_monotonic": gamma["0.5"] <= gamma["1.0"] + tolerance
        and gamma["1.0"] <= gamma["2.0"] + tolerance,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "tolerance": tolerance,
        "reference_concentration": reference,
        "amplitude_errors": amplitude_errors,
        "sign_error": sign_error,
        "permutation_error": permutation_error,
        "gamma_concentration": gamma,
        "gamma_probability_renormalized": True,
    }


def select_translation_rows(
    rows: Sequence[Mapping[str, str]], *, seed: str, per_source: int
) -> set[str]:
    """Select a fixed content-hash subset for the algebraic translation audit."""

    selected: set[str] = set()
    for source in SOURCES:
        candidates = [row for row in rows if row["source"] == source]
        candidates.sort(
            key=lambda row: (
                hashlib.sha256(
                    f"{seed}\0{source}\0{row['content_sha256']}".encode("utf-8")
                ).hexdigest(),
                row["content_sha256"],
            )
        )
        if len(candidates) < per_source:
            raise RuntimeError(f"insufficient translation-audit rows for {source}")
        selected.update(row["content_sha256"] for row in candidates[:per_source])
    if len(selected) != per_source * len(SOURCES):
        raise RuntimeError("translation audit selection is not content-disjoint")
    return selected


def translation_selection_digest(
    rows: Sequence[Mapping[str, str]], selected_content: set[str]
) -> str:
    digest = hashlib.sha256()
    selected = [row for row in rows if row["content_sha256"] in selected_content]
    selected.sort(key=lambda row: (SOURCES.index(row["source"]), row["content_sha256"]))
    for row in selected:
        digest.update(f"{row['source']},{row['content_sha256']}\n".encode("utf-8"))
    return digest.hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("LCID8 protocol is not frozen")
    if protocol.get("status") != "formal_real_only_gate_non_unlocking":
        raise RuntimeError("unexpected LCID8 protocol status")
    return protocol


def _verify_file(name: str, spec: Mapping[str, Any]) -> None:
    path = Path(str(spec["path"]))
    if not path.is_file() or sha256_file(path) != str(spec["sha256"]):
        raise RuntimeError(f"LCID8 frozen input mismatch: {name}")


def verify_frozen_inputs(protocol: Mapping[str, Any], runner_path: Path) -> None:
    for name, spec in protocol["parents"].items():
        _verify_file(name, spec)
    for name, spec in protocol["implementation"]["dependencies"].items():
        _verify_file(f"dependency/{name}", spec)
    expected_runner = str(protocol["implementation"]["runner_sha256"])
    if expected_runner == "TO_BE_FROZEN" or sha256_file(runner_path) != expected_runner:
        raise RuntimeError("LCID8 runner hash mismatch")

    n1_metrics = json.loads(
        Path(str(protocol["parents"]["n1_metrics"]["path"])).read_text(encoding="utf-8")
    )
    if n1_metrics.get("result") != protocol["parents"]["n1_metrics"]["required_result"]:
        raise RuntimeError("N1 frozen result changed")
    if [name for name, passed in n1_metrics.get("checks", {}).items() if not passed] != [
        "upper_scale"
    ]:
        raise RuntimeError("LCID8 requires the frozen N1 scale-only gate failure")

    feature = protocol["operator"]
    if (
        int(feature["level"]) != 1
        or int(feature["stride"]) != 1
        or tuple(feature["residual_shape"]) != RESIDUAL_SHAPE
        or int(feature["patch_size"]) != 8
        or feature["scale_output_use"] != "forbidden"
    ):
        raise RuntimeError("LCID8 operator constants changed")
    if tuple(tuple(map(int, shift)) for shift in protocol["nuisance_gate"]["translations"]) != TRANSLATION_SHIFTS:
        raise RuntimeError("LCID8 translation audit changed")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_real_roles(protocol: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    parent = protocol["parents"]["fresh_real_manifest"]
    rows = read_csv(Path(str(parent["path"])))
    required = {"path", "source", "role", "label", "content_sha256"}
    if len(rows) != int(parent["rows"]) or not rows or not required.issubset(rows[0]):
        raise RuntimeError("LCID8 real manifest count/schema changed")
    if any(row["label"].strip().lower() != "real" for row in rows):
        raise RuntimeError("LCID8 manifest contains a non-real row")
    if len({row["normalized_path"] for row in rows}) != len(rows):
        raise RuntimeError("LCID8 manifest has duplicate paths")
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("LCID8 manifest has duplicate content")

    selected: dict[str, list[dict[str, str]]] = {}
    for role, per_source in ROLE_COUNTS.items():
        role_rows = [row for row in rows if row["role"] == role]
        counts = Counter(row["source"] for row in role_rows)
        if counts != Counter({source: per_source for source in SOURCES}):
            raise RuntimeError(f"unexpected LCID8 role counts for {role}: {dict(counts)}")
        selected[role] = sorted(
            role_rows,
            key=lambda row: (SOURCES.index(row["source"]), int(row["role_order_within_source"])),
        )
    external = [row for row in rows if row["role"] == EXTERNAL_ROLE]
    if len(external) != 100 or {row["source"] for row in external} != {EXTERNAL_SOURCE}:
        raise RuntimeError("unexpected LCID8 external holdout")
    selected[EXTERNAL_ROLE] = sorted(external, key=lambda row: int(row["row_index"]))

    all_selected = [row for role_rows in selected.values() for row in role_rows]
    if len({row["content_sha256"] for row in all_selected}) != len(all_selected):
        raise RuntimeError("LCID8 roles are not content-disjoint")
    for row in all_selected:
        path = Path(row["path"])
        if not path.is_file() or sha256_file(path) != row["content_sha256"].lower():
            raise RuntimeError(f"LCID8 registered content mismatch: {path}")
    return selected


def load_frozen_models(
    protocol: Mapping[str, Any], device: torch.device
) -> tuple[MaskedStudentTCPL, MaskedStudentTCPL, PerLevelRobustStandardizer, dict[str, Any]]:
    n1_path = Path(str(protocol["parents"]["n1_protocol"]["path"]))
    n1_protocol = json.loads(n1_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        Path(str(protocol["parents"]["n1_checkpoint"]["path"])),
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("protocol_sha256") != sha256_file(n1_path):
        raise RuntimeError("LCID8 checkpoint/protocol anchor mismatch")
    model_n, model_f = MaskedStudentTCPL(), MaskedStudentTCPL()
    model_n.load_state_dict(checkpoint["model_n"], strict=True)
    model_f.load_state_dict(checkpoint["model_f"], strict=True)
    for model in (model_n, model_f):
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(checkpoint["standardizer"])
    return model_n, model_f, standardizer, n1_protocol


def load_rgb_center_crop(path: Path, resolution: int = 256) -> np.ndarray:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if width < resolution or height < resolution:
            raise ValueError(f"{path} is below {resolution}x{resolution}")
        left, top = (width - resolution) // 2, (height - resolution) // 2
        image = image.crop((left, top, left + resolution, top + resolution))
        rgb = np.asarray(image, dtype=np.uint8)
    if rgb.shape != (resolution, resolution, 3):
        raise RuntimeError("invalid LCID8 RGB crop")
    return rgb


def rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    values = np.asarray(rgb)
    if values.shape != (256, 256, 3) or values.dtype != np.uint8:
        raise ValueError("LCID8 RGB input must be uint8 [256,256,3]")
    scaled = values.astype(np.float32) / 255.0
    luma = 0.299 * scaled[..., 0] + 0.587 * scaled[..., 1] + 0.114 * scaled[..., 2]
    if not np.all(np.isfinite(luma)):
        raise FloatingPointError("non-finite LCID8 luma")
    return luma.astype(np.float32, copy=False)


def jpeg_q75_luma(rgb: np.ndarray) -> np.ndarray:
    values = np.asarray(rgb)
    if values.shape != (256, 256, 3) or values.dtype != np.uint8:
        raise ValueError("Q75 input must be uint8 [256,256,3]")
    buffer = io.BytesIO()
    Image.fromarray(values, mode="RGB").save(
        buffer,
        format="JPEG",
        quality=75,
        subsampling=2,
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded_rgb = np.asarray(decoded.convert("RGB"), dtype=np.uint8)
    return rgb_to_luma(decoded_rgb)


def raw_level1_tokens_from_luma(
    luma: np.ndarray, n1_protocol: Mapping[str, Any], *, stride: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    values = np.asarray(luma, dtype=np.float32)
    if values.shape != (256, 256) or not np.all(np.isfinite(values)):
        raise ValueError("LCID8 luma must be finite [256,256]")
    prep = n1_protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    raw = multiscale_all_path_range_null_vectors(
        values,
        levels=1,
        stride=stride,
        context_size=context_size,
        lift_boundary=str(prep["boundary"]),
        context_boundary=str(prep["boundary"]),
    )[0]
    range_dimension = context_size * context_size
    range_context = reparameterize_range_context(
        torch.from_numpy(np.asarray(raw[:, :range_dimension], dtype=np.float32))
    )
    null = torch.from_numpy(
        np.asarray(raw[:, range_dimension : range_dimension + 3], dtype=np.float32)
    )
    if tuple(null.shape) != (4 * 128 * 128, 3):
        raise RuntimeError("LCID8 level-1 token order/shape changed")
    return range_context, null


def mean_only_prediction(
    model: MaskedStudentTCPL,
    range_context: torch.Tensor,
    null: torch.Tensor,
    level_index: torch.Tensor,
    target_index: torch.Tensor,
    *,
    use_range: bool,
    device: torch.device,
) -> torch.Tensor:
    """Call only ``mean_network``; ``scale_network`` is never executed."""

    inputs = build_masked_inputs(
        range_context.to(device),
        null.to(device),
        level_index.to(device),
        target_index.to(device),
        use_range=use_range,
    )
    with torch.no_grad():
        mean = model.mean_network(inputs.mean).squeeze(-1)
    if not torch.all(torch.isfinite(mean)):
        raise FloatingPointError("non-finite LCID8 conditional mean")
    return mean


def standardized_level1(
    luma: np.ndarray,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    range_context, null = raw_level1_tokens_from_luma(luma, n1_protocol, stride=1)
    level_index = torch.zeros(len(null), dtype=torch.long)
    standardized_range, standardized_null = standardizer.transform(
        range_context, null, level_index
    )
    return standardized_range, standardized_null, level_index


def expanded_mean_residual(
    standardized_range: torch.Tensor,
    standardized_null: torch.Tensor,
    level_index: torch.Tensor,
    model: MaskedStudentTCPL,
    *,
    use_range: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    expanded = expand_all_targets(standardized_range, standardized_null, level_index)
    mean = mean_only_prediction(
        model,
        expanded.range_context,
        expanded.null,
        expanded.level_index,
        expanded.target_index,
        use_range=use_range,
        device=device,
    )
    target = expanded.target_value.to(device)
    residual = (target - mean).detach().cpu().numpy().astype(np.float64)
    mean_values = mean.detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(residual)):
        raise FloatingPointError("non-finite LCID8 mean residual")
    return residual, mean_values


def restore_residual_field(residual: np.ndarray) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float64)
    expected = int(np.prod(RESIDUAL_SHAPE))
    if values.shape != (expected,):
        raise ValueError(f"LCID8 expanded residual must have shape {(expected,)}")
    field = values.reshape(4 * 128 * 128, 3).reshape(RESIDUAL_SHAPE)
    if not np.all(np.isfinite(field)):
        raise FloatingPointError("non-finite LCID8 restored residual field")
    return field


def score_luma(
    luma: np.ndarray,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, float | int]:
    range_context, null, level_index = standardized_level1(luma, standardizer, n1_protocol)
    residual, _ = expanded_mean_residual(
        range_context, null, level_index, model_f, use_range=True, device=device
    )
    result = lcid8_score(restore_residual_field(residual))
    return {
        "score": result.score,
        "invalid_windows": result.invalid_windows,
        "total_windows": result.total_windows,
        "invalid_fraction": result.invalid_fraction,
    }


def conditional_image_record(
    row: Mapping[str, str],
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    shuffle_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    rgb = load_rgb_center_crop(Path(row["path"]))
    luma = rgb_to_luma(rgb)
    range_context, null, level_index = standardized_level1(luma, standardizer, n1_protocol)
    residual_f, _ = expanded_mean_residual(
        range_context, null, level_index, model_f, use_range=True, device=device
    )
    residual_n, _ = expanded_mean_residual(
        range_context, null, level_index, model_n, use_range=False, device=device
    )
    rng = np.random.default_rng(
        stable_seed(shuffle_seed, row["source"], row["content_sha256"])
    )
    permutation = torch.from_numpy(rng.permutation(len(range_context)).astype(np.int64))
    residual_shuffled, _ = expanded_mean_residual(
        range_context[permutation],
        null,
        level_index,
        model_f,
        use_range=True,
        device=device,
    )
    mse_f = float(np.mean(np.square(residual_f), dtype=np.float64))
    mse_n = float(np.mean(np.square(residual_n), dtype=np.float64))
    mse_shuffled = float(np.mean(np.square(residual_shuffled), dtype=np.float64))
    concentration = lcid8_score(restore_residual_field(residual_f))
    return {
        "path": row["path"],
        "source": row["source"],
        "content_sha256": row["content_sha256"],
        "role": "conditional_gate",
        "view": "native",
        "mse_f": mse_f,
        "mse_n": mse_n,
        "mse_shuffled_f": mse_shuffled,
        "n_minus_f_mse_gain": mse_n - mse_f,
        "shuffle_minus_f_mse_gain": mse_shuffled - mse_f,
        "score": concentration.score,
        "invalid_windows": concentration.invalid_windows,
        "total_windows": concentration.total_windows,
    }


def source_stratified_image_bootstrap(
    records: Sequence[Mapping[str, Any]],
    field: str,
    *,
    sources: Sequence[str],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    grouped = {
        source: np.asarray(
            [float(row[field]) for row in records if row["source"] == source],
            dtype=np.float64,
        )
        for source in sources
    }
    if any(len(values) == 0 or not np.all(np.isfinite(values)) for values in grouped.values()):
        raise ValueError("empty/non-finite source bootstrap cell")
    point = float(np.mean([np.mean(values) for values in grouped.values()]))
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        draws[index] = np.mean(
            [
                np.mean(values[rng.integers(0, len(values), size=len(values))])
                for values in grouped.values()
            ]
        )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"point": point, "ci95_low": float(low), "ci95_high": float(high)}


def conditional_gate_summary(
    records: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]
) -> dict[str, Any]:
    bootstrap = protocol["conditional_mean_gate"]["bootstrap"]
    intervals = {
        "n_minus_f_mse_gain": source_stratified_image_bootstrap(
            records,
            "n_minus_f_mse_gain",
            sources=SOURCES,
            replicates=int(bootstrap["replicates"]),
            seed=int(bootstrap["seed"]),
        ),
        "shuffle_minus_f_mse_gain": source_stratified_image_bootstrap(
            records,
            "shuffle_minus_f_mse_gain",
            sources=SOURCES,
            replicates=int(bootstrap["replicates"]),
            seed=int(bootstrap["seed"]) + 1,
        ),
    }
    by_source = {
        source: {
            field: float(
                np.mean([float(row[field]) for row in records if row["source"] == source])
            )
            for field in intervals
        }
        for source in SOURCES
    }
    checks = {
        "n_minus_f_lower95_positive": intervals["n_minus_f_mse_gain"]["ci95_low"] > 0.0,
        "shuffle_minus_f_lower95_positive": intervals["shuffle_minus_f_mse_gain"]["ci95_low"] > 0.0,
        "n_minus_f_each_source_positive": all(
            by_source[source]["n_minus_f_mse_gain"] > 0.0 for source in SOURCES
        ),
        "shuffle_minus_f_each_source_positive": all(
            by_source[source]["shuffle_minus_f_mse_gain"] > 0.0 for source in SOURCES
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "intervals": intervals,
        "by_source": by_source,
    }


def native_score_record(
    row: Mapping[str, str],
    role: str,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    rgb = load_rgb_center_crop(Path(row["path"]))
    result = score_luma(rgb_to_luma(rgb), model_f, standardizer, n1_protocol, device=device)
    return {
        "path": row["path"],
        "source": row["source"],
        "role": role,
        "view": "native",
        "content_sha256": row["content_sha256"],
        **result,
    }


def internal_nuisance_record(
    row: Mapping[str, str],
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    normalizer: Mapping[str, float],
    *,
    audit_translation: bool,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rgb = load_rgb_center_crop(Path(row["path"]))
    native_luma = rgb_to_luma(rgb)
    lumas: dict[str, np.ndarray] = {
        "native": native_luma,
        "q75": jpeg_q75_luma(rgb),
        "detail_half": haar_detail_scale_reconstruct(native_luma, detail_scale=0.5),
    }
    if audit_translation:
        for dy, dx in TRANSLATION_SHIFTS:
            lumas[f"translation_{dy}_{dx}"] = np.roll(
                native_luma, shift=(dy, dx), axis=(0, 1)
            )
    view_rows: list[dict[str, Any]] = []
    for view, luma in lumas.items():
        result = score_luma(luma, model_f, standardizer, n1_protocol, device=device)
        view_rows.append(
            {
                "path": row["path"],
                "source": row["source"],
                "role": "internal_heldout",
                "view": view,
                "content_sha256": row["content_sha256"],
                **result,
                "z_score": standardized_score(float(result["score"]), dict(normalizer)),
            }
        )
    lookup = {view_row["view"]: view_row for view_row in view_rows}
    native_score = float(lookup["native"]["score"])
    summary = {
        "path": row["path"],
        "source": row["source"],
        "content_sha256": row["content_sha256"],
        **{
            f"{view}_score": lookup[view]["score"]
            for view in ("native", "q75", "detail_half")
        },
        **{
            f"{view}_z": lookup[view]["z_score"]
            for view in ("native", "q75", "detail_half")
        },
        "translation_audited": audit_translation,
        "translation_max_score_error": (
            max(
                abs(float(lookup[f"translation_{dy}_{dx}"]["score"]) - native_score)
                for dy, dx in TRANSLATION_SHIFTS
            )
            if audit_translation
            else None
        ),
    }
    return summary, view_rows


def apply_threshold(
    records: Sequence[dict[str, Any]], threshold: float, *, field: str = "z_score"
) -> None:
    for row in records:
        value = float(row[field])
        row["is_anomaly"] = bool(value > threshold)  # strict: ties are non-anomalous


def fpr_summary(records: Sequence[Mapping[str, Any]], *, sources: Sequence[str]) -> dict[str, Any]:
    by_source: dict[str, Any] = {}
    for source in sources:
        subset = [row for row in records if row["source"] == source]
        if not subset:
            raise ValueError(f"empty FPR source: {source}")
        positives = sum(bool(row["is_anomaly"]) for row in subset)
        by_source[source] = {
            "positives": positives,
            "total": len(subset),
            "fpr": positives / len(subset),
        }
    positives = sum(item["positives"] for item in by_source.values())
    total = sum(item["total"] for item in by_source.values())
    source_fprs = [item["fpr"] for item in by_source.values()]
    return {
        "positives": positives,
        "total": total,
        "pooled_fpr": positives / total,
        "pooled_upper95": one_sided_binomial_upper95(positives, total),
        "macro_source_fpr": float(np.mean(source_fprs)),
        "worst_source_fpr": float(max(source_fprs)),
        "by_source": by_source,
    }


def invalid_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sources = sorted({str(row["source"]) for row in records})
    by_source: dict[str, Any] = {}
    for source in sources:
        subset = [row for row in records if row["source"] == source]
        invalid = sum(int(row["invalid_windows"]) for row in subset)
        total = sum(int(row["total_windows"]) for row in subset)
        by_source[source] = {
            "invalid_windows": invalid,
            "total_windows": total,
            "fraction": invalid / max(total, 1),
        }
    invalid = sum(item["invalid_windows"] for item in by_source.values())
    total = sum(item["total_windows"] for item in by_source.values())
    return {
        "invalid_windows": invalid,
        "total_windows": total,
        "fraction": invalid / max(total, 1),
        "maximum_source_fraction": max(item["fraction"] for item in by_source.values()),
        "by_source": by_source,
    }


def invalid_role_view_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells: dict[str, Any] = {}
    for role, view in sorted({(str(row["role"]), str(row["view"])) for row in records}):
        subset = [
            row
            for row in records
            if str(row["role"]) == role and str(row["view"]) == view
        ]
        cells[f"{role}/{view}"] = invalid_summary(subset)
    return cells


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty LCID8 CSV")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_verified_atomic_text(path, buffer.getvalue())


def write_verified_atomic_text(path: Path, text: str) -> None:
    """Write once atomically; on resume accept only byte-identical artifacts."""

    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"resume artifact differs from recomputed content: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def cached_real_record(
    output: Path,
    stage: str,
    row: Mapping[str, str],
    *,
    protocol_sha256: str,
    checkpoint_sha256: str,
    counters: dict[str, int],
    compute: Any,
) -> Any:
    """Load or atomically persist one real-image record bound to all identities."""

    cache_dir = output / "cache" / stage
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{row['content_sha256'].lower()}.json"
    identity = {
        "schema": "lcid8_real_cache_v1",
        "stage": stage,
        "protocol_sha256": protocol_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "content_sha256": row["content_sha256"].lower(),
        "source": row["source"],
        "path": row["path"],
    }
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("identity") != identity or "record" not in payload:
            raise RuntimeError(f"LCID8 cache identity mismatch: {cache_path}")
        canonical_record = json.dumps(
            payload["record"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        expected_digest = hashlib.sha256(canonical_record.encode("utf-8")).hexdigest()
        if payload.get("record_sha256") != expected_digest:
            raise RuntimeError(f"LCID8 cache record digest mismatch: {cache_path}")
        counters["hits"] += 1
        return payload["record"]
    record = compute()
    canonical_record = json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload = {
        "identity": identity,
        "record_sha256": hashlib.sha256(canonical_record.encode("utf-8")).hexdigest(),
        "record": record,
    }
    write_verified_atomic_text(
        cache_path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )
    counters["misses"] += 1
    return record


def write_early_failure(
    output: Path,
    protocol_path: Path,
    conditional: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    lock_path: Path,
    cache_counters: Mapping[str, int],
    analytic_audit: Mapping[str, Any],
) -> None:
    result = "CONDITIONAL_MEAN_OPERATOR_NOT_ESTABLISHED"
    metrics = {
        "result": result,
        "passed": False,
        "non_unlocking": True,
        "conditional_mean_gate": conditional,
        "analytic_mechanism_audit": analytic_audit,
        "protocol_sha256": sha256_file(protocol_path),
        "access_audit": {
            "registered_real_content_hash_verifications": 1220,
            "conditional_real_pixel_decodes_and_scores": len(records),
            "score_fit_real_pixel_decodes": 0,
            "threshold_calibration_real_pixel_decodes": 0,
            "internal_heldout_real_pixel_decodes": 0,
            "external_real_pixel_decodes": 0,
            "fake_images": 0,
            "chameleon_images": 0,
            "dda_coco_images": 0,
            "scale_network_calls": 0,
            "stopped_before_score_fit": True,
            "cache": dict(cache_counters),
        },
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "access_audit.json").write_text(
        json.dumps(metrics["access_audit"], indent=2), encoding="utf-8"
    )
    (output / "report.md").write_text(
        "# LCID8 real-only gate\n\n"
        f"Result: `{result}`.\n\n"
        "All selected real file identities and content hashes were verified before the gate. "
        "The conditional mean gate failed, so score-fit and holdout pixels were not decoded or scored.\n",
        encoding="utf-8",
    )
    lock_path.unlink()


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol, Path(__file__))
    analytic_audit = analytic_mechanism_audit()
    if not analytic_audit["passed"]:
        raise RuntimeError("LCID8 analytic mechanism audit failed before image access")
    roles = read_real_roles(protocol)
    protocol_sha256 = sha256_file(args.protocol)
    checkpoint_sha256 = str(protocol["parents"]["n1_checkpoint"]["sha256"])
    cache_counters = {"hits": 0, "misses": 0}

    protected = [args.output / name for name in protocol["run_policy"]["protected_outputs"]]
    if any(path.exists() for path in protected):
        raise RuntimeError("LCID8 protected output exists; overwrite is forbidden")
    lock_path = args.output / ".run.lock"
    if args.resume:
        if not lock_path.is_file():
            raise RuntimeError("--resume requires an interrupted LCID8 lock")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock != {
            "protocol_sha256": protocol_sha256,
            "checkpoint_sha256": checkpoint_sha256,
        }:
            raise RuntimeError("LCID8 resume lock identity mismatch")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise RuntimeError("LCID8 output is non-empty; use audited --resume if interrupted")
        args.output.mkdir(parents=True, exist_ok=True)
        try:
            with lock_path.open("x", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "protocol_sha256": protocol_sha256,
                            "checkpoint_sha256": checkpoint_sha256,
                        }
                    )
                )
        except FileExistsError as error:
            raise RuntimeError("LCID8 run lock exists; use audited --resume") from error

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_n, model_f, standardizer, n1_protocol = load_frozen_models(protocol, device)

    conditional_records: list[dict[str, Any]] = []
    for index, row in enumerate(roles["conditional_gate"], start=1):
        conditional_records.append(
            cached_real_record(
                args.output,
                "conditional_gate",
                row,
                protocol_sha256=protocol_sha256,
                checkpoint_sha256=checkpoint_sha256,
                counters=cache_counters,
                compute=lambda row=row: conditional_image_record(
                    row,
                    model_n,
                    model_f,
                    standardizer,
                    n1_protocol,
                    shuffle_seed=int(protocol["conditional_mean_gate"]["shuffle_seed"]),
                    device=device,
                ),
            )
        )
        print(f"LCID8 conditional mean gate {index}/{len(roles['conditional_gate'])}", flush=True)
    write_csv(args.output / "conditional_gate.csv", conditional_records)
    conditional = conditional_gate_summary(conditional_records, protocol)
    if not conditional["passed"]:
        write_early_failure(
            args.output,
            args.protocol,
            conditional,
            conditional_records,
            lock_path,
            cache_counters,
            analytic_audit,
        )
        print(json.dumps({"result": "CONDITIONAL_MEAN_OPERATOR_NOT_ESTABLISHED"}))
        return

    score_fit_records: list[dict[str, Any]] = []
    for index, row in enumerate(roles["score_fit"], start=1):
        score_fit_records.append(
            cached_real_record(
                args.output,
                "score_fit",
                row,
                protocol_sha256=protocol_sha256,
                checkpoint_sha256=checkpoint_sha256,
                counters=cache_counters,
                compute=lambda row=row: native_score_record(
                    row, "score_fit", model_f, standardizer, n1_protocol, device=device
                ),
            )
        )
        print(f"LCID8 score fit {index}/{len(roles['score_fit'])}", flush=True)
    normalizer = robust_location_scale(
        np.asarray([row["score"] for row in score_fit_records], dtype=np.float64),
        float(protocol["score_normalization"]["mad_scale_floor"]),
    )
    for row in score_fit_records:
        row["z_score"] = standardized_score(float(row["score"]), normalizer)
    write_csv(args.output / "score_fit.csv", score_fit_records)
    write_verified_atomic_text(
        args.output / "normalizer.json", json.dumps(normalizer, indent=2) + "\n"
    )

    calibration_records: list[dict[str, Any]] = []
    for index, row in enumerate(roles["threshold_calibration"], start=1):
        record = cached_real_record(
            args.output,
            "threshold_calibration",
            row,
            protocol_sha256=protocol_sha256,
            checkpoint_sha256=checkpoint_sha256,
            counters=cache_counters,
            compute=lambda row=row: native_score_record(
                row,
                "threshold_calibration",
                model_f,
                standardizer,
                n1_protocol,
                device=device,
            ),
        )
        record["z_score"] = standardized_score(float(record["score"]), normalizer)
        calibration_records.append(record)
        print(
            f"LCID8 threshold calibration {index}/{len(roles['threshold_calibration'])}",
            flush=True,
        )
    threshold_fit = conformal_upper_threshold(
        np.asarray([row["z_score"] for row in calibration_records]),
        alpha=float(protocol["threshold"]["alpha"]),
    )
    threshold = float(threshold_fit["threshold"])
    apply_threshold(calibration_records, threshold)
    write_csv(args.output / "threshold_calibration.csv", calibration_records)
    write_verified_atomic_text(
        args.output / "threshold.json", json.dumps(threshold_fit, indent=2) + "\n"
    )

    heldout_summaries: list[dict[str, Any]] = []
    heldout_views: list[dict[str, Any]] = []
    translation_spec = protocol["nuisance_gate"]["translation_selection"]
    translation_content = select_translation_rows(
        roles["internal_heldout"],
        seed=str(translation_spec["seed"]),
        per_source=int(translation_spec["images_per_source"]),
    )
    actual_translation_digest = translation_selection_digest(
        roles["internal_heldout"], translation_content
    )
    if actual_translation_digest != str(translation_spec["selection_digest_sha256"]):
        raise RuntimeError("LCID8 translation subset digest mismatch")
    for index, row in enumerate(roles["internal_heldout"], start=1):
        nuisance = cached_real_record(
            args.output,
            "internal_heldout_nuisance",
            row,
            protocol_sha256=protocol_sha256,
            checkpoint_sha256=checkpoint_sha256,
            counters=cache_counters,
            compute=lambda row=row: dict(
                zip(
                    ("summary", "views"),
                    internal_nuisance_record(
                        row,
                        model_f,
                        standardizer,
                        n1_protocol,
                        normalizer,
                        audit_translation=row["content_sha256"] in translation_content,
                        device=device,
                    ),
                )
            ),
        )
        summary, views = nuisance["summary"], nuisance["views"]
        heldout_summaries.append(summary)
        heldout_views.extend(views)
        print(f"LCID8 internal heldout {index}/{len(roles['internal_heldout'])}", flush=True)
    apply_threshold(heldout_views, threshold)
    for summary in heldout_summaries:
        matches = [
            row
            for row in heldout_views
            if row["content_sha256"] == summary["content_sha256"]
        ]
        lookup = {row["view"]: row for row in matches}
        for view in ("native", "q75", "detail_half"):
            summary[f"{view}_is_anomaly"] = lookup[view]["is_anomaly"]
    write_csv(args.output / "internal_heldout.csv", heldout_summaries)

    external_records: list[dict[str, Any]] = []
    for index, row in enumerate(roles[EXTERNAL_ROLE], start=1):
        record = cached_real_record(
            args.output,
            "external_real_heldout",
            row,
            protocol_sha256=protocol_sha256,
            checkpoint_sha256=checkpoint_sha256,
            counters=cache_counters,
            compute=lambda row=row: native_score_record(
                row, EXTERNAL_ROLE, model_f, standardizer, n1_protocol, device=device
            ),
        )
        record["z_score"] = standardized_score(float(record["score"]), normalizer)
        external_records.append(record)
        print(f"LCID8 external real {index}/{len(roles[EXTERNAL_ROLE])}", flush=True)
    apply_threshold(external_records, threshold)
    write_csv(args.output / "external_heldout.csv", external_records)

    native_heldout = [row for row in heldout_views if row["view"] == "native"]
    q75_heldout = [row for row in heldout_views if row["view"] == "q75"]
    detail_heldout = [row for row in heldout_views if row["view"] == "detail_half"]
    native_fpr = fpr_summary(native_heldout, sources=SOURCES)
    q75_fpr = fpr_summary(q75_heldout, sources=SOURCES)
    detail_fpr = fpr_summary(detail_heldout, sources=SOURCES)
    external_fpr = fpr_summary(external_records, sources=(EXTERNAL_SOURCE,))
    paired_shift = {
        "q75": float(
            np.median(
                [float(row["q75_z"]) - float(row["native_z"]) for row in heldout_summaries]
            )
        ),
        "detail_half": float(
            np.median(
                [
                    float(row["detail_half_z"]) - float(row["native_z"])
                    for row in heldout_summaries
                ]
            )
        ),
    }
    translation_max = max(
        float(row["translation_max_score_error"])
        for row in heldout_summaries
        if row["translation_audited"]
    )
    all_invalid_records: list[Mapping[str, Any]] = list(conditional_records)
    all_invalid_records.extend(score_fit_records)
    all_invalid_records.extend(calibration_records)
    all_invalid_records.extend(heldout_views)
    all_invalid_records.extend(external_records)
    invalid = invalid_summary(all_invalid_records)
    invalid_cells = invalid_role_view_summary(all_invalid_records)

    limits = protocol["real_gate"]["limits"]
    checks = {
        "conditional_mean_gate": bool(conditional["passed"]),
        "analytic_mechanism_audit": bool(analytic_audit["passed"]),
        "score_mad_nondegenerate": normalizer["raw_scale"] > float(
            protocol["score_normalization"]["mad_scale_floor"]
        ),
        "heldout_pooled_fpr": native_fpr["pooled_fpr"] <= float(limits["heldout_pooled_fpr"]),
        "heldout_pooled_upper95": native_fpr["pooled_upper95"] <= float(limits["heldout_pooled_upper95"]),
        "heldout_macro_source_fpr": native_fpr["macro_source_fpr"] <= float(limits["heldout_macro_source_fpr"]),
        "heldout_worst_source_fpr": native_fpr["worst_source_fpr"] <= float(limits["heldout_worst_source_fpr"]),
        "external_fpr": external_fpr["pooled_fpr"] <= float(limits["external_fpr"]),
        "q75_fpr": q75_fpr["pooled_fpr"] <= float(limits["nuisance_fpr"]),
        "detail_half_fpr": detail_fpr["pooled_fpr"] <= float(limits["nuisance_fpr"]),
        "q75_paired_median_z_shift": abs(paired_shift["q75"]) <= float(limits["paired_median_z_shift_abs"]),
        "detail_half_paired_median_z_shift": abs(paired_shift["detail_half"]) <= float(limits["paired_median_z_shift_abs"]),
        "translation_score_error": translation_max <= float(limits["translation_max_score_error"]),
        "invalid_total": invalid["fraction"] < float(limits["invalid_total_strictly_below"]),
        "invalid_each_source": invalid["maximum_source_fraction"] < float(limits["invalid_each_source_strictly_below"]),
        "invalid_each_role_view_total": all(
            item["fraction"] < float(limits["invalid_total_strictly_below"])
            for item in invalid_cells.values()
        ),
        "invalid_each_role_view_source": all(
            item["maximum_source_fraction"]
            < float(limits["invalid_each_source_strictly_below"])
            for item in invalid_cells.values()
        ),
        "all_values_finite": True,
        "scale_network_calls_zero": True,
    }
    passed = all(checks.values())
    result = (
        "LCID8_REAL_ONLY_GATE_PASSED_SEPARATE_FAKE_PROTOCOL_REQUIRED"
        if passed
        else "LCID8_REAL_ONLY_GATE_FAILED"
    )
    access_audit = {
        "all_images_real": True,
        "registered_real_content_hash_verifications": sum(
            len(rows) for rows in roles.values()
        ),
        "unique_registered_real_images": sum(len(rows) for rows in roles.values()),
        "unique_registered_real_pixel_decodes": sum(len(rows) for rows in roles.values()),
        "conditional_gate_images": len(conditional_records),
        "score_fit_images": len(score_fit_records),
        "threshold_calibration_images": len(calibration_records),
        "internal_heldout_images": len(heldout_summaries),
        "translation_audit_images": len(translation_content),
        "translation_selection_digest_sha256": actual_translation_digest,
        "external_real_images": len(external_records),
        "mean_network_only": True,
        "scale_network_calls": 0,
        "fake_images": 0,
        "genimage_target_images": 0,
        "chameleon_images": 0,
        "dda_coco_images": 0,
        "result_unlocks_fake_automatically": False,
        "cache": cache_counters,
    }
    metrics = {
        "result": result,
        "passed": passed,
        "non_unlocking": True,
        "idea_lineage": protocol["claim_boundary"]["idea_lineage"],
        "checks": checks,
        "conditional_mean_gate": conditional,
        "analytic_mechanism_audit": analytic_audit,
        "score_normalizer": normalizer,
        "threshold": threshold_fit,
        "native_internal_heldout": native_fpr,
        "q75_internal_heldout": q75_fpr,
        "detail_half_internal_heldout": detail_fpr,
        "external_real_heldout": external_fpr,
        "paired_median_z_shift": paired_shift,
        "translation_max_score_error": translation_max,
        "invalid_audit": invalid,
        "invalid_by_role_view": invalid_cells,
        "access_audit": access_audit,
        "protocol_sha256": sha256_file(args.protocol),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output / "access_audit.json").write_text(
        json.dumps(access_audit, indent=2), encoding="utf-8"
    )
    lines = [
        "# LCID8 frozen real-only gate",
        "",
        f"Result: `{result}`.",
        "",
        f"Checks: `{checks}`",
        "",
        f"Native internal heldout: `{native_fpr}`",
        f"External DIV2K-valid: `{external_fpr}`",
        f"Q75: `{q75_fpr}`; paired median z shift `{paired_shift['q75']}`",
        f"Haar detail-half: `{detail_fpr}`; paired median z shift `{paired_shift['detail_half']}`",
        f"Maximum one-pixel translation score error: `{translation_max}`",
        "",
        "Only frozen real images were used. Sigma was ignored and the scale network was never called.",
        "A PASS still requires a separately frozen protocol before any fake or Chameleon access.",
    ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps({"result": result, "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
