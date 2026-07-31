from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import ntpath
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.special import digamma
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    expand_all_targets,
    reparameterize_range_context,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors


SOURCES = ("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")
GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
SCORE_NAMES = ("OW99", "PMED8", "PCVAR8_10", "PCC8_10", "low_D1")
PRIMARY_SCORE = "OW99"
DF = 5.0
MAD_TO_SIGMA = 1.482602218505602
EXPECTED_LEVEL1_SHAPE = (4, 64, 64, 3)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-shot third-block GenImage screen of frozen SRN level-1 "
            "residual aggregation operators."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("srn_level1_aggregation_third_block_protocol_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/exploratory_srn_level1_aggregation_third_block"),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_path(path: Path | str) -> str:
    return ntpath.normcase(ntpath.normpath(str(path).replace("/", "\\")))


def selection_key(seed: str, group: str, path: Path | str) -> str:
    payload = f"{seed}\0{group}\0{normalized_path(path)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("third-block aggregation protocol is not frozen")
    if protocol.get("status") != "exploratory_third_block_one_shot":
        raise RuntimeError("unexpected third-block aggregation protocol status")
    if protocol["evaluation"].get("primary") != PRIMARY_SCORE:
        raise RuntimeError("OW99 is not frozen as the primary score")
    if tuple(protocol["evaluation"].get("reported_scores", ())) != SCORE_NAMES:
        raise RuntimeError("reported score order changed")
    return protocol


def _verify_parent(name: str, parent: Mapping[str, Any]) -> None:
    path = Path(str(parent["path"]))
    if not path.is_file() or sha256_file(path) != str(parent["sha256"]):
        raise RuntimeError(f"third-block frozen parent mismatch: {name}")


def verify_frozen_inputs(protocol: Mapping[str, Any], runner_path: Path) -> None:
    for name, parent in protocol["parents"].items():
        _verify_parent(name, parent)
    for name, dependency in protocol["implementation"]["dependencies"].items():
        _verify_parent(f"implementation/{name}", dependency)
    expected_runner = str(protocol["implementation"]["runner_sha256"])
    if expected_runner == "TO_BE_FROZEN" or sha256_file(runner_path) != expected_runner:
        raise RuntimeError("third-block runner hash mismatch")

    selection = protocol["selection"]
    if tuple(selection["fake_groups"]) != GENERATORS:
        raise RuntimeError("third-block generator set changed")
    if "biggan" in {value.lower() for value in selection["fake_groups"]}:
        raise RuntimeError("BigGAN fake is forbidden in the third block")
    if int(selection["images_per_group"]) != 128:
        raise RuntimeError("third-block group size changed")
    feature = protocol["feature"]
    if (
        int(feature["stride"]) != 2
        or tuple(feature["level1_residual_shape"]) != EXPECTED_LEVEL1_SHAPE
        or float(feature["student_t_df"]) != DF
    ):
        raise RuntimeError("third-block level-1 feature constants changed")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_score_fit(protocol: Mapping[str, Any]) -> list[dict[str, str]]:
    spec = protocol["parents"]["fresh_real_manifest"]
    rows = read_csv(Path(str(spec["path"])))
    required = {"path", "source", "label", "role", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("fresh real manifest schema changed")
    selected = [row for row in rows if row["role"] == str(spec["role"])]
    expected_per_source = int(spec["images_per_source"])
    counts = Counter(row["source"] for row in selected)
    if counts != Counter({source: expected_per_source for source in SOURCES}):
        raise RuntimeError(f"unexpected score-fit source counts: {dict(counts)}")
    if len(selected) != int(spec["total_images"]):
        raise RuntimeError("unexpected score-fit total")
    if any(row["label"].strip().lower() != "real" for row in selected):
        raise RuntimeError("score-fit contains a non-real row")
    if len({normalized_path(row["path"]) for row in selected}) != len(selected):
        raise RuntimeError("duplicate score-fit path")
    if len({row["content_sha256"].lower() for row in selected}) != len(selected):
        raise RuntimeError("duplicate score-fit content")
    for row in selected:
        path = Path(row["path"])
        if not path.is_file() or sha256_file(path) != row["content_sha256"].lower():
            raise RuntimeError(f"score-fit content mismatch: {path}")
    return sorted(
        selected,
        key=lambda row: (SOURCES.index(row["source"]), row["content_sha256"]),
    )


def read_historical_paths(protocol: Mapping[str, Any]) -> set[str]:
    blocks: list[set[str]] = []
    for name in ("historical_block_1", "historical_block_2"):
        spec = protocol["parents"][name]
        rows = read_csv(Path(str(spec["path"])))
        if len(rows) != int(spec["rows"]) or not rows or "path" not in rows[0]:
            raise RuntimeError(f"historical block schema/count changed: {name}")
        paths = {normalized_path(row["path"]) for row in rows}
        if len(paths) != len(rows):
            raise RuntimeError(f"duplicate path inside {name}")
        blocks.append(paths)
    union = blocks[0] | blocks[1]
    if blocks[0] & blocks[1]:
        raise RuntimeError("the first two GenImage blocks are not path-disjoint")
    expected = int(protocol["selection"]["historical_paths_excluded"])
    if len(union) != expected:
        raise RuntimeError(f"historical exclusion union is {len(union)}, expected {expected}")
    return union


def eligible_image_size(path: Path, minimum: int) -> tuple[int, int] | None:
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            width, height = image.size
    except (OSError, ValueError):
        return None
    if width < minimum or height < minimum:
        return None
    return int(width), int(height)


def select_group(
    directory: Path,
    group: str,
    *,
    excluded: set[str],
    seed: str,
    count: int,
    minimum_size: int,
) -> list[dict[str, Any]]:
    if not directory.is_dir():
        raise RuntimeError(f"missing third-block directory: {directory}")
    candidates: list[dict[str, Any]] = []
    for path in directory.iterdir():
        if (
            not path.is_file()
            or path.suffix.lower() not in EXTENSIONS
            or normalized_path(path) in excluded
        ):
            continue
        size = eligible_image_size(path, minimum_size)
        if size is None:
            continue
        candidates.append(
            {
                "path": str(path),
                "width": size[0],
                "height": size[1],
                "selection_key": selection_key(seed, group, path),
            }
        )
    candidates.sort(key=lambda row: (row["selection_key"], normalized_path(row["path"])))
    if len(candidates) < count:
        raise RuntimeError(
            f"only {len(candidates)} eligible third-block images for {group}; need {count}"
        )
    return candidates[:count]


def build_third_block(
    protocol: Mapping[str, Any], excluded: set[str]
) -> list[dict[str, Any]]:
    selection = protocol["selection"]
    seed = str(selection["seed"])
    count = int(selection["images_per_group"])
    minimum = int(selection["minimum_exif_transposed_side"])
    real = select_group(
        Path(str(selection["real_directory"])),
        "real",
        excluded=excluded,
        seed=seed,
        count=count,
        minimum_size=minimum,
    )
    rows = [{**row, "label": "real", "generator": "real"} for row in real]
    fake_directories = selection["fake_directories"]
    if set(fake_directories) != set(GENERATORS):
        raise RuntimeError("fake directory map changed")
    for generator in GENERATORS:
        selected = select_group(
            Path(str(fake_directories[generator])),
            generator,
            excluded=excluded,
            seed=seed,
            count=count,
            minimum_size=minimum,
        )
        rows.extend(
            {**row, "label": "fake", "generator": generator} for row in selected
        )

    path_counts = Counter(normalized_path(row["path"]) for row in rows)
    if len(rows) != count * (len(GENERATORS) + 1) or any(
        value != 1 for value in path_counts.values()
    ):
        raise RuntimeError("third-block selection contains duplicate/missing paths")
    if set(path_counts) & excluded:
        raise RuntimeError("third-block selection overlaps a historical path")
    for row in rows:
        row["content_sha256"] = sha256_file(Path(row["path"]))
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("third-block selection contains duplicate file content")
    return rows


def selection_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        fields = (
            str(row["label"]),
            str(row["generator"]),
            normalized_path(str(row["path"])),
            str(row["selection_key"]),
            str(row["width"]),
            str(row["height"]),
            str(row["content_sha256"]),
        )
        digest.update(("\t".join(fields) + "\n").encode("utf-8"))
    return digest.hexdigest()


def load_frozen_f_model(
    protocol: Mapping[str, Any], device: torch.device
) -> tuple[MaskedStudentTCPL, PerLevelRobustStandardizer, dict[str, Any]]:
    n1_path = Path(str(protocol["parents"]["n1_protocol"]["path"]))
    n1_protocol = json.loads(n1_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        Path(str(protocol["parents"]["n1_checkpoint"]["path"])),
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("protocol_sha256") != sha256_file(n1_path):
        raise RuntimeError("N1 checkpoint/protocol anchor mismatch")
    model = MaskedStudentTCPL()
    model.load_state_dict(checkpoint["model_f"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(checkpoint["standardizer"])
    return model, standardizer, n1_protocol


def raw_level1_tokens(
    path: Path, n1_protocol: Mapping[str, Any], *, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    prep = n1_protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    luma = load_luma_center_crop(path, resolution=256)
    values = multiscale_all_path_range_null_vectors(
        luma,
        levels=1,
        stride=stride,
        context_size=context_size,
        lift_boundary=str(prep["boundary"]),
        context_boundary=str(prep["boundary"]),
    )[0]
    range_dimension = context_size * context_size
    raw_range = torch.from_numpy(
        np.asarray(values[:, :range_dimension], dtype=np.float32)
    )
    null = torch.from_numpy(
        np.asarray(values[:, range_dimension : range_dimension + 3], dtype=np.float32)
    )
    return reparameterize_range_context(raw_range), null


def restore_level1_residual_field(residuals: np.ndarray) -> np.ndarray:
    values = np.asarray(residuals, dtype=np.float64)
    expected_tokens = int(np.prod(EXPECTED_LEVEL1_SHAPE[:-1]))
    if values.shape != (expected_tokens, EXPECTED_LEVEL1_SHAPE[-1]):
        raise ValueError(
            f"level-1 residual matrix must have shape {(expected_tokens, 3)}, "
            f"got {values.shape}"
        )
    field = values.reshape(EXPECTED_LEVEL1_SHAPE)
    if not np.all(np.isfinite(field)):
        raise FloatingPointError("non-finite level-1 residual")
    return field


def level1_residual_field(
    path: Path,
    model: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    stride: int,
    device: torch.device,
) -> np.ndarray:
    range_context, null = raw_level1_tokens(path, n1_protocol, stride=stride)
    tokens = len(null)
    level_index = torch.zeros(tokens, dtype=torch.long)
    standardized_range, standardized_null = standardizer.transform(
        range_context, null, level_index
    )
    expanded = expand_all_targets(standardized_range, standardized_null, level_index)
    expected_expanded = int(np.prod(EXPECTED_LEVEL1_SHAPE))
    if len(expanded.target_value) != expected_expanded:
        raise RuntimeError("unexpected expanded level-1 residual count")
    # One F-model call per image. Every aggregation candidate below shares this
    # exact residual tensor; no score-specific inference is permitted.
    with torch.no_grad():
        target = expanded.target_value.to(device)
        mean, scale = model(
            expanded.range_context.to(device),
            expanded.null.to(device),
            expanded.level_index.to(device),
            expanded.target_index.to(device),
            use_range=True,
        )
        residual = ((target - mean) / scale).detach().cpu().numpy()
    return restore_level1_residual_field(residual.reshape(tokens, 3))


def entropy_centered_student_t_from_abs(
    absolute_z: np.ndarray, *, df: float = DF
) -> np.ndarray:
    values = np.asarray(absolute_z, dtype=np.float64)
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("absolute_z must be finite and nonnegative")
    constant = float(digamma((df + 1.0) / 2.0) - digamma(df / 2.0))
    result = 0.5 * (df + 1.0) * (np.log1p(np.square(values) / df) - constant)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite Student-t entropy gap")
    return result


def circular_forward_mean(field: np.ndarray, patch_size: int) -> np.ndarray:
    values = np.asarray(field, dtype=np.float64)
    if values.ndim < 2 or patch_size < 1:
        raise ValueError("field must have spatial axes and patch_size must be positive")
    height, width = values.shape[-2:]
    if patch_size > height or patch_size > width:
        raise ValueError("patch_size exceeds the spatial field")
    result = np.zeros_like(values, dtype=np.float64)
    # Output[..., y, x] is explicitly the circular forward window
    # mean(field[..., y:y+p, x:x+p]); np.roll by negative offsets realizes it.
    for dy in range(patch_size):
        for dx in range(patch_size):
            result += np.roll(values, shift=(-dy, -dx), axis=(-2, -1))
    return result / float(patch_size * patch_size)


def tail_fraction_mean(values: np.ndarray, fraction: float, *, largest: bool) -> float:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(flat)) or not 0.0 < fraction <= 1.0:
        raise ValueError("tail_fraction_mean received invalid values/fraction")
    count = max(1, int(math.ceil(fraction * len(flat))))
    if largest:
        selected = np.partition(flat, len(flat) - count)[-count:]
    else:
        selected = np.partition(flat, count - 1)[:count]
    return float(np.mean(selected, dtype=np.float64))


def raw_candidate_scores(
    residual_field: np.ndarray,
    *,
    df: float = DF,
    patch_size: int = 8,
    fraction: float = 0.10,
) -> dict[str, float]:
    residual = np.asarray(residual_field, dtype=np.float64)
    if residual.shape != EXPECTED_LEVEL1_SHAPE or not np.all(np.isfinite(residual)):
        raise ValueError(f"residual_field must have shape {EXPECTED_LEVEL1_SHAPE}")
    absolute = np.abs(residual)
    d_map = entropy_centered_student_t_from_abs(absolute, df=df)
    target_equal_d = np.mean(d_map, axis=-1, dtype=np.float64)
    patch_d = circular_forward_mean(target_equal_d, patch_size)

    central_99_quantile = float(student_t.ppf(0.995, df=df))
    clipped_d = entropy_centered_student_t_from_abs(
        np.minimum(absolute, central_99_quantile), df=df
    )

    central_50_quantile = float(student_t.ppf(0.75, df=df))
    central_indicator = np.mean(absolute <= central_50_quantile, axis=-1)
    patch_central = circular_forward_mean(central_indicator, patch_size)
    origin_min_consensus = np.min(patch_central, axis=0)

    scores = {
        "OW99": -float(np.mean(clipped_d, dtype=np.float64)),
        "PMED8": -float(np.median(patch_d)),
        "PCVAR8_10": -tail_fraction_mean(patch_d, fraction, largest=False),
        "PCC8_10": tail_fraction_mean(
            origin_min_consensus, fraction, largest=True
        ),
        "low_D1": -float(np.mean(d_map, dtype=np.float64)),
    }
    if set(scores) != set(SCORE_NAMES) or not all(
        math.isfinite(value) for value in scores.values()
    ):
        raise FloatingPointError("invalid level-1 aggregation score")
    return scores


def robust_location_scale(values: Sequence[float], floor: float) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 2 or not np.all(np.isfinite(array)):
        raise ValueError("robust_location_scale requires finite one-dimensional values")
    center = float(np.median(array))
    raw_scale = float(MAD_TO_SIGMA * np.median(np.abs(array - center)))
    return {"center": center, "scale": max(raw_scale, floor), "raw_scale": raw_scale}


def fit_one_sided_score_models(
    rows: Sequence[Mapping[str, Any]], *, floor: float
) -> dict[str, dict[str, float]]:
    return {
        name: robust_location_scale([float(row[f"raw_{name}"]) for row in rows], floor)
        for name in SCORE_NAMES
    }


def apply_one_sided_scores(
    raw: Mapping[str, float], fit: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    return {
        name: (float(raw[name]) - float(fit[name]["center"])) / float(fit[name]["scale"])
        for name in SCORE_NAMES
    }


def auc_table(
    rows: Sequence[Mapping[str, Any]], score_names: Iterable[str]
) -> dict[str, Any]:
    real = [row for row in rows if row["label"] == "real"]
    result: dict[str, Any] = {}
    for score_name in score_names:
        per_generator: dict[str, float] = {}
        for generator in GENERATORS:
            subset = real + [
                row
                for row in rows
                if row["label"] == "fake" and row["generator"] == generator
            ]
            labels = np.asarray([row["label"] == "fake" for row in subset], dtype=np.int64)
            scores = np.asarray([row[score_name] for row in subset], dtype=np.float64)
            per_generator[generator] = float(roc_auc_score(labels, scores))
        labels = np.asarray([row["label"] == "fake" for row in rows], dtype=np.int64)
        scores = np.asarray([row[score_name] for row in rows], dtype=np.float64)
        result[score_name] = {
            "role": "primary" if score_name == PRIMARY_SCORE else "exploratory",
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
            "pooled_auroc": float(roc_auc_score(labels, scores)),
        }
    return result


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_rows(
    rows: Sequence[Mapping[str, Any]],
    model: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    stride: int,
    device: torch.device,
    progress_label: str,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        residual = level1_residual_field(
            Path(str(row["path"])),
            model,
            standardizer,
            n1_protocol,
            stride=stride,
            device=device,
        )
        raw = raw_candidate_scores(residual)
        scored.append({**row, **{f"raw_{name}": raw[name] for name in SCORE_NAMES}})
        if index % 20 == 0 or index == len(rows):
            print(f"{progress_label} {index}/{len(rows)}", flush=True)
    return scored


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol, Path(__file__))

    protected_names = tuple(protocol["outputs"]["files"])
    if any((args.output / name).exists() for name in protected_names):
        raise RuntimeError("third-block output exists; overwrite is forbidden")
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / ".run.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write("locked\n")
    except FileExistsError as error:
        raise RuntimeError("third-block lock exists") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, standardizer, n1_protocol = load_frozen_f_model(protocol, device)
    stride = int(protocol["feature"]["stride"])

    # All score parameters are fixed using only fresh registered real images.
    # Historical target paths and third-block target bytes are interpreted only
    # after this fit is complete.
    score_fit_rows = read_score_fit(protocol)
    score_fit_scored = score_rows(
        score_fit_rows,
        model,
        standardizer,
        n1_protocol,
        stride=stride,
        device=device,
        progress_label="third-block real score-fit",
    )
    score_floor = float(protocol["normalization"]["scale_floor"])
    score_models = fit_one_sided_score_models(score_fit_scored, floor=score_floor)
    for row in score_fit_scored:
        normalized = apply_one_sided_scores(
            {name: float(row[f"raw_{name}"]) for name in SCORE_NAMES}, score_models
        )
        row.update(normalized)
    write_csv(args.output / "score_fit_scores.csv", score_fit_scored)
    (args.output / "score_model.json").write_text(
        json.dumps(score_models, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    historical = read_historical_paths(protocol)
    selected = build_third_block(protocol, historical)
    score_fit_paths = {normalized_path(row["path"]) for row in score_fit_rows}
    score_fit_content = {row["content_sha256"].lower() for row in score_fit_rows}
    if score_fit_paths & {normalized_path(row["path"]) for row in selected}:
        raise RuntimeError("third-block target path overlaps score-fit")
    if score_fit_content & {row["content_sha256"] for row in selected}:
        raise RuntimeError("third-block target content overlaps score-fit")

    for rank, row in enumerate(selected):
        row["selection_rank"] = rank
    selection_rows = [
        {
            "selection_rank": row["selection_rank"],
            "label": row["label"],
            "generator": row["generator"],
            "path": row["path"],
            "selection_key": row["selection_key"],
            "width": row["width"],
            "height": row["height"],
            "content_sha256": row["content_sha256"],
        }
        for row in selected
    ]
    digest = selection_digest(selection_rows)
    write_csv(args.output / "selection_manifest.csv", selection_rows)

    target_scored = score_rows(
        selected,
        model,
        standardizer,
        n1_protocol,
        stride=stride,
        device=device,
        progress_label="third-block GenImage",
    )
    final_rows: list[dict[str, Any]] = []
    for row in target_scored:
        normalized = apply_one_sided_scores(
            {name: float(row[f"raw_{name}"]) for name in SCORE_NAMES}, score_models
        )
        final_rows.append({**row, **normalized})
    write_csv(args.output / "scores.csv", final_rows)

    results = auc_table(final_rows, SCORE_NAMES)
    access_audit = {
        "score_fit_real_images": len(score_fit_scored),
        "score_fit_real_sources": dict(Counter(row["source"] for row in score_fit_scored)),
        "historical_path_rows_loaded": len(historical),
        "historical_score_columns_loaded": 0,
        "third_block_real_images": sum(row["label"] == "real" for row in selected),
        "third_block_fake_images": sum(row["label"] == "fake" for row in selected),
        "third_block_fake_by_generator": dict(
            Counter(row["generator"] for row in selected if row["label"] == "fake")
        ),
        "biggan_fake_images": 0,
        "model_forward_calls": len(score_fit_scored) + len(final_rows),
        "model_forward_calls_per_image": 1,
        "all_scores_share_one_residual_field_per_image": True,
        "target_access_started_after_real_score_fit": True,
        "chameleon_images": 0,
        "dda_coco_images": 0,
        "selection_digest_sha256": digest,
    }
    (args.output / "access_audit.json").write_text(
        json.dumps(access_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics = {
        "status": "exploratory_third_block_one_shot",
        "primary": PRIMARY_SCORE,
        "primary_frozen_before_target_access": True,
        "protocol": {"path": str(args.protocol), "sha256": sha256_file(args.protocol)},
        "checkpoint": {
            "path": protocol["parents"]["n1_checkpoint"]["path"],
            "sha256": protocol["parents"]["n1_checkpoint"]["sha256"],
            "model": "F",
            "retrained": False,
        },
        "normalization": {
            "fit": "pooled source-balanced fresh real score_fit only",
            "kind": "one-sided (raw-median)/(1.4826022185*MAD)",
            "models": score_models,
        },
        "selection": {
            "seed": protocol["selection"]["seed"],
            "historical_paths_excluded": len(historical),
            "rows": len(selected),
            "digest_sha256": digest,
        },
        "results": results,
        "access_audit": access_audit,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# SRN level-1 aggregation third-block screen",
        "",
        "OW99 was frozen as the primary candidate; all other rows are exploratory.",
        "The N1 F checkpoint was not retrained, and all scores share one residual field per image.",
        "",
        "| Score | Role | Macro AUROC | Minimum generator AUROC | Pooled AUROC |",
        "|---|---|---:|---:|---:|",
    ]
    for name in SCORE_NAMES:
        item = results[name]
        lines.append(
            f"| {name} | {item['role']} | {item['macro_auroc']:.6f} | "
            f"{item['minimum_generator_auroc']:.6f} | {item['pooled_auroc']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"Selection digest: `{digest}`.",
            "",
            "No Chameleon, DDA-COCO, or BigGAN fake image was accessed.",
        ]
    )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
