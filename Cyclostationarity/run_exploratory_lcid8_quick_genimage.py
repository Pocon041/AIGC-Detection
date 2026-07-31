from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.special import digamma
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.lcid8 import RESIDUAL_SHAPE, lcid8_score
from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    expand_all_targets,
    reparameterize_range_context,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors
from run_exploratory_srn_level1_aggregation_third_block import (
    build_third_block,
    read_historical_paths,
    read_protocol as read_third_block_protocol,
    selection_digest,
    verify_frozen_inputs as verify_third_block_inputs,
)


GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
SCORE_NAMES = ("LCID8", "low_D1", "OW99")
DF = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal one-shot LCID8 third-block GenImage AUROC screen."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("lcid8_quick_genimage_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/exploratory_lcid8_quick_genimage")
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("LCID8 quick protocol is not frozen")
    if protocol.get("status") != "exploratory_quick_third_block_one_shot":
        raise RuntimeError("unexpected LCID8 quick protocol status")
    if protocol["evaluation"]["primary"] != "LCID8":
        raise RuntimeError("LCID8 is not frozen as the quick primary")
    return protocol


def _verify_file(name: str, spec: Mapping[str, Any]) -> None:
    path = Path(str(spec["path"]))
    if not path.is_file() or sha256_file(path) != str(spec["sha256"]):
        raise RuntimeError(f"LCID8 quick frozen input mismatch: {name}")


def verify_frozen_inputs(
    protocol: Mapping[str, Any], runner_path: Path
) -> dict[str, Any]:
    for name, spec in protocol["parents"].items():
        _verify_file(name, spec)
    for name, spec in protocol["implementation"]["dependencies"].items():
        _verify_file(f"dependency/{name}", spec)
    expected = str(protocol["implementation"]["runner_sha256"])
    if expected == "TO_BE_FROZEN" or sha256_file(runner_path) != expected:
        raise RuntimeError("LCID8 quick runner hash mismatch")

    third_path = Path(str(protocol["parents"]["third_block_protocol"]["path"]))
    third = read_third_block_protocol(third_path)
    verify_third_block_inputs(
        third, Path(str(protocol["parents"]["third_block_runner"]["path"]))
    )
    if (
        int(third["selection"]["historical_paths_excluded"]) != 1792
        or int(third["selection"]["images_per_group"]) != 128
        or tuple(third["selection"]["fake_groups"]) != GENERATORS
    ):
        raise RuntimeError("LCID8 quick third-block cohort definition changed")
    feature = protocol["feature"]
    if (
        int(feature["dense_stride"]) != 1
        or tuple(feature["dense_residual_shape"]) != RESIDUAL_SHAPE
        or list(feature["diagnostic_subsample"]) != [":", "::2", "::2", ":"]
    ):
        raise RuntimeError("LCID8 quick dense/subsample feature changed")
    return third


def load_frozen_f(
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
        raise RuntimeError("LCID8 quick checkpoint/protocol anchor mismatch")
    model = MaskedStudentTCPL()
    model.load_state_dict(checkpoint["model_f"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(checkpoint["standardizer"])
    return model, standardizer, n1_protocol


def raw_dense_level1_tokens(
    luma: np.ndarray, n1_protocol: Mapping[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    values = np.asarray(luma, dtype=np.float32)
    if values.shape != (256, 256) or not np.all(np.isfinite(values)):
        raise ValueError("LCID8 quick luma must be finite [256,256]")
    prep = n1_protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    raw = multiscale_all_path_range_null_vectors(
        values,
        levels=1,
        stride=1,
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
        raise RuntimeError("LCID8 quick dense token shape/order changed")
    return range_context, null


def dense_f_fields_from_tokens(
    range_context: torch.Tensor,
    null: torch.Tensor,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """One F forward returns dense mean residual ``e`` and standardized ``z``."""

    level_index = torch.zeros(len(null), dtype=torch.long)
    standardized_range, standardized_null = standardizer.transform(
        range_context, null, level_index
    )
    expanded = expand_all_targets(standardized_range, standardized_null, level_index)
    with torch.no_grad():
        target = expanded.target_value.to(device)
        mean, scale = model_f(
            expanded.range_context.to(device),
            expanded.null.to(device),
            expanded.level_index.to(device),
            expanded.target_index.to(device),
            use_range=True,
        )
        mean_residual = target - mean
        standardized_residual = mean_residual / scale
    expected = int(np.prod(RESIDUAL_SHAPE))
    if len(mean_residual) != expected:
        raise RuntimeError("LCID8 quick dense expanded count changed")
    e = mean_residual.cpu().numpy().astype(np.float64).reshape(4 * 128 * 128, 3)
    z = standardized_residual.cpu().numpy().astype(np.float64).reshape(
        4 * 128 * 128, 3
    )
    e_field, z_field = e.reshape(RESIDUAL_SHAPE), z.reshape(RESIDUAL_SHAPE)
    if not np.all(np.isfinite(e_field)) or not np.all(np.isfinite(z_field)):
        raise FloatingPointError("non-finite LCID8 quick dense field")
    return e_field, z_field


def dense_f_fields(
    path: Path,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    luma = load_luma_center_crop(path, resolution=256)
    range_context, null = raw_dense_level1_tokens(luma, n1_protocol)
    return dense_f_fields_from_tokens(
        range_context, null, model_f, standardizer, device=device
    )


def entropy_centered_t5_from_abs(absolute_z: np.ndarray) -> np.ndarray:
    values = np.asarray(absolute_z, dtype=np.float64)
    if np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("absolute standardized residual must be finite/nonnegative")
    constant = float(digamma((DF + 1.0) / 2.0) - digamma(DF / 2.0))
    return 0.5 * (DF + 1.0) * (
        np.log1p(np.square(values) / DF) - constant
    )


def diagnostic_scores_from_dense_z(z_field: np.ndarray) -> dict[str, float]:
    dense = np.asarray(z_field, dtype=np.float64)
    if dense.shape != RESIDUAL_SHAPE or not np.all(np.isfinite(dense)):
        raise ValueError(f"dense z field must have shape {RESIDUAL_SHAPE}")
    stride2 = dense[:, ::2, ::2, :]
    if stride2.shape != (4, 64, 64, 3):
        raise RuntimeError("LCID8 quick diagnostic subsample shape changed")
    absolute = np.abs(stride2)
    d = entropy_centered_t5_from_abs(absolute)
    q99 = float(student_t.ppf(0.995, df=DF))
    clipped_d = entropy_centered_t5_from_abs(np.minimum(absolute, q99))
    return {
        "low_D1": -float(np.mean(d, dtype=np.float64)),
        "OW99": -float(np.mean(clipped_d, dtype=np.float64)),
    }


def score_image(
    path: Path,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, float | int]:
    e_field, z_field = dense_f_fields(
        path, model_f, standardizer, n1_protocol, device=device
    )
    lcid = lcid8_score(e_field)
    diagnostics = diagnostic_scores_from_dense_z(z_field)
    return {
        "LCID8": lcid.score,
        **diagnostics,
        "invalid_windows": lcid.invalid_windows,
        "total_windows": lcid.total_windows,
        "invalid_fraction": lcid.invalid_fraction,
    }


def auc_table(
    rows: Sequence[Mapping[str, Any]], score_names: Iterable[str]
) -> dict[str, Any]:
    real = [row for row in rows if row["label"] == "real"]
    result: dict[str, Any] = {}
    for name in score_names:
        per_generator: dict[str, float] = {}
        for generator in GENERATORS:
            subset = real + [
                row
                for row in rows
                if row["label"] == "fake" and row["generator"] == generator
            ]
            labels = np.asarray([row["label"] == "fake" for row in subset], dtype=np.int64)
            scores = np.asarray([row[name] for row in subset], dtype=np.float64)
            per_generator[generator] = float(roc_auc_score(labels, scores))
        labels = np.asarray([row["label"] == "fake" for row in rows], dtype=np.int64)
        scores = np.asarray([row[name] for row in rows], dtype=np.float64)
        result[name] = {
            "role": "primary" if name == "LCID8" else "fake_informed_diagnostic",
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
            "pooled_auroc": float(roc_auc_score(labels, scores)),
        }
    return result


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty LCID8 quick CSV")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    third_protocol = verify_frozen_inputs(protocol, Path(__file__))

    protected = [args.output / name for name in protocol["outputs"]["files"]]
    if any(path.exists() for path in protected):
        raise RuntimeError("LCID8 quick output exists; overwrite is forbidden")
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / ".run.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"protocol_sha256": sha256_file(args.protocol)}))
    except FileExistsError as error:
        raise RuntimeError("LCID8 quick lock exists") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_f, standardizer, n1_protocol = load_frozen_f(protocol, device)

    # This deliberately reproduces the already frozen third-block cohort.
    historical = read_historical_paths(third_protocol)
    selected = build_third_block(third_protocol, historical)
    digest = selection_digest(selected)

    selection_rows = [
        {
            "selection_rank": index,
            "label": row["label"],
            "generator": row["generator"],
            "path": row["path"],
            "selection_key": row["selection_key"],
            "width": row["width"],
            "height": row["height"],
            "content_sha256": row["content_sha256"],
        }
        for index, row in enumerate(selected)
    ]
    write_csv(args.output / "selection_manifest.csv", selection_rows)

    scored: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        scores = score_image(
            Path(row["path"]), model_f, standardizer, n1_protocol, device=device
        )
        scored.append(
            {
                "path": row["path"],
                "label": row["label"],
                "generator": row["generator"],
                "content_sha256": row["content_sha256"],
                **scores,
            }
        )
        if index % 20 == 0 or index == len(selected):
            print(f"LCID8 quick third block {index}/{len(selected)}", flush=True)
    write_csv(args.output / "scores.csv", scored)
    results = auc_table(scored, SCORE_NAMES)
    lcid_result = results["LCID8"]
    advancement = protocol["evaluation"]["LCID8_advancement"]
    advancement_checks = {
        "macro_at_least_0_75": lcid_result["macro_auroc"]
        >= float(advancement["minimum_macro_auroc"]),
        "minimum_at_least_0_60": lcid_result["minimum_generator_auroc"]
        >= float(advancement["minimum_generator_auroc"]),
        "all_generators_strictly_above_0_5": all(
            value > float(advancement["each_generator_strictly_above"])
            for value in lcid_result["per_generator"].values()
        ),
    }
    quick_decision = "LCID8_QUICK_GO" if all(advancement_checks.values()) else "LCID8_QUICK_NO_GO"
    access_audit = {
        "third_block_real_images": sum(row["label"] == "real" for row in scored),
        "third_block_fake_images": sum(row["label"] == "fake" for row in scored),
        "fake_by_generator": dict(
            Counter(row["generator"] for row in scored if row["label"] == "fake")
        ),
        "historical_paths_excluded": len(historical),
        "selection_digest_sha256": digest,
        "dense_F_forward_calls": len(scored),
        "dense_F_forward_calls_per_image": 1,
        "mean_and_scale_from_same_forward": True,
        "score_fit_images": 0,
        "threshold_calibration_images": 0,
        "chameleon_images": 0,
        "dda_coco_images": 0,
        "biggan_fake_images": 0,
        "labels_used_only_for_auroc": True,
    }
    metrics = {
        "status": "exploratory_quick_third_block_one_shot",
        "primary": "LCID8",
        "diagnostics": {
            "low_D1": "existing fake-informed signed diagnostic",
            "OW99": "existing fake-informed aggregation diagnostic",
        },
        "protocol_sha256": sha256_file(args.protocol),
        "selection_digest_sha256": digest,
        "results": results,
        "quick_decision": quick_decision,
        "advancement_checks": advancement_checks,
        "access_audit": access_audit,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output / "access_audit.json").write_text(
        json.dumps(access_audit, indent=2), encoding="utf-8"
    )
    lines = [
        "# LCID8 quick third-block GenImage AUROC",
        "",
        "LCID8 is the predeclared primary. low_D1 and OW99 are fake-informed diagnostics.",
        "No score fit, threshold fit, or affine normalization is used because AUROC is invariant to positive affine transforms.",
        f"Frozen decision: `{quick_decision}` with checks `{advancement_checks}`.",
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
