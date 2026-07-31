from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.srn_cpl import (
    FixedDfStudentTModel,
    evaluate_null_baselines,
    fit_fixed_df_student_t,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SRN-CPL N0 real-only analytic development audit."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("srn_cpl_n0_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_srn_cpl_n0")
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
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little")


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if not protocol.get("locked") or protocol.get("version") != "1.0-frozen":
        raise RuntimeError("N0 protocol is not frozen")
    if protocol.get("status") != "development_real_only_non_unlocking":
        raise RuntimeError("N0 must remain a non-unlocking development audit")
    return protocol


def verify_frozen_inputs(protocol: dict[str, Any]) -> None:
    parent = protocol["parents"]["real_crosswalk"]
    parent_path = Path(parent["path"])
    if sha256_file(parent_path) != parent["sha256"]:
        raise RuntimeError("frozen real crosswalk hash changed")
    implementation = protocol["implementation_hashes"]
    paths = {
        "runner": Path(__file__),
        "srn_cpl_math": Path("cyclo_pilot/srn_cpl.py"),
        "srn_range_null": Path("cyclo_pilot/srn_range_null.py"),
    }
    for name, path in paths.items():
        expected = str(implementation[name])
        if expected == "TO_BE_FROZEN" or sha256_file(path) != expected:
            raise RuntimeError(f"frozen implementation hash mismatch: {name}")


def read_real_roles(protocol: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    parent = Path(protocol["parents"]["real_crosswalk"]["path"])
    with parent.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int(protocol["parents"]["real_crosswalk"]["rows"]):
        raise RuntimeError("unexpected real crosswalk row count")
    required = {"path", "source", "label", "lpics_role", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("real crosswalk is missing required columns")
    if any(row["label"].strip().lower() != "real" for row in rows):
        raise RuntimeError("N0 real crosswalk contains a non-real label")
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError("duplicate path in N0 real crosswalk")
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate content in N0 real crosswalk")

    data = protocol["data"]
    sources = tuple(data["sources"])
    role_column = str(data["role_column"])
    fit_role = str(data["model_fit_role"])
    gate_role = str(data["conditional_gate_role"])
    fit = [row for row in rows if row[role_column] == fit_role]
    gate = [row for row in rows if row[role_column] == gate_role]
    expected = {
        fit_role: int(data["model_fit_images_per_source"]),
        gate_role: int(data["conditional_gate_images_per_source"]),
    }
    for role, selected in ((fit_role, fit), (gate_role, gate)):
        counts = defaultdict(int)
        for row in selected:
            counts[row["source"]] += 1
        if set(counts) != set(sources) or any(
            counts[source] != expected[role] for source in sources
        ):
            raise RuntimeError(f"unexpected source counts for role {role}: {dict(counts)}")
    return fit, gate


def native_joint_levels(path: Path, protocol: dict[str, Any], *, stride: int) -> tuple[np.ndarray, ...]:
    prep = protocol["preprocessing"]
    luma = load_luma_center_crop(path, resolution=256)
    tokens = multiscale_all_path_range_null_vectors(
        luma,
        levels=int(prep["levels"]),
        stride=stride,
        context_size=int(prep["range_context_size"]),
        lift_boundary=str(prep["boundary"]),
        context_boundary=str(prep["boundary"]),
    )
    context_size = int(prep["range_context_size"])
    center_index = (context_size * context_size) // 2
    null_start = context_size * context_size
    joints = tuple(
        np.column_stack(
            (values[:, center_index], values[:, null_start : null_start + 3])
        ).astype(np.float64, copy=False)
        for values in tokens
    )
    if any(joint.shape[1] != 4 or not np.all(np.isfinite(joint)) for joint in joints):
        raise RuntimeError("invalid native range/null joint tokens")
    return joints


def fit_models(rows: list[dict[str, str]], protocol: dict[str, Any]) -> list[FixedDfStudentTModel]:
    prep = protocol["preprocessing"]
    by_level: list[list[np.ndarray]] = [[] for _ in range(int(prep["levels"]))]
    for index, row in enumerate(rows, start=1):
        levels = native_joint_levels(
            Path(row["path"]),
            protocol,
            stride=int(prep["model_fit_coarse_stride"]),
        )
        for level, values in enumerate(levels):
            by_level[level].append(values)
        if index % 40 == 0 or index == len(rows):
            print(f"N0 fit token extraction {index}/{len(rows)}", flush=True)
    model_spec = protocol["model"]
    models = []
    for level, arrays in enumerate(by_level, start=1):
        samples = np.concatenate(arrays, axis=0)
        print(f"N0 fitting level {level}: {samples.shape[0]} tokens", flush=True)
        models.append(
            fit_fixed_df_student_t(
                samples,
                degrees_of_freedom=float(model_spec["degrees_of_freedom"]),
                shrinkage=float(model_spec["trace_preserving_shrinkage"]),
                scale_floor=float(model_spec["scale_floor"]),
                maximum_iterations=int(model_spec["maximum_em_iterations"]),
                relative_tolerance=float(model_spec["relative_tolerance"]),
                raise_on_nonconvergence=bool(model_spec["raise_on_nonconvergence"]),
            )
        )
    return models


def image_statistics(
    path: Path,
    models: list[FixedDfStudentTModel],
    protocol: dict[str, Any],
    *,
    stride: int,
    shuffle_seed: int,
) -> dict[str, float]:
    joint_levels = native_joint_levels(path, protocol, stride=stride)
    pit_tolerance = float(protocol["model"]["pit_boundary_tolerance"])
    coverage_levels = tuple(float(value) for value in protocol["statistics"]["coverage_levels"])
    level_rows: list[dict[str, float]] = []
    for level_index, (joint, model) in enumerate(zip(joint_levels, models, strict=True)):
        baselines = evaluate_null_baselines(
            model,
            joint,
            pit_boundary_tolerance=pit_tolerance,
        )
        target = joint[:, 1:]
        marginal_nll = float(np.mean(baselines.marginal.nll))
        null_nll = float(np.mean(baselines.null_only.nll))
        full_nll = float(np.mean(baselines.full.nll))
        marginal_mse = float(np.mean((target - baselines.marginal.location) ** 2))
        null_mse = float(np.mean((target - baselines.null_only.location) ** 2))
        full_mse = float(np.mean((target - baselines.full.location) ** 2))

        rng = np.random.default_rng(stable_seed(shuffle_seed, path, level_index))
        shuffled = joint.copy()
        shuffled[:, 0] = shuffled[rng.permutation(len(shuffled)), 0]
        shuffled_full = evaluate_null_baselines(
            model,
            shuffled,
            pit_boundary_tolerance=pit_tolerance,
        ).full
        row = {
            "marginal_nll": marginal_nll,
            "null_nll": null_nll,
            "full_nll": full_nll,
            "joint_gain": marginal_nll - full_nll,
            "null_gain": marginal_nll - null_nll,
            "range_gain": null_nll - full_nll,
            "marginal_mse": marginal_mse,
            "null_mse": null_mse,
            "full_mse": full_mse,
            "joint_mse_gain": marginal_mse - full_mse,
            "range_mse_gain": null_mse - full_mse,
            "shuffle_penalty": float(np.mean(shuffled_full.nll)) - full_nll,
            "scale_floor_fraction": float(
                np.sum(baselines.full.scale_floor_count_by_null)
                / baselines.full.valid.size
            ),
            "pit_exact_boundary_fraction": float(
                (
                    np.sum(baselines.full.pit_exact_zero_count_by_null)
                    + np.sum(baselines.full.pit_exact_one_count_by_null)
                )
                / baselines.full.valid.size
            ),
        }
        pit = baselines.full.pit
        for alpha in coverage_levels:
            lower, upper = (1.0 - alpha) / 2.0, (1.0 + alpha) / 2.0
            row[f"coverage_{alpha:.2f}"] = float(np.mean((pit >= lower) & (pit <= upper)))
        if not all(np.isfinite(value) for value in row.values()):
            raise FloatingPointError(f"non-finite N0 image statistic: {path}")
        level_rows.append(row)
    names = tuple(level_rows[0])
    return {name: float(np.mean([row[name] for row in level_rows])) for name in names}


def stratified_macro_bootstrap(
    rows: list[dict[str, Any]],
    field: str,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    grouped: dict[str, np.ndarray] = {}
    for source in sorted({str(row["source"]) for row in rows}):
        grouped[source] = np.asarray(
            [float(row[field]) for row in rows if row["source"] == source],
            dtype=np.float64,
        )
    point = float(np.mean([np.mean(values) for values in grouped.values()]))
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        draws[index] = np.mean(
            [np.mean(values[rng.integers(0, len(values), len(values))]) for values in grouped.values()]
        )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"point": point, "ci95_low": float(low), "ci95_high": float(high)}


def translation_audit(
    rows: list[dict[str, str]],
    models: list[FixedDfStudentTModel],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    by_source: dict[str, dict[str, str]] = {}
    for row in rows:
        by_source.setdefault(row["source"], row)
    shifts = [tuple(value) for value in protocol["statistics"]["translation_audit_shifts_yx"]]
    stride = int(protocol["preprocessing"]["translation_audit_coarse_stride"])
    maximum = 0.0
    details = []
    for source, row in sorted(by_source.items()):
        luma = load_luma_center_crop(Path(row["path"]), resolution=256)
        variants = [("original", luma)] + [
            (f"shift_{dy}_{dx}", np.roll(luma, shift=(dy, dx), axis=(0, 1)))
            for dy, dx in shifts
        ]
        scores = {}
        for name, image in variants:
            prep = protocol["preprocessing"]
            token_levels = multiscale_all_path_range_null_vectors(
                image,
                levels=int(prep["levels"]),
                stride=stride,
                context_size=int(prep["range_context_size"]),
                lift_boundary=str(prep["boundary"]),
                context_boundary=str(prep["boundary"]),
            )
            center = int(prep["range_context_size"]) ** 2 // 2
            start = int(prep["range_context_size"]) ** 2
            level_nll = []
            for values, model in zip(token_levels, models, strict=True):
                joint = np.column_stack((values[:, center], values[:, start : start + 3]))
                level_nll.append(
                    float(
                        np.mean(
                            evaluate_null_baselines(
                                model,
                                joint,
                                pit_boundary_tolerance=float(protocol["model"]["pit_boundary_tolerance"]),
                            ).full.nll
                        )
                    )
                )
            scores[name] = float(np.mean(level_nll))
        anchor = scores["original"]
        relative = {
            name: abs(value - anchor) / max(abs(anchor), 1e-12)
            for name, value in scores.items()
            if name != "original"
        }
        maximum = max(maximum, max(relative.values(), default=0.0))
        details.append({"source": source, "scores": scores, "relative_difference": relative})
    return {"maximum_relative_difference": maximum, "details": details}


def serialise_model(model: FixedDfStudentTModel) -> dict[str, Any]:
    audit = model.fit_audit
    if audit is None:
        raise RuntimeError("fitted N0 model lacks an EM audit")
    return {
        "location": model.location.tolist(),
        "scatter": model.scatter.tolist(),
        "degrees_of_freedom": model.degrees_of_freedom,
        "shrinkage": model.shrinkage,
        "scale_floor": model.scale_floor,
        "audit": {
            "converged": audit.converged,
            "iterations": audit.iterations,
            "sample_count": audit.sample_count,
            "monotonicity_violation_count": audit.monotonicity_violation_count,
            "scatter_eigenvalue_floor_count": audit.scatter_eigenvalue_floor_count,
            "maximum_trace_shrinkage_relative_error": audit.maximum_trace_shrinkage_relative_error,
            "total_eigenvalue_floor_trace_inflation": audit.total_eigenvalue_floor_trace_inflation,
            "maximum_eigenvalue_floor_relative_trace_inflation": audit.maximum_eigenvalue_floor_relative_trace_inflation,
            "minimum_latent_weight": audit.minimum_latent_weight,
            "maximum_latent_weight": audit.maximum_latent_weight,
            "minimum_scatter_eigenvalue": audit.minimum_scatter_eigenvalue,
            "maximum_scatter_eigenvalue": audit.maximum_scatter_eigenvalue,
            "scatter_condition_number": audit.scatter_condition_number,
            "final_relative_change": float(audit.relative_change_history[-1]),
        },
    }


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol)
    fit_rows, gate_rows = read_real_roles(protocol)
    args.output.mkdir(parents=True, exist_ok=True)

    models = fit_models(fit_rows, protocol)
    scored: list[dict[str, Any]] = []
    gate_stride = int(protocol["preprocessing"]["conditional_gate_coarse_stride"])
    shuffle_seed = int(protocol["statistics"]["bootstrap_seed"])
    for index, row in enumerate(gate_rows, start=1):
        statistics = image_statistics(
            Path(row["path"]),
            models,
            protocol,
            stride=gate_stride,
            shuffle_seed=shuffle_seed,
        )
        scored.append(
            {
                "path": row["path"],
                "source": row["source"],
                "content_sha256": row["content_sha256"],
                **statistics,
            }
        )
        if index % 10 == 0 or index == len(gate_rows):
            print(f"N0 conditional gate {index}/{len(gate_rows)}", flush=True)

    stats_spec = protocol["statistics"]
    replicate_count = int(stats_spec["bootstrap_replicates"])
    base_seed = int(stats_spec["bootstrap_seed"])
    fields = ("joint_gain", "range_gain", "range_mse_gain", "shuffle_penalty")
    bootstrap = {
        field: stratified_macro_bootstrap(
            scored,
            field,
            replicates=replicate_count,
            seed=stable_seed(base_seed, field),
        )
        for field in fields
    }
    sources = tuple(protocol["data"]["sources"])
    source_metrics = {}
    for source in sources:
        subset = [row for row in scored if row["source"] == source]
        source_metrics[source] = {
            field: float(np.mean([row[field] for row in subset])) for field in fields
        }
        source_metrics[source]["range_gain_positive_count"] = int(
            sum(row["range_gain"] > 0.0 for row in subset)
        )
        source_metrics[source]["image_count"] = len(subset)

    translation = translation_audit(gate_rows, models, protocol)
    audit_spec = protocol["analytic_signal_audit"]
    maximum_floor = max(float(row["scale_floor_fraction"]) for row in scored)
    checks = {
        "joint_gain_ci": bootstrap["joint_gain"]["ci95_low"]
        > float(audit_spec["joint_gain_macro_lower_ci_strictly_above"]),
        "range_gain_ci": bootstrap["range_gain"]["ci95_low"]
        > float(audit_spec["range_gain_macro_lower_ci_strictly_above"]),
        "range_mse_gain_ci": bootstrap["range_mse_gain"]["ci95_low"]
        > float(audit_spec["range_mse_gain_macro_lower_ci_strictly_above"]),
        "shuffle_penalty_ci": bootstrap["shuffle_penalty"]["ci95_low"]
        > float(audit_spec["shuffle_penalty_macro_lower_ci_strictly_above"]),
        "all_source_range_means": all(
            source_metrics[source]["range_gain"]
            > float(audit_spec["range_gain_source_mean_strictly_above"])
            for source in sources
        ),
        "all_source_range_positive_counts": all(
            source_metrics[source]["range_gain_positive_count"]
            >= int(audit_spec["range_gain_positive_images_per_source_at_least"])
            for source in sources
        ),
        "scale_floor": maximum_floor <= float(audit_spec["maximum_scale_floor_fraction"]),
        "translation": translation["maximum_relative_difference"]
        <= float(audit_spec["maximum_translation_relative_difference"]),
        "all_models_converged": all(model.fit_audit and model.fit_audit.converged for model in models),
    }
    passed = all(checks.values())
    coverage = {
        f"coverage_{alpha:.2f}": float(
            np.mean([row[f"coverage_{alpha:.2f}"] for row in scored])
        )
        for alpha in map(float, stats_spec["coverage_levels"])
    }
    metrics = {
        "protocol": {
            "path": str(args.protocol),
            "sha256": sha256_file(args.protocol),
            "status": protocol["status"],
        },
        "result": "ANALYTIC_SIGNAL_PRESENT" if passed else "ANALYTIC_LOWER_BOUND_NOT_ESTABLISHED",
        "non_unlocking": True,
        "checks": checks,
        "bootstrap": bootstrap,
        "by_source": source_metrics,
        "coverage_diagnostic": coverage,
        "maximum_scale_floor_fraction": maximum_floor,
        "translation_audit": translation,
        "models": [serialise_model(model) for model in models],
        "access_audit": {
            "real_images_loaded": len(fit_rows) + len(gate_rows) + len(sources),
            "fake_images_loaded": 0,
            "genimage_evaluation_images_loaded": 0,
            "chameleon_images_loaded": 0,
            "dda_coco_images_loaded": 0,
        },
    }

    score_path = args.output / "image_statistics.csv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    report = [
        "# SRN-CPL N0 analytic development audit",
        "",
        f"Result: **{metrics['result']}**.",
        "",
        "This is a non-unlocking real-only development audit, not a detector evaluation.",
        "",
        f"Joint gain: {bootstrap['joint_gain']}",
        f"Range-specific gain: {bootstrap['range_gain']}",
        f"Range MSE gain: {bootstrap['range_mse_gain']}",
        f"Shuffled-range penalty: {bootstrap['shuffle_penalty']}",
        f"Coverage diagnostic: {coverage}",
        f"Maximum translation relative difference: {translation['maximum_relative_difference']:.3e}",
        "",
        f"Checks: {checks}",
        "",
        "No fake, GenImage evaluation, Chameleon, or DDA-COCO image was loaded.",
    ]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"result": metrics["result"], "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
