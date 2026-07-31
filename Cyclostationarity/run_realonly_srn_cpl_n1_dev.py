from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.srn_cpl_neural import (
    CPLTrainingConfig,
    HIDDEN_DIM,
    MEAN_INPUT_DIM,
    MaskedStudentTCPL,
    NUM_LEVELS,
    PerLevelRobustStandardizer,
    RANGE_DIM,
    SCALE_FLOOR,
    SCALE_INPUT_DIM,
    STUDENT_T_DF,
    expand_all_targets,
    make_matched_model_pair,
    parameter_count,
    reparameterize_range_context,
    student_t_nll,
    student_t_pit,
    train_masked_student_t_model,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SRN-CPL N1 native real-only conditional development gate."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("srn_cpl_n1_dev_protocol_v1.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_srn_cpl_n1_dev")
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
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("N1 protocol is not frozen")
    if protocol.get("status") != "development_real_only_non_unlocking":
        raise RuntimeError("N1 must remain a non-unlocking development gate")
    return protocol


def verify_frozen_inputs(protocol: dict[str, Any]) -> None:
    for name in ("real_crosswalk", "n0_metrics"):
        parent = protocol["parents"][name]
        path = Path(parent["path"])
        if not path.is_file() or sha256_file(path) != parent["sha256"]:
            raise RuntimeError(f"frozen parent hash mismatch: {name}")
    n0_parent = protocol["parents"]["n0_metrics"]
    n0_metrics = json.loads(Path(n0_parent["path"]).read_text(encoding="utf-8"))
    if n0_metrics.get("result") != n0_parent["required_result"]:
        raise RuntimeError("frozen N0 failure state changed")
    implementation = protocol["implementation_hashes"]
    paths = {
        "runner": Path(__file__),
        "neural_core": Path("cyclo_pilot/srn_cpl_neural.py"),
        "range_null": Path("cyclo_pilot/srn_range_null.py"),
    }
    for name, path in paths.items():
        expected = str(implementation[name])
        if expected == "TO_BE_FROZEN" or sha256_file(path) != expected:
            raise RuntimeError(f"frozen implementation hash mismatch: {name}")


def verify_protocol_constants(protocol: dict[str, Any]) -> None:
    """Fail before image access if code constants and frozen protocol diverge."""

    prep = protocol["preprocessing"]
    model = protocol["models"]
    expected_mean = [MEAN_INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM, 1]
    expected_scale = [SCALE_INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM, 1]
    checks = {
        "range_dimension": int(prep["range_context_size"]) ** 2 == RANGE_DIM,
        "levels": int(prep["levels"]) == NUM_LEVELS,
        "degrees_of_freedom": float(model["degrees_of_freedom"]) == STUDENT_T_DF,
        "scale_floor": float(model["scale_floor"]) == SCALE_FLOOR,
        "mean_network": list(model["mean_network"]) == expected_mean,
        "scale_network": list(model["scale_network"]) == expected_scale,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"N1 protocol/core constant mismatch: {failed}")


def read_real_roles(
    protocol: dict[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    parent = protocol["parents"]["real_crosswalk"]
    with Path(parent["path"]).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int(parent["rows"]):
        raise RuntimeError("unexpected N1 real crosswalk row count")
    required = {"path", "source", "label", "lpics_role", "content_sha256"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("N1 crosswalk is missing required columns")
    if any(row["label"].strip().lower() != "real" for row in rows):
        raise RuntimeError("N1 crosswalk contains a non-real row")
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError("duplicate path in N1 crosswalk")
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("duplicate content in N1 crosswalk")

    data = protocol["data"]
    sources = tuple(str(value) for value in data["sources"])
    role_column = str(data["role_column"])
    train_role = str(data["model_train_role"])
    gate_role = str(data["conditional_gate_role"])
    train_rows = [row for row in rows if row[role_column] == train_role]
    gate_rows = [row for row in rows if row[role_column] == gate_role]
    for role, selected, expected_count in (
        (train_role, train_rows, int(data["model_train_images_per_source"])),
        (gate_role, gate_rows, int(data["conditional_gate_images_per_source"])),
    ):
        counts = defaultdict(int)
        for row in selected:
            counts[row["source"]] += 1
        if set(counts) != set(sources) or any(
            counts[source] != expected_count for source in sources
        ):
            raise RuntimeError(f"unexpected N1 role counts for {role}: {dict(counts)}")
    train_paths = {row["path"].lower() for row in train_rows}
    train_content = {row["content_sha256"] for row in train_rows}
    if train_paths & {row["path"].lower() for row in gate_rows}:
        raise RuntimeError("N1 train/gate path overlap")
    if train_content & {row["content_sha256"] for row in gate_rows}:
        raise RuntimeError("N1 train/gate content overlap")
    return train_rows, gate_rows


def raw_token_levels_from_luma(
    luma: np.ndarray,
    protocol: dict[str, Any],
    *,
    stride: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    prep = protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    raw_levels = multiscale_all_path_range_null_vectors(
        luma,
        levels=int(prep["levels"]),
        stride=stride,
        context_size=context_size,
        lift_boundary=str(prep["boundary"]),
        context_boundary=str(prep["boundary"]),
    )
    range_dimension = context_size * context_size
    result = []
    for values in raw_levels:
        raw_range = torch.from_numpy(
            np.asarray(values[:, :range_dimension], dtype=np.float32)
        )
        null = torch.from_numpy(
            np.asarray(values[:, range_dimension : range_dimension + 3], dtype=np.float32)
        )
        parameterized = reparameterize_range_context(raw_range)
        if not torch.all(torch.isfinite(parameterized)) or not torch.all(
            torch.isfinite(null)
        ):
            raise FloatingPointError("non-finite native N1 token")
        result.append((parameterized, null))
    return tuple(result)


def raw_token_levels(
    path: Path,
    protocol: dict[str, Any],
    *,
    stride: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return raw_token_levels_from_luma(
        load_luma_center_crop(path, resolution=256),
        protocol,
        stride=stride,
    )


def extract_training_arrays(
    rows: list[dict[str, str]],
    protocol: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stride = int(protocol["preprocessing"]["training_coarse_stride"])
    ranges: list[torch.Tensor] = []
    nulls: list[torch.Tensor] = []
    levels: list[torch.Tensor] = []
    for index, row in enumerate(rows, start=1):
        for level, (range_context, null) in enumerate(
            raw_token_levels(Path(row["path"]), protocol, stride=stride)
        ):
            ranges.append(range_context)
            nulls.append(null)
            levels.append(torch.full((len(null),), level, dtype=torch.long))
        if index % 40 == 0 or index == len(rows):
            print(f"N1 train token extraction {index}/{len(rows)}", flush=True)
    return torch.cat(ranges), torch.cat(nulls), torch.cat(levels)


def state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        values = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(values.shape)).encode())
        digest.update(str(values.dtype).encode())
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def stratified_macro_bootstrap(
    rows: list[dict[str, Any]],
    field: str,
    *,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    grouped = {
        source: np.asarray(
            [float(row[field]) for row in rows if row["source"] == source],
            dtype=np.float64,
        )
        for source in sorted({str(row["source"]) for row in rows})
    }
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


def _score_one_level(
    standardized_range: torch.Tensor,
    standardized_null: torch.Tensor,
    level: int,
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    protocol: dict[str, Any],
    *,
    device: torch.device,
    shuffle_seed: int,
) -> dict[str, Any]:
    model_spec = protocol["models"]
    batch_size = int(model_spec["token_batch_size"])
    scale_floor = float(model_spec["scale_floor"])
    upper_scale = float(model_spec["upper_scale_audit_threshold"])
    coverage_levels = tuple(
        float(value) for value in protocol["diagnostics_only"]["raw_pit_coverages"]
    )
    rows = len(standardized_null)
    level_index = torch.full((rows,), level, dtype=torch.long)
    rng = np.random.default_rng(shuffle_seed)
    permutation = torch.from_numpy(rng.permutation(rows).astype(np.int64))
    shuffled_range = standardized_range[permutation]

    metric_names = (
        "nll_n",
        "nll_f",
        "nll_hybrid",
        "mse_n",
        "mse_f",
        "shuffle_nll_f",
    )
    sums = {name: np.zeros(3, dtype=np.float64) for name in metric_names}
    counts = np.zeros(3, dtype=np.int64)
    cover_counts = {
        alpha: np.zeros(3, dtype=np.int64) for alpha in coverage_levels
    }
    floor_count = 0
    upper_count = 0
    scale_count = 0

    model_n.eval()
    model_f.eval()
    with torch.no_grad():
        for start in range(0, rows, batch_size):
            stop = min(start + batch_size, rows)
            expanded = expand_all_targets(
                standardized_range[start:stop],
                standardized_null[start:stop],
                level_index[start:stop],
            )
            shuffled = expand_all_targets(
                shuffled_range[start:stop],
                standardized_null[start:stop],
                level_index[start:stop],
            )
            range_device = expanded.range_context.to(device)
            null_device = expanded.null.to(device)
            level_device = expanded.level_index.to(device)
            target_index_device = expanded.target_index.to(device)
            target = expanded.target_value.to(device)
            mean_n, scale_n = model_n(
                range_device,
                null_device,
                level_device,
                target_index_device,
                use_range=False,
            )
            mean_f, scale_f = model_f(
                range_device,
                null_device,
                level_device,
                target_index_device,
                use_range=True,
            )
            mean_shuffled, scale_shuffled = model_f(
                shuffled.range_context.to(device),
                shuffled.null.to(device),
                shuffled.level_index.to(device),
                shuffled.target_index.to(device),
                use_range=True,
            )
            nll_n = student_t_nll(target, mean_n, scale_n)
            nll_f = student_t_nll(target, mean_f, scale_f)
            nll_hybrid = student_t_nll(target, mean_f, scale_n)
            shuffle_nll = student_t_nll(
                shuffled.target_value.to(device), mean_shuffled, scale_shuffled
            )
            pit = student_t_pit(target, mean_f, scale_f)
            batch_values = {
                "nll_n": nll_n.detach().cpu().numpy(),
                "nll_f": nll_f.detach().cpu().numpy(),
                "nll_hybrid": nll_hybrid.detach().cpu().numpy(),
                "mse_n": ((target - mean_n) ** 2).detach().cpu().numpy(),
                "mse_f": ((target - mean_f) ** 2).detach().cpu().numpy(),
                "shuffle_nll_f": shuffle_nll.detach().cpu().numpy(),
            }
            target_indices = expanded.target_index.numpy()
            pit_values = pit.detach().cpu().numpy()
            for target_index in range(3):
                mask = target_indices == target_index
                counts[target_index] += int(np.count_nonzero(mask))
                for name in metric_names:
                    sums[name][target_index] += float(
                        np.sum(batch_values[name][mask], dtype=np.float64)
                    )
                for alpha in coverage_levels:
                    lower, upper = (1.0 - alpha) / 2.0, (1.0 + alpha) / 2.0
                    cover_counts[alpha][target_index] += int(
                        np.count_nonzero(
                            (pit_values[mask] >= lower) & (pit_values[mask] <= upper)
                        )
                    )
            scales = torch.cat((scale_n, scale_f))
            floor_count += int(
                torch.count_nonzero(scales <= 1.01 * scale_floor).item()
            )
            upper_count += int(torch.count_nonzero(scales >= upper_scale).item())
            scale_count += int(scales.numel())

    means = {name: sums[name] / counts for name in metric_names}
    output: dict[str, Any] = {
        "nll_n": means["nll_n"],
        "nll_f": means["nll_f"],
        "range_gain": means["nll_n"] - means["nll_f"],
        "range_mse_gain": means["mse_n"] - means["mse_f"],
        "shuffle_penalty": means["shuffle_nll_f"] - means["nll_f"],
        "mean_nll_contribution": means["nll_n"] - means["nll_hybrid"],
        "scale_nll_contribution": means["nll_hybrid"] - means["nll_f"],
        "scale_floor_fraction": floor_count / max(scale_count, 1),
        "upper_scale_fraction": upper_count / max(scale_count, 1),
        "coverage": {
            alpha: cover_counts[alpha] / counts for alpha in coverage_levels
        },
    }
    if any(
        not np.all(np.isfinite(value))
        for value in output.values()
        if isinstance(value, np.ndarray)
    ):
        raise FloatingPointError("non-finite N1 level statistic")
    return output


def image_statistics_from_luma(
    luma: np.ndarray,
    path_identity: str,
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    stride: int,
    device: torch.device,
) -> dict[str, float]:
    raw_levels = raw_token_levels_from_luma(luma, protocol, stride=stride)
    level_outputs = []
    for level, (range_context, null) in enumerate(raw_levels):
        level_index = torch.full((len(null),), level, dtype=torch.long)
        standardized_range, standardized_null = standardizer.transform(
            range_context, null, level_index
        )
        level_outputs.append(
            _score_one_level(
                standardized_range,
                standardized_null,
                level,
                model_n,
                model_f,
                protocol,
                device=device,
                shuffle_seed=stable_seed(
                    int(protocol["conditional_gate"]["bootstrap_seed"]),
                    path_identity,
                    level,
                ),
            )
        )

    output: dict[str, float] = {}
    vector_names = (
        "nll_n",
        "nll_f",
        "range_gain",
        "range_mse_gain",
        "shuffle_penalty",
        "mean_nll_contribution",
        "scale_nll_contribution",
    )
    for name in vector_names:
        matrix = np.stack([level_output[name] for level_output in level_outputs])
        output[name] = float(np.mean(matrix))
        for level in range(3):
            output[f"{name}_level{level + 1}"] = float(np.mean(matrix[level]))
            for target in range(3):
                output[f"{name}_level{level + 1}_target{target}"] = float(
                    matrix[level, target]
                )
    output["scale_floor_fraction"] = float(
        max(level_output["scale_floor_fraction"] for level_output in level_outputs)
    )
    output["upper_scale_fraction"] = float(
        max(level_output["upper_scale_fraction"] for level_output in level_outputs)
    )
    for alpha in map(float, protocol["diagnostics_only"]["raw_pit_coverages"]):
        coverage = np.stack(
            [level_output["coverage"][alpha] for level_output in level_outputs]
        )
        output[f"coverage_{alpha:.2f}"] = float(np.mean(coverage))
    if not all(np.isfinite(value) for value in output.values()):
        raise FloatingPointError("non-finite N1 image statistic")
    return output


def image_statistics(
    path: Path,
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    stride: int,
    device: torch.device,
) -> dict[str, float]:
    return image_statistics_from_luma(
        load_luma_center_crop(path, resolution=256),
        str(path),
        model_n,
        model_f,
        standardizer,
        protocol,
        stride=stride,
        device=device,
    )


def mean_full_nll_from_luma(
    luma: np.ndarray,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    stride: int,
    device: torch.device,
) -> float:
    level_means = []
    batch_size = int(protocol["models"]["token_batch_size"])
    model_f.eval()
    with torch.no_grad():
        for level, (range_context, null) in enumerate(
            raw_token_levels_from_luma(luma, protocol, stride=stride)
        ):
            levels = torch.full((len(null),), level, dtype=torch.long)
            standardized_range, standardized_null = standardizer.transform(
                range_context, null, levels
            )
            total, count = 0.0, 0
            for start in range(0, len(null), batch_size):
                stop = min(start + batch_size, len(null))
                expanded = expand_all_targets(
                    standardized_range[start:stop],
                    standardized_null[start:stop],
                    levels[start:stop],
                )
                mean, scale = model_f(
                    expanded.range_context.to(device),
                    expanded.null.to(device),
                    expanded.level_index.to(device),
                    expanded.target_index.to(device),
                    use_range=True,
                )
                nll = student_t_nll(expanded.target_value.to(device), mean, scale)
                total += float(torch.sum(nll).cpu())
                count += int(nll.numel())
            level_means.append(total / count)
    return float(np.mean(level_means))


def translation_audit(
    gate_rows: list[dict[str, str]],
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    protocol: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    first_by_source: dict[str, dict[str, str]] = {}
    for row in gate_rows:
        first_by_source.setdefault(row["source"], row)
    shifts = ((1, 0), (0, 1), (1, 1))
    stride = int(protocol["preprocessing"]["translation_audit_coarse_stride"])
    maximum = 0.0
    details = []
    for source, row in sorted(first_by_source.items()):
        luma = load_luma_center_crop(Path(row["path"]), resolution=256)
        anchor = mean_full_nll_from_luma(
            luma, model_f, standardizer, protocol, stride=stride, device=device
        )
        relative = {}
        for dy, dx in shifts:
            score = mean_full_nll_from_luma(
                np.roll(luma, shift=(dy, dx), axis=(0, 1)),
                model_f,
                standardizer,
                protocol,
                stride=stride,
                device=device,
            )
            difference = abs(score - anchor) / max(abs(anchor), 1e-12)
            relative[f"shift_{dy}_{dx}"] = difference
            maximum = max(maximum, difference)
        details.append({"source": source, "anchor": anchor, "relative": relative})
    return {"maximum_relative_difference": maximum, "details": details}


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol)
    verify_protocol_constants(protocol)
    train_rows, gate_rows = read_real_roles(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    protected_outputs = (args.output / "checkpoint.pt", args.output / "metrics.json")
    if any(path.exists() for path in protected_outputs):
        raise RuntimeError("N1 frozen output already exists; overwrite is forbidden")
    lock_path = args.output / ".run.lock"
    try:
        lock_handle = lock_path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError(
            "N1 exclusive lock exists; audit the interrupted run before removal"
        ) from error
    lock_handle.write(json.dumps({"protocol_sha256": sha256_file(args.protocol)}))
    lock_handle.close()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = int(protocol["models"]["identical_initialization_seed"])
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N1 device: {device}", flush=True)

    raw_range, raw_null, train_levels = extract_training_arrays(train_rows, protocol)
    standardizer = PerLevelRobustStandardizer.fit(
        raw_range,
        raw_null,
        train_levels,
        scale_floor=float(protocol["standardization"]["scale_floor"]),
    )
    standardized_range, standardized_null = standardizer.transform(
        raw_range, raw_null, train_levels
    )
    del raw_range, raw_null

    model_n, model_f = make_matched_model_pair(
        seed=seed, device=device, dtype=torch.float32
    )
    initial_n_hash, initial_f_hash = state_sha256(model_n), state_sha256(model_f)
    if initial_n_hash != initial_f_hash or parameter_count(model_n) != parameter_count(model_f):
        raise RuntimeError("N/F initialization or parameter-count mismatch")
    model_spec = protocol["models"]
    training = CPLTrainingConfig(
        epochs=int(model_spec["epochs"]),
        batch_size=int(model_spec["token_batch_size"]),
        learning_rate=float(model_spec["learning_rate"]),
        weight_decay=float(model_spec["weight_decay"]),
        max_grad_norm=float(model_spec["gradient_clip_norm"]),
        seed=int(model_spec["training_order_seed"]),
    )
    print("N1 training null-only N", flush=True)
    history_n = train_masked_student_t_model(
        model_n,
        standardized_range,
        standardized_null,
        train_levels,
        use_range=False,
        config=training,
    )
    print("N1 training full F", flush=True)
    history_f = train_masked_student_t_model(
        model_f,
        standardized_range,
        standardized_null,
        train_levels,
        use_range=True,
        config=training,
    )
    del standardized_range, standardized_null, train_levels

    checkpoint = {
        "protocol_sha256": sha256_file(args.protocol),
        "model_n": {key: value.detach().cpu() for key, value in model_n.state_dict().items()},
        "model_f": {key: value.detach().cpu() for key, value in model_f.state_dict().items()},
        "standardizer": standardizer.state_dict(),
        "history_n": history_n.epoch_nll,
        "history_f": history_f.epoch_nll,
        "initial_state_sha256": initial_n_hash,
    }
    torch.save(checkpoint, args.output / "checkpoint.pt")

    scored: list[dict[str, Any]] = []
    gate_stride = int(protocol["preprocessing"]["gate_coarse_stride"])
    for index, row in enumerate(gate_rows, start=1):
        values = image_statistics(
            Path(row["path"]),
            model_n,
            model_f,
            standardizer,
            protocol,
            stride=gate_stride,
            device=device,
        )
        scored.append(
            {
                "path": row["path"],
                "source": row["source"],
                "content_sha256": row["content_sha256"],
                **values,
            }
        )
        if index % 10 == 0 or index == len(gate_rows):
            print(f"N1 conditional gate {index}/{len(gate_rows)}", flush=True)

    gate_spec = protocol["conditional_gate"]
    replicate_count = int(gate_spec["bootstrap_replicates"])
    bootstrap_seed = int(gate_spec["bootstrap_seed"])
    primary_fields = ("range_gain", "range_mse_gain", "shuffle_penalty")
    bootstrap = {
        field: stratified_macro_bootstrap(
            scored,
            field,
            replicates=replicate_count,
            seed=stable_seed(bootstrap_seed, field),
        )
        for field in primary_fields
    }
    sources = tuple(str(value) for value in protocol["data"]["sources"])
    by_source = {}
    for source in sources:
        subset = [row for row in scored if row["source"] == source]
        by_source[source] = {
            field: float(np.mean([row[field] for row in subset]))
            for field in primary_fields
        }
        by_source[source]["range_gain_positive_count"] = int(
            sum(float(row["range_gain"]) > 0.0 for row in subset)
        )
        by_source[source]["image_count"] = len(subset)

    translation = translation_audit(
        gate_rows, model_f, standardizer, protocol, device=device
    )
    pass_spec = gate_spec["pass"]
    maximum_floor = max(float(row["scale_floor_fraction"]) for row in scored)
    maximum_upper = max(float(row["upper_scale_fraction"]) for row in scored)
    checks = {
        "range_nll_gain_ci": bootstrap["range_gain"]["ci95_low"]
        > float(pass_spec["range_nll_gain_macro_lower_ci_strictly_above"]),
        "range_mse_gain_ci": bootstrap["range_mse_gain"]["ci95_low"]
        > float(pass_spec["range_mse_gain_macro_lower_ci_strictly_above"]),
        "shuffle_penalty_ci": bootstrap["shuffle_penalty"]["ci95_low"]
        > float(pass_spec["shuffle_penalty_macro_lower_ci_strictly_above"]),
        "all_source_range_means": all(
            by_source[source]["range_gain"]
            > float(pass_spec["range_nll_gain_source_mean_strictly_above"])
            for source in sources
        ),
        "all_source_positive_counts": all(
            by_source[source]["range_gain_positive_count"]
            >= int(pass_spec["range_nll_gain_positive_images_per_source_at_least"])
            for source in sources
        ),
        "scale_floor": maximum_floor <= float(pass_spec["maximum_scale_floor_fraction"]),
        "upper_scale": maximum_upper <= float(pass_spec["maximum_upper_scale_fraction"]),
        "translation": translation["maximum_relative_difference"]
        <= float(pass_spec["maximum_translation_relative_difference"]),
        "all_finite": all(
            np.isfinite(value)
            for row in scored
            for key, value in row.items()
            if key not in {"path", "source", "content_sha256"}
        ),
    }
    passed = all(checks.values())
    diagnostic_fields = ("mean_nll_contribution", "scale_nll_contribution")
    diagnostics = {
        field: stratified_macro_bootstrap(
            scored,
            field,
            replicates=replicate_count,
            seed=stable_seed(bootstrap_seed, field),
        )
        for field in diagnostic_fields
    }
    diagnostics["coverage"] = {
        f"coverage_{alpha:.2f}": float(
            np.mean([row[f"coverage_{alpha:.2f}"] for row in scored])
        )
        for alpha in map(float, protocol["diagnostics_only"]["raw_pit_coverages"])
    }
    metrics = {
        "protocol": {
            "path": str(args.protocol),
            "sha256": sha256_file(args.protocol),
            "status": protocol["status"],
        },
        "result": "CONDITIONAL_OPERATOR_ESTABLISHED_DEV_ONLY"
        if passed
        else "CONDITIONAL_RANGE_NULL_OPERATOR_NOT_ESTABLISHED",
        "non_unlocking": True,
        "checks": checks,
        "bootstrap": bootstrap,
        "by_source": by_source,
        "diagnostics": diagnostics,
        "maximum_scale_floor_fraction": maximum_floor,
        "maximum_upper_scale_fraction": maximum_upper,
        "translation_audit": translation,
        "training": {
            "device": str(device),
            "parameter_count_each": parameter_count(model_n),
            "initial_state_sha256": initial_n_hash,
            "initial_states_equal": initial_n_hash == initial_f_hash,
            "final_n_state_sha256": state_sha256(model_n),
            "final_f_state_sha256": state_sha256(model_f),
            "epoch_nll_n": history_n.epoch_nll,
            "epoch_nll_f": history_f.epoch_nll,
            "examples_per_epoch": history_n.examples_per_epoch,
        },
        "access_audit": {
            "unique_real_images": len(train_rows) + len(gate_rows),
            "real_decodes": len(train_rows) + len(gate_rows) + len(sources),
            "fake_images": 0,
            "genimage_evaluation_images": 0,
            "chameleon_images": 0,
            "dda_coco_images": 0,
        },
    }

    with (args.output / "image_statistics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = [
        "# SRN-CPL N1 native conditional development gate",
        "",
        f"Result: **{metrics['result']}**.",
        "",
        "This is a non-unlocking real-only development result, not a detector evaluation.",
        "",
        f"Range NLL gain: {bootstrap['range_gain']}",
        f"Range standardized-MSE gain: {bootstrap['range_mse_gain']}",
        f"Shuffled-range penalty: {bootstrap['shuffle_penalty']}",
        f"Mean/scale NLL contributions: {diagnostics}",
        f"Maximum translation relative difference: {translation['maximum_relative_difference']:.3e}",
        "",
        f"Checks: {checks}",
        "",
        "No fake, GenImage evaluation, Chameleon, or DDA-COCO image was loaded.",
    ]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps({"result": metrics["result"], "checks": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
