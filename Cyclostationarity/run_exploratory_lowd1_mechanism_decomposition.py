from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.special import digamma, gammaln
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import load_luma_center_crop
from cyclo_pilot.srn_cpl_neural import (
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    expand_all_targets,
    reparameterize_range_context,
)
from cyclo_pilot.srn_range_null import multiscale_all_path_range_null_vectors
from run_exploratory_srn_level1_aggregation_third_block import selection_digest


GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
DF = 5.0
EPSILON = 1.0e-12
AUROC_FIELDS = (
    "low_D1",
    "A_F",
    "S_F",
    "R_FN",
    "C_FN",
    "G_NLL",
    "neg_S_F",
    "low_D1_N",
)
CORRELATION_FIELDS = (
    "low_D1",
    "A_F",
    "S_F",
    "R_FN",
    "C_FN",
    "G_NLL",
    "neg_S_F",
    "low_D1_N",
    "ZAMP_F",
    "heteroscedastic_interaction_F",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-shot third-block low_D1 mechanism decomposition."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("lowd1_mechanism_decomposition_protocol_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/exploratory_lowd1_mechanism_decomposition"),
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
        raise RuntimeError("low_D1 mechanism protocol is not frozen")
    if protocol.get("status") != "development_fake_informed_one_shot":
        raise RuntimeError("unexpected low_D1 mechanism protocol status")
    if float(protocol["decomposition"]["epsilon"]) != EPSILON:
        raise RuntimeError("low_D1 decomposition epsilon changed")
    return protocol


def _verify_file(name: str, spec: Mapping[str, Any]) -> None:
    path = Path(str(spec["path"]))
    if not path.is_file() or sha256_file(path) != str(spec["sha256"]):
        raise RuntimeError(f"low_D1 mechanism frozen input mismatch: {name}")


def verify_frozen_inputs(protocol: Mapping[str, Any], runner_path: Path) -> None:
    for name, spec in protocol["parents"].items():
        _verify_file(name, spec)
    for name, spec in protocol["implementation"]["dependencies"].items():
        _verify_file(f"dependency/{name}", spec)
    expected = str(protocol["implementation"]["runner_sha256"])
    if expected == "TO_BE_FROZEN" or sha256_file(runner_path) != expected:
        raise RuntimeError("low_D1 mechanism runner hash mismatch")


def read_frozen_selection(
    protocol: Mapping[str, Any], *, verify_content: bool
) -> list[dict[str, str]]:
    spec = protocol["parents"]["selection_manifest"]
    with Path(str(spec["path"])).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "selection_rank",
        "label",
        "generator",
        "path",
        "selection_key",
        "width",
        "height",
        "content_sha256",
    }
    if len(rows) != int(spec["rows"]) or not rows or not required.issubset(rows[0]):
        raise RuntimeError("frozen mechanism selection count/schema changed")
    rows.sort(key=lambda row: int(row["selection_rank"]))
    if [int(row["selection_rank"]) for row in rows] != list(range(len(rows))):
        raise RuntimeError("mechanism selection ranks are not contiguous")
    counts = Counter((row["label"], row["generator"]) for row in rows)
    expected = Counter({("real", "real"): 128})
    expected.update({("fake", generator): 128 for generator in GENERATORS})
    if counts != expected:
        raise RuntimeError(f"unexpected mechanism cohort composition: {dict(counts)}")
    if selection_digest(rows) != str(spec["selection_digest_sha256"]):
        raise RuntimeError("mechanism selection semantic digest changed")
    if len({row["content_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("mechanism selection has duplicate content")
    if verify_content:
        for row in rows:
            path = Path(row["path"])
            if not path.is_file() or sha256_file(path) != row["content_sha256"]:
                raise RuntimeError(f"mechanism selected content mismatch: {path}")
    return rows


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
        raise RuntimeError("mechanism checkpoint/protocol anchor mismatch")
    model_n, model_f = MaskedStudentTCPL(), MaskedStudentTCPL()
    model_n.load_state_dict(checkpoint["model_n"], strict=True)
    model_f.load_state_dict(checkpoint["model_f"], strict=True)
    for model in (model_n, model_f):
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    standardizer = PerLevelRobustStandardizer.from_state_dict(checkpoint["standardizer"])
    return model_n, model_f, standardizer, n1_protocol


def raw_stride2_level1_tokens(
    path: Path, n1_protocol: Mapping[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    luma = load_luma_center_crop(path, resolution=256)
    prep = n1_protocol["preprocessing"]
    context_size = int(prep["range_context_size"])
    raw = multiscale_all_path_range_null_vectors(
        luma,
        levels=1,
        stride=2,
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
    if tuple(null.shape) != (4 * 64 * 64, 3):
        raise RuntimeError("mechanism stride-2 level-1 token shape changed")
    return range_context, null


def student_t_coding_gap(z: np.ndarray, df: float = DF) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("coding-gap z must be finite")
    constant = float(digamma((df + 1.0) / 2.0) - digamma(df / 2.0))
    return 0.5 * (df + 1.0) * (
        np.log1p(np.square(values) / df) - constant
    )


def student_t_nll(
    residual: np.ndarray, scale: np.ndarray, df: float = DF
) -> np.ndarray:
    e = np.asarray(residual, dtype=np.float64)
    s = np.asarray(scale, dtype=np.float64)
    if e.shape != s.shape or not np.all(np.isfinite(e)) or not np.all(np.isfinite(s)):
        raise ValueError("Student-t NLL inputs must be matched and finite")
    if np.any(s <= 0.0):
        raise ValueError("Student-t scale must be positive")
    z = e / s
    constant = (
        0.5 * math.log(df * math.pi)
        + float(gammaln(df / 2.0))
        - float(gammaln((df + 1.0) / 2.0))
    )
    return np.log(s) + constant + 0.5 * (df + 1.0) * np.log1p(
        np.square(z) / df
    )


def decompose_arrays(
    residual_n: np.ndarray,
    scale_n: np.ndarray,
    residual_f: np.ndarray,
    scale_f: np.ndarray,
    *,
    epsilon: float = EPSILON,
) -> dict[str, float]:
    e_n = np.asarray(residual_n, dtype=np.float64).reshape(-1)
    e_f = np.asarray(residual_f, dtype=np.float64).reshape(-1)
    s_n = np.asarray(scale_n, dtype=np.float64).reshape(-1)
    s_f = np.asarray(scale_f, dtype=np.float64).reshape(-1)
    if not (e_n.shape == e_f.shape == s_n.shape == s_f.shape) or len(e_f) == 0:
        raise ValueError("mechanism arrays must be matched non-empty vectors")
    if not all(np.all(np.isfinite(values)) for values in (e_n, e_f, s_n, s_f)):
        raise FloatingPointError("non-finite mechanism array")
    if np.any(s_n <= 0.0) or np.any(s_f <= 0.0):
        raise ValueError("non-positive mechanism scale")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("mechanism epsilon must be positive")

    mse_n = float(np.mean(np.square(e_n), dtype=np.float64))
    mse_f = float(np.mean(np.square(e_f), dtype=np.float64))
    a_n = -0.5 * math.log(mse_n + epsilon)
    a_f = -0.5 * math.log(mse_f + epsilon)
    log_scale_n = np.log(s_n)
    log_scale_f = np.log(s_f)
    s_n_mean = float(np.mean(log_scale_n, dtype=np.float64))
    s_f_mean = float(np.mean(log_scale_f, dtype=np.float64))
    z_n, z_f = e_n / s_n, e_f / s_f
    d_n_values, d_f_values = student_t_coding_gap(z_n), student_t_coding_gap(z_f)
    d_n = float(np.mean(d_n_values, dtype=np.float64))
    d_f = float(np.mean(d_f_values, dtype=np.float64))
    c_fn = d_n - d_f
    low_d1_n, low_d1 = -d_n, -d_f
    r_fn = math.log((mse_n + epsilon) / (mse_f + epsilon))
    nll_n = float(np.mean(student_t_nll(e_n, s_n), dtype=np.float64))
    nll_f = float(np.mean(student_t_nll(e_f, s_f), dtype=np.float64))
    g_nll = nll_n - nll_f
    scale_log_gain = s_n_mean - s_f_mean
    zamp_n = -0.5 * math.log(float(np.mean(np.square(z_n))) + epsilon)
    zamp_f = -0.5 * math.log(float(np.mean(np.square(z_f))) + epsilon)

    result = {
        "low_D1": low_d1,
        "D_F": d_f,
        "D_N": d_n,
        "low_D1_N": low_d1_n,
        "A_F": a_f,
        "A_N": a_n,
        "S_F": s_f_mean,
        "S_N": s_n_mean,
        "neg_S_F": -s_f_mean,
        "R_FN": r_fn,
        "C_FN": c_fn,
        "G_NLL": g_nll,
        "scale_log_gain_N_minus_F": scale_log_gain,
        "NLL_F": nll_f,
        "NLL_N": nll_n,
        "MSE_F": mse_f,
        "MSE_N": mse_n,
        "ZAMP_F": zamp_f,
        "ZAMP_N": zamp_n,
        "heteroscedastic_interaction_F": zamp_f - (a_f + s_f_mean),
        "heteroscedastic_interaction_N": zamp_n - (a_n + s_n_mean),
        "identity_low_D1_error": low_d1 - (low_d1_n + c_fn),
        "identity_R_FN_error": r_fn - 2.0 * (a_f - a_n),
        "identity_G_NLL_error": g_nll - (scale_log_gain + c_fn),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("non-finite mechanism component")
    return result


def decompose_image(
    path: Path,
    model_n: MaskedStudentTCPL,
    model_f: MaskedStudentTCPL,
    standardizer: PerLevelRobustStandardizer,
    n1_protocol: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, float]:
    range_context, null = raw_stride2_level1_tokens(path, n1_protocol)
    level_index = torch.zeros(len(null), dtype=torch.long)
    standardized_range, standardized_null = standardizer.transform(
        range_context, null, level_index
    )
    expanded = expand_all_targets(standardized_range, standardized_null, level_index)
    arguments = (
        expanded.range_context.to(device),
        expanded.null.to(device),
        expanded.level_index.to(device),
        expanded.target_index.to(device),
    )
    target = expanded.target_value.to(device)
    with torch.no_grad():
        mean_f, scale_f = model_f(*arguments, use_range=True)
        mean_n, scale_n = model_n(*arguments, use_range=False)
    return decompose_arrays(
        (target - mean_n).cpu().numpy(),
        scale_n.cpu().numpy(),
        (target - mean_f).cpu().numpy(),
        scale_f.cpu().numpy(),
    )


def auc_table(
    rows: Sequence[Mapping[str, Any]], fields: Iterable[str]
) -> dict[str, Any]:
    real = [row for row in rows if row["label"] == "real"]
    result: dict[str, Any] = {}
    roles = {
        "low_D1": "replicated_baseline",
        "A_F": "aligned_amplitude_component",
        "S_F": "aligned_scale_component",
        "R_FN": "aligned_mean_only_conditional_gain",
        "C_FN": "exact_coding_gap_component",
        "G_NLL": "scale_sensitive_conditional_nll_gain",
        "neg_S_F": "opposite_sign_scale_audit",
        "low_D1_N": "identity_control",
    }
    for field in fields:
        per_generator: dict[str, float] = {}
        for generator in GENERATORS:
            subset = real + [
                row
                for row in rows
                if row["label"] == "fake" and row["generator"] == generator
            ]
            labels = np.asarray([row["label"] == "fake" for row in subset], dtype=np.int64)
            scores = np.asarray([row[field] for row in subset], dtype=np.float64)
            per_generator[generator] = float(roc_auc_score(labels, scores))
        labels = np.asarray([row["label"] == "fake" for row in rows], dtype=np.int64)
        scores = np.asarray([row[field] for row in rows], dtype=np.float64)
        result[field] = {
            "role": roles[field],
            "direction": "higher_is_fake_like",
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
            "pooled_auroc": float(roc_auc_score(labels, scores)),
        }
    return result


def safe_correlations(x: Sequence[float], y: Sequence[float]) -> dict[str, float | None]:
    left, right = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1 or len(left) < 3:
        raise ValueError("correlation vectors must be matched with at least three values")
    if np.std(left) == 0.0 or np.std(right) == 0.0:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(pearsonr(left, right).statistic),
        "spearman": float(spearmanr(left, right).statistic),
    }


def correlation_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups = {"pooled": list(rows), "real": [row for row in rows if row["label"] == "real"]}
    groups.update(
        {
            generator: [
                row
                for row in rows
                if row["label"] == "fake" and row["generator"] == generator
            ]
            for generator in GENERATORS
        }
    )
    pairs = [(field, "low_D1") for field in CORRELATION_FIELDS if field != "low_D1"]
    pairs.extend(("G_NLL", field) for field in ("R_FN", "C_FN"))
    return {
        group: {
            f"{left}__vs__{right}": safe_correlations(
                [float(row[left]) for row in subset],
                [float(row[right]) for row in subset],
            )
            for left, right in pairs
        }
        for group, subset in groups.items()
    }


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty mechanism CSV")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_frozen_inputs(protocol, Path(__file__))
    selection = read_frozen_selection(protocol, verify_content=True)

    protected = [args.output / name for name in protocol["outputs"]["files"]]
    if any(path.exists() for path in protected):
        raise RuntimeError("mechanism output exists; overwrite is forbidden")
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / ".run.lock"
    try:
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"protocol_sha256": sha256_file(args.protocol)}))
    except FileExistsError as error:
        raise RuntimeError("mechanism run lock exists") from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_n, model_f, standardizer, n1_protocol = load_frozen_models(protocol, device)
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(selection, start=1):
        components = decompose_image(
            Path(row["path"]),
            model_n,
            model_f,
            standardizer,
            n1_protocol,
            device=device,
        )
        scored.append(
            {
                "selection_rank": int(row["selection_rank"]),
                "path": row["path"],
                "label": row["label"],
                "generator": row["generator"],
                "content_sha256": row["content_sha256"],
                **components,
            }
        )
        if index % 20 == 0 or index == len(selection):
            print(f"low_D1 mechanism {index}/{len(selection)}", flush=True)
    write_csv(args.output / "scores.csv", scored)

    results = auc_table(scored, AUROC_FIELDS)
    correlations = correlation_report(scored)
    identity_max_errors = {
        field: max(abs(float(row[field])) for row in scored)
        for field in (
            "identity_low_D1_error",
            "identity_R_FN_error",
            "identity_G_NLL_error",
        )
    }
    access_audit = {
        "selection_manifest_rows": len(selection),
        "selection_manifest_sha256": protocol["parents"]["selection_manifest"]["sha256"],
        "selection_digest_sha256": protocol["parents"]["selection_manifest"]["selection_digest_sha256"],
        "reselection_or_directory_enumeration": False,
        "registered_content_hash_verifications": len(selection),
        "F_forward_calls": len(selection),
        "N_forward_calls": len(selection),
        "forward_calls_per_image": 2,
        "all_components_share_same_tokens_and_forwards": True,
        "chameleon_images": 0,
        "dda_coco_images": 0,
        "biggan_fake_images": 0,
    }
    metrics = {
        "status": "development_fake_informed_one_shot",
        "claim": "mechanism decomposition, not a new candidate search",
        "directions_frozen_before_run": protocol["directions"],
        "results": results,
        "correlations": correlations,
        "identity_max_absolute_errors": identity_max_errors,
        "scale_sensitive_warning": "G_NLL includes predicted scales. N1 failed its upper-scale gate, so G_NLL cannot by itself establish the mechanism.",
        "access_audit": access_audit,
        "protocol_sha256": sha256_file(args.protocol),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output / "correlations.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )
    (args.output / "access_audit.json").write_text(
        json.dumps(access_audit, indent=2), encoding="utf-8"
    )
    lines = [
        "# Third-block low_D1 mechanism decomposition",
        "",
        "This is development, fake-informed evidence. It is not a new candidate search.",
        "G_NLL is scale-sensitive and cannot independently establish the mechanism because N1 failed its scale gate.",
        "",
        "| Quantity | Role | Macro AUROC | Minimum generator AUROC | Pooled AUROC |",
        "|---|---|---:|---:|---:|",
    ]
    for field in AUROC_FIELDS:
        item = results[field]
        lines.append(
            f"| {field} | {item['role']} | {item['macro_auroc']:.6f} | "
            f"{item['minimum_generator_auroc']:.6f} | {item['pooled_auroc']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"Identity maximum absolute errors: `{identity_max_errors}`.",
            f"Pooled G_NLL vs low_D1: `{correlations['pooled']['G_NLL__vs__low_D1']}`.",
            f"Pooled G_NLL vs R_FN: `{correlations['pooled']['G_NLL__vs__R_FN']}`.",
            f"Pooled G_NLL vs C_FN: `{correlations['pooled']['G_NLL__vs__C_FN']}`.",
            "",
            "The frozen selection manifest was reused verbatim; no reselection, Chameleon, or DDA-COCO access occurred.",
        ]
    )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock_path.unlink()
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
