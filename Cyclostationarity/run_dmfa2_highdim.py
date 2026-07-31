from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

import run_dmfa0 as dmfa
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral_highdim import (
    context_names,
    highdim_conditional_tokens,
    target_names,
)


LOG_2PI = math.log(2.0 * math.pi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DMFA2 structured 24D real-only high-frequency tube pilot."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("dmfa2_highdim_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/dmfa2_highdim")
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


@dataclass(frozen=True)
class HDSpec:
    name: str
    rank: int


class GlobalFactorDensity(nn.Module):
    def __init__(
        self,
        context_dim: int,
        target_dim: int,
        hidden_dim: int,
        spec: HDSpec,
        sigma_minimum: float,
        tau_minimum: float,
    ) -> None:
        super().__init__()
        self.target_dim = target_dim
        self.spec = spec
        self.sigma_minimum = sigma_minimum
        self.tau_minimum = tau_minimum
        self.trunk = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        if spec.rank == 0:
            output_dim = 2 * target_dim
            self.raw_basis = None
        else:
            output_dim = target_dim + spec.rank + 1
            self.raw_basis = nn.Parameter(
                torch.randn(target_dim, spec.rank) / math.sqrt(target_dim)
            )
        self.head = nn.Linear(hidden_dim, output_dim)

    def basis(self) -> torch.Tensor:
        if self.raw_basis is None:
            raise RuntimeError("Diagonal model has no tangent basis")
        # One global small QR per batch, rather than one QR per patch.
        basis, _ = torch.linalg.qr(self.raw_basis, mode="reduced")
        return basis

    def positive(self, raw: torch.Tensor, floor: float) -> torch.Tensor:
        return F.softplus(raw.clamp(-8.0, 4.0)) + floor

    def score(self, context: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.head(self.trunk(context))
        d = self.target_dim
        if self.spec.rank == 0:
            mean = output[:, :d]
            scale = self.positive(output[:, d:], self.sigma_minimum)
            delta = target - mean
            nll = 0.5 * torch.sum(
                (delta / scale) ** 2 + 2.0 * torch.log(scale) + LOG_2PI,
                dim=-1,
            )
            nan = torch.full_like(nll, float("nan"))
            return {
                "nll": nll,
                "parallel": nan,
                "perp": nan,
                "eigengap": nan,
            }
        rank = self.spec.rank
        mean = output[:, :d]
        tau = self.positive(output[:, d : d + rank], self.tau_minimum)
        sigma = self.positive(output[:, -1], self.sigma_minimum)
        basis = self.basis()
        delta = target - mean
        tangent = delta @ basis
        tangent_sq = tangent**2
        total_sq = torch.sum(delta**2, dim=-1)
        normal_sq = torch.clamp(total_sq - torch.sum(tangent_sq, dim=-1), min=0.0)
        tangent_var = sigma[:, None] ** 2 + tau**2
        parallel_quad = torch.sum(tangent_sq / tangent_var, dim=-1)
        perp_quad = normal_sq / (sigma**2)
        logdet = torch.sum(torch.log(tangent_var), dim=-1) + (d - rank) * torch.log(
            sigma**2
        )
        nll = 0.5 * (parallel_quad + perp_quad + logdet + d * LOG_2PI)
        return {
            "nll": nll,
            "parallel": parallel_quad / rank,
            "perp": perp_quad / (d - rank),
            "eigengap": torch.min(tangent_var / (sigma[:, None] ** 2), dim=-1).values,
        }


def make_model(
    spec: HDSpec, protocol: dict[str, object], device: torch.device
) -> GlobalFactorDensity:
    config = protocol["density_model"]
    return GlobalFactorDensity(
        len(context_names()),
        len(target_names()),
        int(config["hidden_dimension"]),
        spec,
        float(config["sigma_minimum"]),
        float(config["tau_minimum"]),
    ).to(device)


def _token_one(item: tuple[str, int]) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    path, resolution = item
    luma = common_jpeg_luma(Path(path), resolution, 75, 2)
    return highdim_conditional_tokens(luma)


def extract_tokens(
    metadata: pd.DataFrame, resolution: int, workers: int, label: str
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    items = [(path, resolution) for path in metadata["path"].astype(str)]
    output = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for index, token in enumerate(executor.map(_token_one, items), 1):
            output.append(token)
            if index % 128 == 0 or index == len(items):
                print(f"  {label}: {index}/{len(items)} highdim tokens", flush=True)
    return output


def flatten(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([item[0] for item in tokens]),
        np.concatenate([item[1] for item in tokens]),
        np.asarray([len(item[0]) for item in tokens], dtype=np.int64),
    )


def standardize(
    context: np.ndarray,
    target: np.ndarray,
    transforms: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(
        (context - transforms["context_center"][None, :])
        / transforms["context_scale"][None, :],
        -8,
        8,
    )
    y = (target - transforms["target_center"][None, :]) / transforms[
        "target_scale"
    ][None, :]
    return x.astype(np.float32), y.astype(np.float32)


def score_arrays(
    model: GlobalFactorDensity,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 32768,
) -> dict[str, np.ndarray]:
    rows: dict[str, list[np.ndarray]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            yb = torch.from_numpy(y[start : start + batch_size]).to(device)
            for name, value in model.score(xb, yb).items():
                rows.setdefault(name, []).append(value.cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def train_model(
    spec: HDSpec,
    train_arrays: tuple[np.ndarray, np.ndarray],
    validation_arrays: tuple[np.ndarray, np.ndarray],
    protocol: dict[str, object],
    device: torch.device,
    seed: int,
) -> tuple[GlobalFactorDensity, list[dict[str, float]]]:
    dmfa.seed_everything(seed)
    model = make_model(spec, protocol, device)
    config = protocol["optimization"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    x_train, y_train = train_arrays
    x_val, y_val = validation_arrays
    x_tensor = torch.from_numpy(x_train).to(device)
    y_tensor = torch.from_numpy(y_train).to(device)
    batch_size = int(config["batch_size"])
    best_nll, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(int(config["maximum_epochs"])):
        model.train()
        permutation = torch.randperm(len(x_tensor), device=device)
        total, count = 0.0, 0
        for start in range(0, len(x_tensor), batch_size):
            index = permutation[start : start + batch_size]
            loss = model.score(x_tensor[index], y_tensor[index])["nll"].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        val_nll = float(np.mean(score_arrays(model, x_val, y_val, device)["nll"]))
        history.append(
            {"epoch": epoch + 1, "train_nll": total / count, "validation_nll": val_nll}
        )
        print(
            f"  {spec.name} epoch {epoch + 1:02d}: train={total / count:.5f} "
            f"validation={val_nll:.5f}",
            flush=True,
        )
        if val_nll < best_nll - 1e-4:
            best_nll = val_nll
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]):
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint for {spec.name}")
    model.load_state_dict(best_state)
    return model, history


def image_frame(
    metadata: pd.DataFrame,
    patch_scores: dict[str, np.ndarray],
    lengths: np.ndarray,
    unconditional_patch_nll: np.ndarray,
) -> pd.DataFrame:
    scores = dmfa.aggregate_images(patch_scores, lengths)
    scores["unconditional_nll_mean"] = dmfa.aggregate_scalar(
        unconditional_patch_nll, lengths
    )
    scores["conditional_gain_mean"] = (
        scores["unconditional_nll_mean"] - scores["nll_mean"]
    )
    return pd.concat([metadata.reset_index(drop=True), scores], axis=1)


def stable_half(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, second = [], []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_hash"] = group["path"].astype(str).map(
            lambda value: hashlib.sha256(f"{seed}|{value.lower()}".encode()).hexdigest()
        )
        group = group.sort_values("_hash").drop(columns="_hash")
        middle = len(group) // 2
        first.append(group.iloc[:middle])
        second.append(group.iloc[middle:])
    return pd.concat(first, ignore_index=True), pd.concat(second, ignore_index=True)


def smooth_max(arrays: list[np.ndarray]) -> np.ndarray:
    matrix = np.stack(arrays, axis=1)
    maximum = np.max(matrix, axis=1, keepdims=True)
    return np.log(np.mean(np.exp(np.clip(matrix - maximum, -40, 0)), axis=1)) + maximum[:, 0]


def fit_branch_calibration(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    definitions = {
        "parallel_high": ("parallel_mean", 1.0),
        "perp_high": ("perp_mean", 1.0),
        "gain_low": ("conditional_gain_mean", -1.0),
        "nll_high": ("nll_mean", 1.0),
    }
    output = {}
    for name, (column, direction) in definitions.items():
        center, scale = dmfa.robust_fit(frame[[column]].to_numpy(), floor=1e-5)
        output[name] = {
            "column": column,
            "direction": direction,
            "center": float(center[0]),
            "scale": float(scale[0]),
        }
    return output


def add_detection_scores(
    frame: pd.DataFrame, calibration: dict[str, dict[str, float]]
) -> None:
    for name, config in calibration.items():
        frame[f"Z_{name}"] = float(config["direction"]) * (
            frame[str(config["column"])].to_numpy(dtype=np.float64)
            - float(config["center"])
        ) / float(config["scale"])
    frame["S_geometry_union"] = smooth_max(
        [frame["Z_parallel_high"].to_numpy(), frame["Z_perp_high"].to_numpy()]
    )
    frame["S_tube_union"] = smooth_max(
        [
            frame["Z_parallel_high"].to_numpy(),
            frame["Z_perp_high"].to_numpy(),
            frame["Z_gain_low"].to_numpy(),
        ]
    )
    frame["S_nll_high"] = frame["Z_nll_high"]


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


def evaluation_metrics(
    frame: pd.DataFrame, score: str, threshold: float
) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    decision = values > threshold
    real, fake = label == 0, label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    args = parse_args()
    protocol = dmfa.read_protocol(args.protocol)
    dmfa.verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = protocol["data"]
    real = dmfa.read_real_metadata(Path(str(data["real_metadata"])))
    reference_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    selection_meta = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    resolution = int(protocol["preprocessing"]["resolution"])
    reference_tokens = extract_tokens(reference_meta, resolution, args.workers, "reference real")
    selection_tokens = extract_tokens(selection_meta, resolution, args.workers, "selection real")
    heldout_tokens = extract_tokens(heldout_meta, resolution, args.workers, "heldout real")
    ref_context, ref_target, ref_lengths = flatten(reference_tokens)
    sel_context, sel_target, sel_lengths = flatten(selection_tokens)
    hold_context, hold_target, hold_lengths = flatten(heldout_tokens)
    target_center, target_scale = dmfa.robust_fit(ref_target)
    transforms = {
        "context_center": np.mean(ref_context, axis=0),
        "context_scale": np.maximum(np.std(ref_context, axis=0), 1e-6),
        "target_center": target_center,
        "target_scale": target_scale,
    }
    np.savez(args.output / "transforms.npz", **transforms)
    x_ref, y_ref = standardize(ref_context, ref_target, transforms)
    x_sel, y_sel = standardize(sel_context, sel_target, transforms)
    x_hold, y_hold = standardize(hold_context, hold_target, transforms)
    unconditional = dmfa.fit_unconditional_gaussian(
        y_ref, float(protocol["density_model"]["unconditional_covariance_ridge"])
    )
    unconditional_sel = dmfa.unconditional_nll(y_sel, unconditional)
    unconditional_hold = dmfa.unconditional_nll(y_hold, unconditional)
    specs = [HDSpec(**item) for item in protocol["model_candidates"]]
    models, histories, rows, selection_frames, heldout_frames = {}, {}, [], {}, {}
    for index, spec in enumerate(specs):
        print(f"Training DMFA2 candidate {spec.name}", flush=True)
        model, history = train_model(
            spec,
            (x_ref, y_ref),
            (x_sel, y_sel),
            protocol,
            device,
            seed + 100 * (index + 1),
        )
        models[spec.name] = model
        histories[spec.name] = history
        torch.save(
            {"spec": spec.__dict__, "state_dict": model.state_dict()},
            args.output / f"{spec.name}.pt",
        )
        selection_frame = image_frame(
            selection_meta,
            score_arrays(model, x_sel, y_sel, device),
            sel_lengths,
            unconditional_sel,
        )
        heldout_frame = image_frame(
            heldout_meta,
            score_arrays(model, x_hold, y_hold, device),
            hold_lengths,
            unconditional_hold,
        )
        selection_frames[spec.name] = selection_frame
        heldout_frames[spec.name] = heldout_frame
        rows.append(
            {
                "name": spec.name,
                "rank": spec.rank,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "selection_nll_mean": float(selection_frame["nll_mean"].mean()),
                "selection_nll_se": float(
                    selection_frame["nll_mean"].std(ddof=1) / math.sqrt(len(selection_frame))
                ),
                "heldout_nll_mean": float(heldout_frame["nll_mean"].mean()),
            }
        )
    comparison = pd.DataFrame(rows)
    factor = comparison.loc[comparison["rank"] > 0]
    best = factor.loc[factor["selection_nll_mean"].idxmin()]
    cutoff = float(best["selection_nll_mean"] + best["selection_nll_se"])
    selected = (
        factor.loc[factor["selection_nll_mean"] <= cutoff]
        .sort_values(["parameters", "selection_nll_mean"])
        .iloc[0]
    )
    selected_name = str(selected["name"])
    diagonal_name = str(comparison.loc[comparison["rank"].eq(0), "name"].iloc[0])
    selected_heldout = heldout_frames[selected_name]
    difference_diag = (
        selected_heldout["nll_mean"].to_numpy()
        - heldout_frames[diagonal_name]["nll_mean"].to_numpy()
    )
    unconditional_hold_image = dmfa.aggregate_scalar(unconditional_hold, hold_lengths)
    difference_unconditional = (
        selected_heldout["nll_mean"].to_numpy() - unconditional_hold_image
    )
    replicates = int(protocol["real_only_gate"]["bootstrap_replicates"])
    ci_diag = dmfa.bootstrap_mean_ci(difference_diag, replicates, seed + 701)
    ci_unconditional = dmfa.bootstrap_mean_ci(
        difference_unconditional, replicates, seed + 702
    )
    image_fit, score_calibration = stable_half(selection_frames[selected_name], seed)
    branch_calibration = fit_branch_calibration(image_fit)
    add_detection_scores(image_fit, branch_calibration)
    add_detection_scores(score_calibration, branch_calibration)
    add_detection_scores(selected_heldout, branch_calibration)
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        score_calibration, primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(selected_heldout, primary, threshold)
    eigengap = float(selected_heldout["eigengap_mean"].median())
    gate = protocol["real_only_gate"]
    passed = bool(
        ci_diag[1] < 0
        and ci_unconditional[1] < 0
        and eigengap >= float(gate["median_eigengap_at_least"])
        and fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(args.protocol),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "feature_code_sha256": dmfa.sha256(
            Path("cyclo_pilot/conditional_spectral_highdim.py")
        ),
        "selected_model": selected_name,
        "one_se_cutoff": cutoff,
        "candidate_comparison": comparison.to_dict(orient="records"),
        "histories": histories,
        "fake_images_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "selected_minus_diag_nll_ci95": list(ci_diag),
            "selected_minus_unconditional_nll_ci95": list(ci_unconditional),
            "median_eigengap": eigengap,
            "primary_score": primary,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "branch_calibration": branch_calibration,
    }
    with (args.output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    comparison.to_csv(args.output / "model_comparison.csv", index=False)
    image_fit.to_csv(args.output / "real_image_fit_scores.csv", index=False)
    score_calibration.to_csv(args.output / "real_calibration_scores.csv", index=False)
    selected_heldout.to_csv(args.output / "real_heldout_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not passed:
        (args.output / "report.md").write_text(
            "# DMFA2 result\n\nReal-only gate failed; no fake or Chameleon image was read.\n",
            encoding="utf-8",
        )
        return
    selected_model = models[selected_name]
    test_meta = {
        "genimage": dmfa.read_test_metadata(
            Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
        ),
        "chameleon_a": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_a_metadata"])), "chameleon_a", "strict_zero_shot"
        ),
        "chameleon_b": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_b_metadata"])), "chameleon_b", "strict_zero_shot"
        ),
    }
    test_frames = {}
    for name, metadata in test_meta.items():
        tokens = extract_tokens(metadata, resolution, args.workers, name)
        context, target, lengths = flatten(tokens)
        x, y = standardize(context, target, transforms)
        uncond = dmfa.unconditional_nll(y, unconditional)
        frame = image_frame(
            metadata, score_arrays(selected_model, x, y, device), lengths, uncond
        )
        add_detection_scores(frame, branch_calibration)
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
        test_frames[name] = frame
    evaluation: dict[str, object] = {"selected_model": selected_name, "scores": {}}
    combined = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]], ignore_index=True
    )
    for score in ("S_geometry_union", "S_tube_union", "S_nll_high"):
        score_threshold, _ = dmfa.source_worst_threshold(
            score_calibration, score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        evaluation["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(selected_heldout, score, score_threshold),
            "genimage": {
                **evaluation_metrics(test_frames["genimage"], score, score_threshold),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": evaluation_metrics(
                test_frames["chameleon_a"], score, score_threshold
            ),
            "chameleon_b": evaluation_metrics(
                test_frames["chameleon_b"], score, score_threshold
            ),
            "chameleon_combined": evaluation_metrics(
                combined, score, score_threshold
            ),
        }
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, ensure_ascii=False)
    result = evaluation["scores"][primary]
    report = (
        "# DMFA2 structured high-dimensional result\n\n"
        f"Selected real-only model: `{selected_name}`. Gate: **PASS**.\n\n"
        f"GenImage Macro-AUROC: **{result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
