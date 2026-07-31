from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

import run_cise_p3_dev as p3
from cyclo_pilot.csd import sha256


LOG_2PI = math.log(2.0 * math.pi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-only conditional density / mixture factor analyzer pilot."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("dmfa0_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/dmfa0")
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="Stop after the independent real-only gate even if it passes.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def robust_fit(values: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center[None, :]), axis=0)
    return center, np.maximum(scale, floor)


def higher_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="higher"))


def read_protocol(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    if not protocol.get("locked", False):
        raise RuntimeError("DMFA0 protocol must be locked before execution")
    return protocol


def verify_parents(protocol: dict[str, object]) -> None:
    for parent in protocol["parents"]:
        path = Path(str(parent["path"]))
        actual = sha256(path).lower()
        expected = str(parent["sha256"]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent hash mismatch: {path}: {actual} != {expected}"
            )


def read_real_metadata(path: Path) -> pd.DataFrame:
    frame = p3.read_metadata(path)
    if set(frame["label"].astype(str).str.lower()) != {"real"}:
        raise RuntimeError("Real-only metadata contains a non-real label")
    return frame


def read_test_metadata(path: Path, source: str, role: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    if not {"path", "label"}.issubset(header):
        raise RuntimeError(f"Test metadata lacks path/label: {path}")
    usecols = [column for column in ("path", "label", "generator", "content_id") if column in header]
    frame = pd.read_csv(path, usecols=usecols)
    frame["source"] = source
    frame["role"] = role
    if "generator" not in frame:
        frame["generator"] = np.where(
            frame["label"].astype(str).str.lower().eq("real"), "real", source
        )
    if "content_id" not in frame:
        frame["content_id"] = frame["path"]
    return frame[list(p3.META_COLUMNS)].copy()


def extract_tokens(
    metadata: pd.DataFrame,
    resolution: int,
    workers: int,
    label: str,
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    return p3.extract_tokens(
        metadata["path"].astype(str).tolist(), resolution, workers, label
    )


def flatten_tokens(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context = np.concatenate([item[0] for item in tokens])
    target = np.concatenate([item[1] for item in tokens])
    lengths = np.asarray([len(item[0]) for item in tokens], dtype=np.int64)
    return context, target, lengths


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    components: int
    rank: int


class ConditionalDensityNet(nn.Module):
    def __init__(
        self,
        context_dim: int,
        target_dim: int,
        hidden_dim: int,
        spec: ModelSpec,
        sigma_minimum: float,
        tau_minimum: float,
        mixture_weight_floor: float,
        raw_scale_minimum: float,
        raw_scale_maximum: float,
    ) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.target_dim = target_dim
        self.spec = spec
        self.sigma_minimum = sigma_minimum
        self.tau_minimum = tau_minimum
        self.mixture_weight_floor = mixture_weight_floor
        self.raw_scale_minimum = raw_scale_minimum
        self.raw_scale_maximum = raw_scale_maximum
        self.trunk = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        d = target_dim
        if spec.family == "diag":
            output_dim = 2 * d
        elif spec.family == "full":
            output_dim = d + d * (d + 1) // 2
        elif spec.family == "factor":
            k, m = spec.components, spec.rank
            output_dim = k + k * d + k * d * m + k * m + k
        else:
            raise ValueError(f"Unknown density family: {spec.family}")
        self.head = nn.Linear(hidden_dim, output_dim)

    def _positive(self, raw: torch.Tensor, floor: float) -> torch.Tensor:
        raw = raw.clamp(self.raw_scale_minimum, self.raw_scale_maximum)
        return F.softplus(raw) + floor

    def _factor_parameters(self, output: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = len(output)
        k, d, m = self.spec.components, self.target_dim, self.spec.rank
        offset = 0
        logits = output[:, offset : offset + k]
        offset += k
        mean = output[:, offset : offset + k * d].reshape(batch, k, d)
        offset += k * d
        raw_u = output[:, offset : offset + k * d * m].reshape(batch * k, d, m)
        offset += k * d * m
        # Only the subspace is identifiable. For d<=5 and m<=3 this explicit
        # modified Gram-Schmidt is much faster than dispatching thousands of
        # tiny batched QR kernels while retaining a differentiable orthonormal
        # representation.
        basis = []
        for column in range(m):
            vector = raw_u[:, :, column]
            for previous in basis:
                projection = torch.sum(vector * previous, dim=-1, keepdim=True)
                vector = vector - projection * previous
            vector = vector / torch.linalg.vector_norm(
                vector, dim=-1, keepdim=True
            ).clamp_min(1e-6)
            basis.append(vector)
        u = torch.stack(basis, dim=-1)
        u = u.reshape(batch, k, d, m)
        raw_tau = output[:, offset : offset + k * m].reshape(batch, k, m)
        offset += k * m
        raw_sigma = output[:, offset : offset + k].reshape(batch, k)
        tau = self._positive(raw_tau, self.tau_minimum)
        sigma = self._positive(raw_sigma, self.sigma_minimum)
        if k == 1:
            weights = torch.ones_like(logits)
        else:
            floor = self.mixture_weight_floor
            weights = floor + (1.0 - k * floor) * torch.softmax(logits, dim=-1)
        return {"mean": mean, "u": u, "tau": tau, "sigma": sigma, "weights": weights}

    def distribution(self, context: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.head(self.trunk(context))
        d = self.target_dim
        if self.spec.family == "diag":
            return {
                "mean": output[:, :d],
                "scale": self._positive(output[:, d:], self.sigma_minimum),
            }
        if self.spec.family == "full":
            mean = output[:, :d]
            raw = output[:, d:]
            chol = output.new_zeros((len(output), d, d))
            lower = torch.tril_indices(d, d, device=output.device)
            chol[:, lower[0], lower[1]] = raw
            diagonal = torch.arange(d, device=output.device)
            chol[:, diagonal, diagonal] = self._positive(
                chol[:, diagonal, diagonal], self.sigma_minimum
            )
            return {"mean": mean, "chol": chol}
        return self._factor_parameters(output)

    def score(
        self, context: torch.Tensor, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        params = self.distribution(context)
        d = self.target_dim
        if self.spec.family == "diag":
            delta = target - params["mean"]
            scale = params["scale"]
            nll = 0.5 * torch.sum((delta / scale) ** 2 + 2.0 * torch.log(scale) + LOG_2PI, dim=-1)
            nan = torch.full_like(nll, float("nan"))
            return {"nll": nll, "perp": nan, "parallel": nan, "entropy": nan}
        if self.spec.family == "full":
            delta = (target - params["mean"]).unsqueeze(-1)
            solved = torch.linalg.solve_triangular(params["chol"], delta, upper=False).squeeze(-1)
            logdet = 2.0 * torch.log(
                torch.diagonal(params["chol"], dim1=-2, dim2=-1)
            ).sum(dim=-1)
            nll = 0.5 * (torch.sum(solved**2, dim=-1) + logdet + d * LOG_2PI)
            nan = torch.full_like(nll, float("nan"))
            return {"nll": nll, "perp": nan, "parallel": nan, "entropy": nan}

        mean, u = params["mean"], params["u"]
        tau, sigma, weights = params["tau"], params["sigma"], params["weights"]
        delta = target[:, None, :] - mean
        tangent = torch.einsum("bkdm,bkd->bkm", u, delta)
        tangent_sq = tangent**2
        delta_sq = torch.sum(delta**2, dim=-1)
        normal_sq = torch.clamp(delta_sq - torch.sum(tangent_sq, dim=-1), min=0.0)
        tangent_var = sigma[:, :, None] ** 2 + tau**2
        parallel_quad = torch.sum(tangent_sq / tangent_var, dim=-1)
        perp_quad = normal_sq / (sigma**2)
        logdet = torch.sum(torch.log(tangent_var), dim=-1) + (d - self.spec.rank) * torch.log(sigma**2)
        component_logp = -0.5 * (parallel_quad + perp_quad + logdet + d * LOG_2PI)
        log_joint = torch.log(weights) + component_logp
        log_density = torch.logsumexp(log_joint, dim=-1)
        responsibility = torch.softmax(log_joint, dim=-1)
        perp = torch.sum(responsibility * perp_quad, dim=-1) / max(d - self.spec.rank, 1)
        parallel = torch.sum(responsibility * parallel_quad, dim=-1) / self.spec.rank
        if self.spec.components == 1:
            entropy = torch.zeros_like(log_density)
        else:
            entropy = -torch.sum(
                responsibility * torch.log(responsibility.clamp_min(1e-12)), dim=-1
            ) / math.log(self.spec.components)
        eigengap = torch.sum(
            responsibility
            * torch.min(tangent_var / (sigma[:, :, None] ** 2), dim=-1).values,
            dim=-1,
        )
        return {
            "nll": -log_density,
            "perp": perp,
            "parallel": parallel,
            "entropy": entropy,
            "responsibility": responsibility,
            "eigengap": eigengap,
        }


def make_model(
    spec: ModelSpec, protocol: dict[str, object], device: torch.device
) -> ConditionalDensityNet:
    config = protocol["density_model"]
    return ConditionalDensityNet(
        context_dim=19,
        target_dim=5,
        hidden_dim=int(config["hidden_dimension"]),
        spec=spec,
        sigma_minimum=float(config["sigma_minimum"]),
        tau_minimum=float(config["tau_minimum"]),
        mixture_weight_floor=float(config["mixture_weight_floor"]),
        raw_scale_minimum=float(config["raw_scale_clip"][0]),
        raw_scale_maximum=float(config["raw_scale_clip"][1]),
    ).to(device)


def standardized_arrays(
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
    y = (target - transforms["target_center"][None, :]) / transforms["target_scale"][None, :]
    return x.astype(np.float32), y.astype(np.float32)


def score_arrays(
    model: ConditionalDensityNet,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 65536,
) -> dict[str, np.ndarray]:
    rows: dict[str, list[np.ndarray]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            yb = torch.from_numpy(y[start : start + batch_size]).to(device)
            values = model.score(xb, yb)
            for name, value in values.items():
                rows.setdefault(name, []).append(value.detach().cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def aggregate_images(
    patch_scores: dict[str, np.ndarray], lengths: np.ndarray
) -> pd.DataFrame:
    rows = []
    start = 0
    for length in lengths:
        stop = start + int(length)
        row: dict[str, float] = {}
        for name in ("nll", "perp", "parallel", "entropy", "eigengap"):
            if name not in patch_scores:
                continue
            values = patch_scores[name][start:stop]
            if np.all(np.isnan(values)):
                row[f"{name}_mean"] = float("nan")
                row[f"{name}_q90"] = float("nan")
            else:
                row[f"{name}_mean"] = float(np.nanmean(values))
                row[f"{name}_q90"] = float(np.nanquantile(values, 0.90))
        if "responsibility" in patch_scores:
            responsibility = patch_scores["responsibility"][start:stop]
            for k, mass in enumerate(np.mean(responsibility, axis=0)):
                row[f"component_{k}_mass"] = float(mass)
        rows.append(row)
        start = stop
    if start != len(patch_scores["nll"]):
        raise RuntimeError("Image lengths do not consume all patch scores")
    return pd.DataFrame(rows)


def evaluate_tokens(
    model: ConditionalDensityNet,
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    transforms: dict[str, np.ndarray],
    device: torch.device,
) -> pd.DataFrame:
    context, target, lengths = flatten_tokens(tokens)
    x, y = standardized_arrays(context, target, transforms)
    return aggregate_images(score_arrays(model, x, y, device), lengths)


def train_model(
    spec: ModelSpec,
    train_arrays: tuple[np.ndarray, np.ndarray],
    validation_arrays: tuple[np.ndarray, np.ndarray],
    protocol: dict[str, object],
    device: torch.device,
    seed: int,
) -> tuple[ConditionalDensityNet, list[dict[str, float]]]:
    seed_everything(seed)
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
    patience = int(config["early_stopping_patience"])
    best_nll = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history = []
    for epoch in range(int(config["maximum_epochs"])):
        model.train()
        permutation = torch.randperm(len(x_tensor), device=device)
        total, count = 0.0, 0
        for start in range(0, len(x_tensor), batch_size):
            index = permutation[start : start + batch_size]
            scores = model.score(x_tensor[index], y_tensor[index])
            loss = scores["nll"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for {spec.name}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        validation_nll = float(np.mean(score_arrays(model, x_val, y_val, device)["nll"]))
        history.append(
            {"epoch": epoch + 1, "train_nll": total / count, "validation_nll": validation_nll}
        )
        print(
            f"  {spec.name} epoch {epoch + 1:02d}/{config['maximum_epochs']}: "
            f"train={total / count:.5f} validation={validation_nll:.5f}",
            flush=True,
        )
        if validation_nll < best_nll - float(config["early_stopping_minimum_delta"]):
            best_nll = validation_nll
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"No valid checkpoint for {spec.name}")
    model.load_state_dict(best_state)
    return model, history


def fit_unconditional_gaussian(y: np.ndarray, ridge: float) -> dict[str, np.ndarray]:
    mean = np.mean(y, axis=0)
    covariance = np.cov(y, rowvar=False) + ridge * np.eye(y.shape[1])
    return {"mean": mean, "chol": np.linalg.cholesky(covariance)}


def unconditional_nll(y: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    delta = y - model["mean"][None, :]
    solved = np.linalg.solve(model["chol"], delta.T).T
    logdet = 2.0 * np.sum(np.log(np.diag(model["chol"])))
    return 0.5 * (np.sum(solved**2, axis=1) + logdet + y.shape[1] * LOG_2PI)


def aggregate_scalar(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    output, start = [], 0
    for length in lengths:
        stop = start + int(length)
        output.append(float(np.mean(values[start:stop])))
        start = stop
    return np.asarray(output)


def bootstrap_mean_ci(
    differences: np.ndarray, replicates: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(differences)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, n, size=n)
        draws[index] = np.mean(differences[sample])
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def calibrate_scores(
    calibration: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> dict[str, dict[str, float]]:
    parameters: dict[str, dict[str, float]] = {}
    for base in ("nll_mean", "perp_mean", "parallel_mean", "entropy_mean"):
        if base not in calibration or calibration[base].isna().all():
            continue
        center, scale = robust_fit(calibration[[base]].to_numpy())
        parameters[base] = {"center": float(center[0]), "scale": float(scale[0])}
        for frame in frames.values():
            z = (frame[base].to_numpy() - center[0]) / scale[0]
            frame[f"S_{base}_high"] = z
            frame[f"S_{base}_typicality"] = np.abs(z)
    return parameters


def source_worst_threshold(
    calibration: pd.DataFrame, score: str, q: float
) -> tuple[float, dict[str, float]]:
    thresholds = {
        str(source): higher_quantile(group[score].to_numpy(), q)
        for source, group in calibration.groupby("source")
    }
    return max(thresholds.values()), thresholds


def real_fpr(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, object]:
    decision = frame[score].to_numpy() > threshold
    return {
        "overall": float(np.mean(decision)),
        "by_source": {
            str(source): float(np.mean(group[score].to_numpy() > threshold))
            for source, group in frame.groupby("source")
        },
    }


def source_responsibility_r2(frame: pd.DataFrame) -> float:
    columns = [column for column in frame if column.startswith("component_") and column.endswith("_mass")]
    if len(columns) <= 1:
        return 0.0
    values = frame[columns].to_numpy()
    grand = np.mean(values, axis=0)
    total = np.sum((values - grand[None, :]) ** 2)
    between = 0.0
    for _, group in frame.groupby("source"):
        mean = np.mean(group[columns].to_numpy(), axis=0)
        between += len(group) * float(np.sum((mean - grand) ** 2))
    return float(between / max(total, 1e-12))


def binary_metrics(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy()
    decision = values > threshold
    real = label == 0
    fake = label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def bootstrap_auc_ci(frame: pd.DataFrame, score: str, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy()
    real = np.flatnonzero(label == 0)
    fake = np.flatnonzero(label == 1)
    aucs = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = np.concatenate(
            (rng.choice(real, len(real), replace=True), rng.choice(fake, len(fake), replace=True))
        )
        aucs[index] = roc_auc_score(label[sample], values[sample])
    low, high = np.quantile(aucs, [0.025, 0.975])
    return float(low), float(high)


def attach_metadata(metadata: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([metadata.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)


def main() -> None:
    args = parse_args()
    protocol = read_protocol(args.protocol)
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DMFA0 device: {device}", flush=True)

    data = protocol["data"]
    real = read_real_metadata(Path(str(data["real_metadata"])))
    fit_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    selection_meta = real.loc[real["role"].eq("threshold_calibration")].reset_index(drop=True)
    gate_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    resolution = int(protocol["preprocessing"]["resolution"])
    fit_tokens = extract_tokens(fit_meta, resolution, args.workers, "reference-fit real")
    selection_tokens = extract_tokens(selection_meta, resolution, args.workers, "selection real")
    gate_tokens = extract_tokens(gate_meta, resolution, args.workers, "independent-gate real")

    fit_context, fit_target, fit_lengths = flatten_tokens(fit_tokens)
    select_context, select_target, select_lengths = flatten_tokens(selection_tokens)
    gate_context, gate_target, gate_lengths = flatten_tokens(gate_tokens)
    context_center = np.mean(fit_context, axis=0)
    context_scale = np.maximum(np.std(fit_context, axis=0), 1e-6)
    target_center, target_scale = robust_fit(fit_target)
    transforms = {
        "context_center": context_center,
        "context_scale": context_scale,
        "target_center": target_center,
        "target_scale": target_scale,
    }
    x_fit, y_fit = standardized_arrays(fit_context, fit_target, transforms)
    x_select, y_select = standardized_arrays(select_context, select_target, transforms)
    x_gate, y_gate = standardized_arrays(gate_context, gate_target, transforms)
    np.savez(args.output / "transforms.npz", **transforms)

    specs = [ModelSpec(**item) for item in protocol["model_candidates"]]
    models: dict[str, ConditionalDensityNet] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    selection_rows = []
    selection_frames: dict[str, pd.DataFrame] = {}
    gate_frames: dict[str, pd.DataFrame] = {}
    for model_index, spec in enumerate(specs):
        print(f"Training frozen real-only candidate: {spec.name}", flush=True)
        model, history = train_model(
            spec,
            (x_fit, y_fit),
            (x_select, y_select),
            protocol,
            device,
            seed + 100 * (model_index + 1),
        )
        models[spec.name] = model
        histories[spec.name] = history
        torch.save(
            {"spec": spec.__dict__, "state_dict": model.state_dict()},
            args.output / f"{spec.name}.pt",
        )
        select_frame = attach_metadata(
            selection_meta,
            aggregate_images(score_arrays(model, x_select, y_select, device), select_lengths),
        )
        gate_frame = attach_metadata(
            gate_meta,
            aggregate_images(score_arrays(model, x_gate, y_gate, device), gate_lengths),
        )
        selection_frames[spec.name] = select_frame
        gate_frames[spec.name] = gate_frame
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        selection_rows.append(
            {
                "name": spec.name,
                "family": spec.family,
                "components": spec.components,
                "rank": spec.rank,
                "parameter_count": parameter_count,
                "selection_nll_mean": float(select_frame["nll_mean"].mean()),
                "selection_nll_se": float(select_frame["nll_mean"].std(ddof=1) / math.sqrt(len(select_frame))),
                "gate_nll_mean": float(gate_frame["nll_mean"].mean()),
            }
        )

    unconditional = fit_unconditional_gaussian(
        y_fit, float(protocol["density_model"]["unconditional_covariance_ridge"])
    )
    unconditional_select = aggregate_scalar(unconditional_nll(y_select, unconditional), select_lengths)
    unconditional_gate = aggregate_scalar(unconditional_nll(y_gate, unconditional), gate_lengths)

    comparison = pd.DataFrame(selection_rows)
    geometry = comparison.loc[comparison["family"].eq("factor")].copy()
    best_index = geometry["selection_nll_mean"].idxmin()
    best_mean = float(geometry.loc[best_index, "selection_nll_mean"])
    one_se_cutoff = best_mean + float(geometry.loc[best_index, "selection_nll_se"])
    selected_row = (
        geometry.loc[geometry["selection_nll_mean"] <= one_se_cutoff]
        .sort_values(["parameter_count", "selection_nll_mean"])
        .iloc[0]
    )
    selected_name = str(selected_row["name"])
    selected_spec = next(spec for spec in specs if spec.name == selected_name)
    diag_name = next(spec.name for spec in specs if spec.family == "diag")
    selected_gate = gate_frames[selected_name]["nll_mean"].to_numpy()
    diag_gate = gate_frames[diag_name]["nll_mean"].to_numpy()
    replicates = int(protocol["real_only_gate"]["bootstrap_replicates"])
    versus_diag_ci = bootstrap_mean_ci(selected_gate - diag_gate, replicates, seed + 801)
    versus_unconditional_ci = bootstrap_mean_ci(
        selected_gate - unconditional_gate, replicates, seed + 802
    )

    selected_calibration = selection_frames[selected_name].copy()
    selected_heldout = gate_frames[selected_name].copy()
    calibrations = calibrate_scores(
        selected_calibration,
        {"calibration": selected_calibration, "heldout": selected_heldout},
    )
    primary_score = str(protocol["score"]["primary"])
    threshold, source_thresholds = source_worst_threshold(
        selected_calibration,
        primary_score,
        float(protocol["score"]["real_quantile"]),
    )
    fpr = real_fpr(selected_heldout, primary_score, threshold)
    component_columns = [
        column for column in selected_heldout if column.startswith("component_") and column.endswith("_mass")
    ]
    component_mass = (
        selected_heldout[component_columns].mean().to_dict() if component_columns else {}
    )
    minimum_component_mass = min(component_mass.values()) if component_mass else 1.0
    source_r2 = source_responsibility_r2(selected_heldout)
    eigengap_median = float(selected_heldout["eigengap_mean"].median())
    gate_config = protocol["real_only_gate"]
    real_gate_passed = bool(
        versus_unconditional_ci[1] < 0.0
        and versus_diag_ci[1] < 0.0
        and eigengap_median >= float(gate_config["median_eigengap_at_least"])
        and minimum_component_mass >= float(gate_config["minimum_component_mass_at_least"])
        and source_r2 <= float(gate_config["source_responsibility_r2_at_most"])
        and fpr["overall"] <= float(gate_config["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values()) <= float(gate_config["heldout_each_source_fpr_at_most"])
    )
    real_only_metrics = {
        "protocol_sha256": sha256(args.protocol),
        "code_sha256": sha256(Path(__file__)),
        "device": str(device),
        "fake_images_read_before_gate": 0,
        "selected_geometry_model": selected_name,
        "selected_spec": selected_spec.__dict__,
        "one_standard_error_cutoff": one_se_cutoff,
        "candidate_comparison": comparison.to_dict(orient="records"),
        "unconditional_selection_nll_mean": float(np.mean(unconditional_select)),
        "unconditional_gate_nll_mean": float(np.mean(unconditional_gate)),
        "gate": {
            "passed": real_gate_passed,
            "selected_minus_diag_nll_mean": float(np.mean(selected_gate - diag_gate)),
            "selected_minus_diag_nll_ci95": list(versus_diag_ci),
            "selected_minus_unconditional_nll_mean": float(np.mean(selected_gate - unconditional_gate)),
            "selected_minus_unconditional_nll_ci95": list(versus_unconditional_ci),
            "median_eigengap": eigengap_median,
            "component_mass": component_mass,
            "minimum_component_mass": float(minimum_component_mass),
            "source_responsibility_r2": source_r2,
            "primary_score": primary_score,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "calibration": calibrations,
        "histories": histories,
    }
    with (args.output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_only_metrics, handle, indent=2, ensure_ascii=False)
    comparison.to_csv(args.output / "real_only_model_comparison.csv", index=False)
    selected_calibration.to_csv(args.output / "real_calibration_scores.csv", index=False)
    selected_heldout.to_csv(args.output / "real_heldout_scores.csv", index=False)
    print(json.dumps(real_only_metrics["gate"], indent=2), flush=True)
    if not real_gate_passed:
        (args.output / "report.md").write_text(
            "# DMFA0 result\n\n"
            "Real-only gate failed. Conditional manifold geometry was not established; "
            "no fake or Chameleon image was read.\n",
            encoding="utf-8",
        )
        print("DMFA0 stopped before every fake result: real-only gate failed", flush=True)
        return
    if args.real_only:
        print("DMFA0 real-only gate passed; stopped by --real-only", flush=True)
        return

    # The following paths are touched only after the frozen real-only gate passes.
    selected_model = models[selected_name]
    test_specs = {
        "genimage": read_test_metadata(
            Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
        ),
        "chameleon_block_a": read_test_metadata(
            Path(str(data["chameleon_block_a_metadata"])), "chameleon_a", "strict_zero_shot"
        ),
        "chameleon_block_b": read_test_metadata(
            Path(str(data["chameleon_block_b_metadata"])), "chameleon_b", "strict_zero_shot"
        ),
    }
    test_frames: dict[str, pd.DataFrame] = {}
    for name, metadata in test_specs.items():
        tokens = extract_tokens(metadata, resolution, args.workers, name)
        frame = attach_metadata(metadata, evaluate_tokens(selected_model, tokens, transforms, device))
        test_frames[name] = frame
    calibrate_scores(selected_calibration, test_frames)
    for name, frame in test_frames.items():
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)

    evaluation: dict[str, object] = {"selected_model": selected_name, "scores": {}}
    score_names = [
        column
        for column in test_frames["genimage"].columns
        if column.startswith("S_") and (column.endswith("_high") or column.endswith("_typicality"))
    ]
    for score in score_names:
        genimage = test_frames["genimage"]
        by_generator = {}
        for generator, fake in genimage.loc[genimage["label"].eq("fake")].groupby("generator"):
            real_part = genimage.loc[genimage["label"].eq("real")]
            pair = pd.concat([real_part, fake], ignore_index=True)
            by_generator[str(generator)] = float(
                roc_auc_score(pair["label"].eq("fake").astype(int), pair[score])
            )
        gen_metrics = binary_metrics(genimage, score, threshold if score == primary_score else float("nan"))
        gen_metrics["by_generator_auroc"] = by_generator
        gen_metrics["macro_auroc"] = float(np.mean(list(by_generator.values())))
        gen_metrics["minimum_generator_auroc"] = float(min(by_generator.values()))
        blocks = {}
        for block_name in ("chameleon_block_a", "chameleon_block_b"):
            block = test_frames[block_name]
            block_metrics = binary_metrics(
                block, score, threshold if score == primary_score else float("nan")
            )
            block_metrics["auroc_ci95"] = list(
                bootstrap_auc_ci(
                    block, score, int(protocol["evaluation"]["bootstrap_replicates"]), seed + len(score) + len(block_name)
                )
            )
            blocks[block_name] = block_metrics
        combined = pd.concat(
            [test_frames["chameleon_block_a"], test_frames["chameleon_block_b"]],
            ignore_index=True,
        )
        combined_metrics = binary_metrics(
            combined, score, threshold if score == primary_score else float("nan")
        )
        combined_metrics["auroc_ci95"] = list(
            bootstrap_auc_ci(
                combined, score, int(protocol["evaluation"]["bootstrap_replicates"]), seed + 900 + len(score)
            )
        )
        evaluation["scores"][score] = {
            "genimage": gen_metrics,
            "chameleon_blocks": blocks,
            "chameleon_combined": combined_metrics,
        }

    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, ensure_ascii=False)
    primary = evaluation["scores"][primary_score]
    report = (
        "# DMFA0 result\n\n"
        f"Selected by real-only evidence: `{selected_name}`.\n\n"
        f"Real-only gate: **PASS**. Heldout real FPR: {fpr['overall']:.4f}.\n\n"
        f"Primary `{primary_score}` GenImage Macro-AUROC: "
        f"**{primary['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Primary Chameleon combined AUROC: "
        f"**{primary['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
