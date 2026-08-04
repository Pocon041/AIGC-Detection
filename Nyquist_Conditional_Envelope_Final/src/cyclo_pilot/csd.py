from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pywt
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import HuberRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ORIENTATIONS = ("H", "V", "D")


@dataclass(frozen=True)
class CSDPatchConfig:
    resolution: int = 256
    wavelet: str = "sym4"
    levels: int = 3
    border: int = 32
    patch_size: int = 4
    context_size: int = 16
    stride: int = 4
    max_positions: int = 64
    norm: bool = True

    @property
    def dimension(self) -> int:
        return self.patch_size * self.patch_size

    @property
    def subband_count(self) -> int:
        return self.levels * len(ORIENTATIONS)

    def validate(self) -> None:
        if self.resolution % (2**self.levels):
            raise ValueError("SWT resolution must be divisible by 2**levels")
        if self.context_size < self.patch_size:
            raise ValueError("context_size must be at least patch_size")
        if (self.context_size - self.patch_size) % 2:
            raise ValueError("patch and context must have the same center")
        if self.border * 2 + self.context_size > self.resolution:
            raise ValueError("excluded border leaves no valid context")


@dataclass
class SampleBatch:
    contexts: np.ndarray
    targets: np.ndarray
    subbands: np.ndarray
    images: np.ndarray
    positions: np.ndarray
    image_paths: list[str]
    subband_names: tuple[str, ...]


class ConditionalPredictor(nn.Module):
    def __init__(
        self,
        subbands: int = 9,
        dimension: int = 16,
        embedding_dimension: int = 8,
        scale_bias: float = -3.0,
        s_min: float = 1e-4,
    ) -> None:
        super().__init__()
        self.s_min = float(s_min)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embedding = nn.Embedding(subbands, embedding_dimension)
        self.shared = nn.Sequential(
            nn.Linear(64 + embedding_dimension, 64),
            nn.GELU(),
        )
        self.mean_head = nn.Linear(64, dimension)
        self.scale_head = nn.Linear(64, dimension)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, scale_bias)

    def forward(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(context).flatten(1)
        encoded = torch.cat((encoded, self.embedding(subband)), dim=1)
        hidden = self.shared(encoded)
        mean = self.mean_head(hidden)
        scale = torch.nn.functional.softplus(self.scale_head(hidden))
        return mean, scale + self.s_min


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_luma_center_crop(path: Path, resolution: int = 256) -> np.ndarray:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if width < resolution or height < resolution:
            raise ValueError(
                f"{path} is {width}x{height}, below {resolution}x{resolution}"
            )
        left = (width - resolution) // 2
        top = (height - resolution) // 2
        image = image.crop((left, top, left + resolution, top + resolution))
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    return (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ).astype(np.float32, copy=False)


def valid_patch_origins(config: CSDPatchConfig) -> list[tuple[int, int]]:
    config.validate()
    offset = (config.context_size - config.patch_size) // 2
    first = config.border + offset
    last = (
        config.resolution
        - config.border
        - config.context_size
        + offset
    )
    ys = list(range(first, last + 1, config.stride))
    xs = list(range(first, last + 1, config.stride))
    origins = [(y, x) for y in ys for x in xs]
    if len(origins) <= config.max_positions:
        return origins
    axis_count = math.isqrt(config.max_positions)
    if axis_count * axis_count != config.max_positions:
        raise ValueError(
            "max_positions must be a perfect square for a Cartesian grid"
        )
    y_indices = np.linspace(
        0, len(ys) - 1, axis_count, dtype=np.int64
    )
    x_indices = np.linspace(
        0, len(xs) - 1, axis_count, dtype=np.int64
    )
    return [
        (ys[int(y_index)], xs[int(x_index)])
        for y_index in y_indices
        for x_index in x_indices
    ]


def swt_subbands(
    luma: np.ndarray,
    config: CSDPatchConfig,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    config.validate()
    if luma.shape != (config.resolution, config.resolution):
        raise ValueError(
            f"Expected {config.resolution}x{config.resolution}, got {luma.shape}"
        )
    coefficients = pywt.swt2(
        luma,
        wavelet=config.wavelet,
        level=config.levels,
        start_level=0,
        axes=(-2, -1),
        trim_approx=False,
        norm=config.norm,
    )
    # PyWavelets returns [(level J), ..., (level 1)].
    output: list[tuple[str, np.ndarray, np.ndarray]] = []
    for index, (approximation, details) in enumerate(coefficients):
        level = config.levels - index
        for orientation, detail in zip(ORIENTATIONS, details):
            output.append(
                (
                    f"j{level}_{orientation}",
                    np.asarray(approximation, dtype=np.float32),
                    np.asarray(detail, dtype=np.float32),
                )
            )
    return sorted(output, key=lambda item: item[0])


def extract_image_samples(
    luma: np.ndarray,
    config: CSDPatchConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
]:
    origins = valid_patch_origins(config)
    offset = (config.context_size - config.patch_size) // 2
    contexts: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    subband_ids: list[int] = []
    position_ids: list[tuple[int, int]] = []
    names: list[str] = []
    for subband, (name, approximation, detail) in enumerate(
        swt_subbands(luma, config)
    ):
        names.append(name)
        for y, x in origins:
            context_y = y - offset
            context_x = x - offset
            contexts.append(
                approximation[
                    context_y: context_y + config.context_size,
                    context_x: context_x + config.context_size,
                ][None, :, :]
            )
            targets.append(
                detail[
                    y: y + config.patch_size,
                    x: x + config.patch_size,
                ].reshape(-1)
            )
            subband_ids.append(subband)
            position_ids.append((y, x))
    return (
        np.asarray(contexts, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(subband_ids, dtype=np.int64),
        np.asarray(position_ids, dtype=np.int64),
        tuple(names),
    )


def build_sample_batch(
    paths: Iterable[Path],
    config: CSDPatchConfig,
) -> SampleBatch:
    context_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    subband_rows: list[np.ndarray] = []
    image_rows: list[np.ndarray] = []
    position_rows: list[np.ndarray] = []
    accepted_paths: list[str] = []
    names: tuple[str, ...] | None = None
    for path in paths:
        try:
            luma = load_luma_center_crop(path, config.resolution)
        except (OSError, ValueError):
            continue
        (
            contexts,
            targets,
            subbands,
            positions,
            current_names,
        ) = extract_image_samples(luma, config)
        if names is None:
            names = current_names
        elif names != current_names:
            raise RuntimeError("Inconsistent SWT subband ordering")
        image_index = len(accepted_paths)
        context_rows.append(contexts)
        target_rows.append(targets)
        subband_rows.append(subbands)
        position_rows.append(positions)
        image_rows.append(
            np.full(len(targets), image_index, dtype=np.int64)
        )
        accepted_paths.append(str(path))
    if not accepted_paths or names is None:
        raise ValueError("No eligible images were extracted")
    return SampleBatch(
        contexts=np.concatenate(context_rows),
        targets=np.concatenate(target_rows),
        subbands=np.concatenate(subband_rows),
        images=np.concatenate(image_rows),
        positions=np.concatenate(position_rows),
        image_paths=accepted_paths,
        subband_names=names,
    )


def predict_samples(
    model: ConditionalPredictor,
    samples: SampleBatch,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _predict(model, samples, device, batch_size)


def gaussian_nll(
    target: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    target32 = target.float()
    mean32 = mean.float()
    scale32 = scale.float()
    return 0.5 * (
        ((target32 - mean32) / scale32).square()
        + 2.0 * torch.log(scale32)
        + math.log(2.0 * math.pi)
    )


def fit_unconditional(
    samples: SampleBatch,
    subband_count: int,
    dimension: int,
    s_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros((subband_count, dimension), dtype=np.float64)
    scales = np.zeros((subband_count, dimension), dtype=np.float64)
    for subband in range(subband_count):
        values = samples.targets[samples.subbands == subband].astype(
            np.float64
        )
        means[subband] = np.mean(values, axis=0)
        scales[subband] = np.maximum(
            np.std(values, axis=0, ddof=1),
            s_min,
        )
    return means.astype(np.float32), scales.astype(np.float32)


def _predict(
    model: ConditionalPredictor,
    samples: SampleBatch,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = TensorDataset(
        torch.from_numpy(samples.contexts),
        torch.from_numpy(samples.subbands),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for context, subband in loader:
            mean, scale = model(
                context.to(device, non_blocking=True),
                subband.to(device, non_blocking=True),
            )
            means.append(mean.float().cpu().numpy())
            scales.append(scale.float().cpu().numpy())
    return np.concatenate(means), np.concatenate(scales)


def aggregate_by_image(
    values: np.ndarray,
    image_ids: np.ndarray,
    image_count: int,
) -> np.ndarray:
    if values.ndim > 1:
        values = np.mean(values, axis=tuple(range(1, values.ndim)))
    sums = np.bincount(image_ids, weights=values, minlength=image_count)
    counts = np.bincount(image_ids, minlength=image_count)
    return sums / np.maximum(counts, 1)


def paired_mean_bootstrap_interval(
    values: np.ndarray,
    replicates: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    estimates = np.mean(values[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, (tail, 1.0 - tail))
    return float(low), float(high)


def validation_metrics(
    samples: SampleBatch,
    conditional_mean: np.ndarray,
    conditional_scale: np.ndarray,
    unconditional_mean: np.ndarray,
    unconditional_scale: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    target = samples.targets.astype(np.float64)
    cond_mean = conditional_mean.astype(np.float64)
    cond_scale = conditional_scale.astype(np.float64)
    raw_mean = unconditional_mean[samples.subbands].astype(np.float64)
    raw_scale = unconditional_scale[samples.subbands].astype(np.float64)
    constant = math.log(2.0 * math.pi)
    cond_nll = 0.5 * (
        ((target - cond_mean) / cond_scale) ** 2
        + 2.0 * np.log(cond_scale)
        + constant
    )
    raw_nll = 0.5 * (
        ((target - raw_mean) / raw_scale) ** 2
        + 2.0 * np.log(raw_scale)
        + constant
    )
    cond_mse = (target - cond_mean) ** 2
    raw_mse = (target - raw_mean) ** 2
    image_count = len(samples.image_paths)
    cond_image = aggregate_by_image(cond_nll, samples.images, image_count)
    raw_image = aggregate_by_image(raw_nll, samples.images, image_count)
    cond_mse_image = aggregate_by_image(
        cond_mse, samples.images, image_count
    )
    raw_mse_image = aggregate_by_image(
        raw_mse, samples.images, image_count
    )
    nll_delta = cond_image - raw_image
    mse_gain = raw_mse_image - cond_mse_image
    residual = (target - cond_mean) / cond_scale
    subband_rows: dict[str, dict[str, float]] = {}
    for subband, name in enumerate(samples.subband_names):
        mask = samples.subbands == subband
        sub_residual = residual[mask]
        sub_cond_nll = cond_nll[mask]
        sub_raw_nll = raw_nll[mask]
        subband_rows[name] = {
            "mean_residual": float(np.mean(sub_residual)),
            "mean_squared_residual": float(np.mean(sub_residual**2)),
            "coverage_abs_le_1": float(np.mean(np.abs(sub_residual) <= 1.0)),
            "coverage_abs_le_2": float(np.mean(np.abs(sub_residual) <= 2.0)),
            "mean_nll_delta": float(
                np.mean(sub_cond_nll - sub_raw_nll)
            ),
        }
    nll_ci = paired_mean_bootstrap_interval(
        nll_delta, bootstrap_replicates, seed
    )
    mse_ci = paired_mean_bootstrap_interval(
        mse_gain, bootstrap_replicates, seed + 1
    )
    return {
        "validation_image_count": image_count,
        "conditional_mean_nll": float(np.mean(cond_image)),
        "unconditional_mean_nll": float(np.mean(raw_image)),
        "mean_nll_delta_conditional_minus_unconditional": float(
            np.mean(nll_delta)
        ),
        "mean_nll_delta_ci95": list(nll_ci),
        "mean_mse_gain_unconditional_minus_conditional": float(
            np.mean(mse_gain)
        ),
        "mean_mse_gain_ci95": list(mse_ci),
        "residual": {
            "mean": float(np.mean(residual)),
            "mean_squared": float(np.mean(residual**2)),
            "coverage_abs_le_1": float(np.mean(np.abs(residual) <= 1.0)),
            "coverage_abs_le_2": float(np.mean(np.abs(residual) <= 2.0)),
        },
        "subbands": subband_rows,
        "per_image": {
            "path": samples.image_paths,
            "conditional_nll": cond_image.tolist(),
            "unconditional_nll": raw_image.tolist(),
            "nll_delta": nll_delta.tolist(),
            "conditional_mse": cond_mse_image.tolist(),
            "unconditional_mse": raw_mse_image.tolist(),
            "mse_gain": mse_gain.tolist(),
        },
        "gate": {
            "nll_upper_ci_below_zero": nll_ci[1] < 0.0,
            "mean_mse_gain_above_zero": float(np.mean(mse_gain)) > 0.0,
            "passed": (
                nll_ci[1] < 0.0
                and float(np.mean(mse_gain)) > 0.0
            ),
        },
    }


def train_predictor(
    train: SampleBatch,
    validation: SampleBatch,
    model: ConditionalPredictor,
    device: torch.device,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    unconditional_mean: np.ndarray,
    unconditional_scale: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[ConditionalPredictor, list[dict[str, float]], dict[str, object]]:
    dataset = TensorDataset(
        torch.from_numpy(train.contexts),
        torch.from_numpy(train.subbands),
        torch.from_numpy(train.targets),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    model.to(device)
    best_state = copy.deepcopy(model.state_dict())
    best_validation = math.inf
    bad_epochs = 0
    history: list[dict[str, float]] = []
    best_metrics: dict[str, object] | None = None
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for context, subband, target in loader:
            context = context.to(device, non_blocking=True)
            subband = subband.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            mean, scale = model(context, subband)
            loss = gaussian_nll(target, mean, scale).mean()
            loss.backward()
            optimizer.step()
            count = len(target)
            total_loss += float(loss.detach().cpu()) * count
            total_items += count
        conditional_mean, conditional_scale = _predict(
            model, validation, device, batch_size
        )
        metrics = validation_metrics(
            validation,
            conditional_mean,
            conditional_scale,
            unconditional_mean,
            unconditional_scale,
            bootstrap_replicates,
            seed + epoch * 100,
        )
        validation_nll = float(metrics["conditional_mean_nll"])
        history.append(
            {
                "epoch": float(epoch),
                "train_sample_mean_nll": total_loss / total_items,
                "validation_image_mean_nll": validation_nll,
                "validation_nll_delta": float(
                    metrics[
                        "mean_nll_delta_conditional_minus_unconditional"
                    ]
                ),
                "validation_mse_gain": float(
                    metrics[
                        "mean_mse_gain_unconditional_minus_conditional"
                    ]
                ),
            }
        )
        if validation_nll < best_validation - 1e-8:
            best_validation = validation_nll
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = metrics
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    if best_metrics is None:
        raise RuntimeError("Predictor training did not produce validation metrics")
    conditional_mean, conditional_scale = _predict(
        model, validation, device, batch_size
    )
    final_metrics = validation_metrics(
        validation,
        conditional_mean,
        conditional_scale,
        unconditional_mean,
        unconditional_scale,
        bootstrap_replicates,
        seed + 9999,
    )
    return model, history, final_metrics


def trace_preserving_geometry(
    covariance: np.ndarray,
    rho: float = 0.1,
    m_floor: float = 1e-8,
) -> tuple[float, float | None, np.ndarray]:
    covariance64 = np.asarray(covariance, dtype=np.float64)
    dimension = covariance64.shape[0]
    if covariance64.shape != (dimension, dimension):
        raise ValueError("covariance must be square")
    covariance64 = 0.5 * (covariance64 + covariance64.T)
    m = float(np.trace(covariance64) / dimension)
    shrunk = (1.0 - rho) * covariance64 + rho * m * np.eye(dimension)
    if m < m_floor:
        return m, None, shrunk
    shape = shrunk / m
    eigenvalues = np.linalg.eigvalsh(shape)
    if np.any(eigenvalues <= 0):
        raise FloatingPointError("Trace-preserving covariance is not positive")
    score = -float(np.sum(np.log(eigenvalues)) / dimension)
    return m, score, shrunk


def standardized_residuals(
    samples: SampleBatch,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    if mean.shape == samples.targets.shape:
        selected_mean = mean
        selected_scale = scale
    else:
        selected_mean = mean[samples.subbands]
        selected_scale = scale[samples.subbands]
    return (
        (samples.targets.astype(np.float64) - selected_mean.astype(np.float64))
        / selected_scale.astype(np.float64)
    )


def fit_whitening_matrices(
    residuals: np.ndarray,
    subbands: np.ndarray,
    subband_count: int,
    ridge: float,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    dimension = residuals.shape[1]
    matrices = np.zeros(
        (subband_count, dimension, dimension), dtype=np.float64
    )
    audit: list[dict[str, float]] = []
    for subband in range(subband_count):
        values = residuals[subbands == subband]
        covariance = np.cov(values, rowvar=False, ddof=1)
        regularized = covariance + ridge * np.eye(dimension)
        eigenvalues, eigenvectors = np.linalg.eigh(regularized)
        if np.any(eigenvalues <= 0):
            raise FloatingPointError("Whitening covariance is not positive")
        inverse_root = (
            eigenvectors
            @ np.diag(eigenvalues ** -0.5)
            @ eigenvectors.T
        )
        matrices[subband] = inverse_root
        audit.append(
            {
                "subband": float(subband),
                "sample_count": float(len(values)),
                "residual_mean_norm": float(
                    np.linalg.norm(np.mean(values, axis=0))
                ),
                "covariance_min_eigenvalue": float(np.min(eigenvalues)),
                "covariance_max_eigenvalue": float(np.max(eigenvalues)),
                "regularized_condition_number": float(
                    np.max(eigenvalues) / np.min(eigenvalues)
                ),
            }
        )
    return matrices, audit


def apply_whitening(
    residuals: np.ndarray,
    subbands: np.ndarray,
    matrices: np.ndarray,
) -> np.ndarray:
    output = np.empty_like(residuals, dtype=np.float64)
    for subband in range(len(matrices)):
        mask = subbands == subband
        output[mask] = residuals[mask] @ matrices[subband].T
    return output


def image_geometry_rows(
    whitened: np.ndarray,
    samples: SampleBatch,
    rho: float,
    m_floor: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    dimension = whitened.shape[1]
    for image_index, path in enumerate(samples.image_paths):
        for subband, name in enumerate(samples.subband_names):
            mask = (
                (samples.images == image_index)
                & (samples.subbands == subband)
            )
            values = whitened[mask]
            if len(values) <= dimension:
                raise ValueError(
                    f"Need more than d={dimension} positions, got {len(values)}"
                )
            mean = np.mean(values, axis=0)
            centered = values - mean
            covariance = centered.T @ centered / (len(values) - 1)
            m, shape, _ = trace_preserving_geometry(
                covariance, rho=rho, m_floor=m_floor
            )
            rows.append(
                {
                    "image": image_index,
                    "path": path,
                    "subband": name,
                    "subband_index": subband,
                    "position_count": len(values),
                    "bias": float(np.dot(mean, mean) / dimension),
                    "scale": float(math.log(m + m_floor)),
                    "shape": float(shape) if shape is not None else np.nan,
                    "m": m,
                    "shape_valid": shape is not None,
                }
            )
    return rows


def robust_center_scale(
    values: np.ndarray,
    mad_floor: float,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    return center, max(1.4826 * mad, mad_floor)


def fit_geometry_reference(
    rows: list[dict[str, object]],
    subband_names: tuple[str, ...],
    mad_floor: float,
    huber_epsilon: float,
    huber_alpha: float,
    huber_max_iter: int,
) -> dict[str, dict[str, object]]:
    reference: dict[str, dict[str, object]] = {}
    for name in subband_names:
        selected = [row for row in rows if row["subband"] == name]
        bias = np.asarray([row["bias"] for row in selected], dtype=np.float64)
        scale = np.asarray(
            [row["scale"] for row in selected], dtype=np.float64
        )
        valid = np.asarray(
            [bool(row["shape_valid"]) for row in selected], dtype=bool
        )
        shape = np.asarray(
            [row["shape"] for row in selected], dtype=np.float64
        )
        if np.sum(valid) < 8:
            raise ValueError(f"Too few valid shape rows for {name}")
        model = HuberRegressor(
            epsilon=huber_epsilon,
            alpha=huber_alpha,
            max_iter=huber_max_iter,
            fit_intercept=True,
        )
        features = np.column_stack((bias[valid], scale[valid]))
        model.fit(features, shape[valid])
        residual = shape[valid] - model.predict(features)
        bias_center, bias_scale = robust_center_scale(bias, mad_floor)
        scale_center, scale_scale = robust_center_scale(scale, mad_floor)
        shape_center, shape_scale = robust_center_scale(residual, mad_floor)
        reference[name] = {
            "bias_center": bias_center,
            "bias_scale": bias_scale,
            "scale_center": scale_center,
            "scale_scale": scale_scale,
            "shape_intercept": float(model.intercept_),
            "shape_coefficients": [
                float(value) for value in model.coef_
            ],
            "shape_residual_center": shape_center,
            "shape_residual_scale": shape_scale,
            "valid_shape_count": int(np.sum(valid)),
        }
    return reference


def score_geometry_rows(
    rows: list[dict[str, object]],
    image_paths: list[str],
    subband_names: tuple[str, ...],
    reference: dict[str, dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    detailed: list[dict[str, object]] = []
    by_image: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        name = str(row["subband"])
        parameters = reference[name]
        bias = float(row["bias"])
        scale = float(row["scale"])
        u_bias = (
            (bias - float(parameters["bias_center"]))
            / float(parameters["bias_scale"])
        )
        u_scale = (
            (scale - float(parameters["scale_center"]))
            / float(parameters["scale_scale"])
        )
        if bool(row["shape_valid"]):
            coefficients = parameters["shape_coefficients"]
            prediction = (
                float(parameters["shape_intercept"])
                + float(coefficients[0]) * bias
                + float(coefficients[1]) * scale
            )
            shape_residual = float(row["shape"]) - prediction
            u_shape = (
                shape_residual
                - float(parameters["shape_residual_center"])
            ) / float(parameters["shape_residual_scale"])
        else:
            shape_residual = np.nan
            u_shape = 0.0
        scored = {
            **row,
            "u_bias": u_bias,
            "u_scale": u_scale,
            "shape_residual": shape_residual,
            "u_shape": u_shape,
        }
        detailed.append(scored)
        by_image.setdefault(int(row["image"]), []).append(scored)
    image_scores: list[dict[str, object]] = []
    expected = set(subband_names)
    for image_index in sorted(by_image):
        selected = by_image[image_index]
        observed = {str(row["subband"]) for row in selected}
        if observed != expected:
            raise RuntimeError("Image does not contain all frozen subbands")
        b_score = float(np.mean([float(row["u_bias"]) ** 2 for row in selected]))
        e_score = float(
            np.mean([float(row["u_scale"]) ** 2 for row in selected])
        )
        q_score = float(
            np.mean([float(row["u_shape"]) ** 2 for row in selected])
        )
        invalid = float(
            np.mean([not bool(row["shape_valid"]) for row in selected])
        )
        image_scores.append(
            {
                "image": image_index,
                "path": image_paths[image_index],
                "B": b_score,
                "E": e_score,
                "Q": q_score,
                "T_BE": b_score + e_score,
                "T_BEQ": b_score + e_score + q_score,
                "invalid_shape_rate": invalid,
            }
        )
    return detailed, image_scores


def invalid_shape_audit(
    white_rows: list[dict[str, object]],
    calibration_rows: list[dict[str, object]],
    subband_names: tuple[str, ...],
    per_subband_limit: float,
    overall_limit: float,
) -> dict[str, object]:
    combined = white_rows + calibration_rows
    rates: dict[str, float] = {}
    for name in subband_names:
        selected = [row for row in combined if row["subband"] == name]
        rates[name] = float(
            np.mean([not bool(row["shape_valid"]) for row in selected])
        )
    overall = float(
        np.mean([not bool(row["shape_valid"]) for row in combined])
    )
    failed_subbands = [
        name for name, rate in rates.items() if rate > per_subband_limit
    ]
    return {
        "per_subband": rates,
        "overall": overall,
        "per_subband_limit": per_subband_limit,
        "overall_limit": overall_limit,
        "failed_subbands": failed_subbands,
        "passed": not failed_subbands and overall <= overall_limit,
    }


def circular_block_bootstrap_audit(
    whitened: np.ndarray,
    samples: SampleBatch,
    rho: float,
    m_floor: float,
    block_sizes: Iterable[int],
    replicates: int,
    audit_images: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    grid_side = math.isqrt(
        int(np.sum((samples.images == 0) & (samples.subbands == 0)))
    )
    if grid_side * grid_side != 64:
        raise ValueError("Frozen spatial audit requires an 8x8 patch grid")
    for image_index in range(min(audit_images, len(samples.image_paths))):
        for subband, name in enumerate(samples.subband_names):
            mask = (
                (samples.images == image_index)
                & (samples.subbands == subband)
            )
            values = whitened[mask]
            positions = samples.positions[mask]
            order = np.lexsort((positions[:, 1], positions[:, 0]))
            grid = values[order].reshape(grid_side, grid_side, -1)
            centered = values - np.mean(values, axis=0)
            covariance = centered.T @ centered / (len(values) - 1)
            _, full_shape, _ = trace_preserving_geometry(
                covariance, rho=rho, m_floor=m_floor
            )
            for block_size in block_sizes:
                if block_size <= 0 or block_size > grid_side:
                    raise ValueError("Invalid spatial block size")
                block_area = block_size * block_size
                blocks_needed = math.ceil(64 / block_area)
                scores: list[float] = []
                for _ in range(replicates):
                    sampled: list[np.ndarray] = []
                    for _ in range(blocks_needed):
                        y0 = int(rng.integers(0, grid_side))
                        x0 = int(rng.integers(0, grid_side))
                        ys = (y0 + np.arange(block_size)) % grid_side
                        xs = (x0 + np.arange(block_size)) % grid_side
                        sampled.append(
                            grid[np.ix_(ys, xs)].reshape(-1, grid.shape[-1])
                        )
                    bootstrap_values = np.concatenate(sampled)[:64]
                    bootstrap_centered = (
                        bootstrap_values
                        - np.mean(bootstrap_values, axis=0)
                    )
                    bootstrap_covariance = (
                        bootstrap_centered.T @ bootstrap_centered
                        / (len(bootstrap_values) - 1)
                    )
                    _, shape, _ = trace_preserving_geometry(
                        bootstrap_covariance,
                        rho=rho,
                        m_floor=m_floor,
                    )
                    if shape is not None:
                        scores.append(shape)
                if not scores:
                    low = high = np.nan
                    median = np.nan
                else:
                    low, median, high = np.quantile(
                        scores, (0.025, 0.5, 0.975)
                    )
                rows.append(
                    {
                        "image": image_index,
                        "path": samples.image_paths[image_index],
                        "subband": name,
                        "block_size": block_size,
                        "replicates": replicates,
                        "full_shape": full_shape,
                        "bootstrap_median": float(median),
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "ci_width": float(high - low),
                        "median_minus_full": (
                            float(median - full_shape)
                            if full_shape is not None
                            else np.nan
                        ),
                    }
                )
    return rows


def protocol_from_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))
