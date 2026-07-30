from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cyclo_pilot.csd import (
    SampleBatch,
    aggregate_by_image,
    paired_mean_bootstrap_interval,
    validation_metrics,
)


@dataclass(frozen=True)
class MeanV2Config:
    channels: int = 48
    residual_blocks: int = 6
    embedding_dimension: int = 16
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 20
    patience: int = 4


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
        )
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(values + self.body(values))


class SpatialMeanPredictor(nn.Module):
    """Spatially aligned conditional-mean predictor for SWT coefficients.

    The model predicts a standardized residual relative to the unconditional
    per-subband mean. It preserves the 16x16 context grid throughout the
    backbone and center-crops the aligned 4x4 target region. There is no global
    pooling.
    """

    def __init__(
        self,
        context_mean: np.ndarray,
        context_scale: np.ndarray,
        target_mean: np.ndarray,
        target_scale: np.ndarray,
        context_size: int = 16,
        patch_size: int = 4,
        channels: int = 48,
        residual_blocks: int = 6,
        embedding_dimension: int = 16,
    ) -> None:
        super().__init__()
        if (context_size - patch_size) % 2:
            raise ValueError("context_size and patch_size must share a center")
        subbands, dimension = target_mean.shape
        if dimension != patch_size * patch_size:
            raise ValueError("target statistics do not match patch_size")
        if context_mean.shape != (subbands,):
            raise ValueError("context_mean must have one value per subband")
        if context_scale.shape != (subbands,):
            raise ValueError("context_scale must have one value per subband")
        if target_scale.shape != target_mean.shape:
            raise ValueError("target mean and scale shapes differ")

        self.context_size = int(context_size)
        self.patch_size = int(patch_size)
        self.crop_start = (context_size - patch_size) // 2
        self.channels = int(channels)
        self.residual_blocks = int(residual_blocks)
        self.embedding_dimension = int(embedding_dimension)

        self.register_buffer(
            "context_mean",
            torch.as_tensor(context_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "context_scale",
            torch.as_tensor(context_scale, dtype=torch.float32),
        )
        self.register_buffer(
            "target_mean",
            torch.as_tensor(target_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "target_scale",
            torch.as_tensor(target_scale, dtype=torch.float32),
        )

        self.embedding = nn.Embedding(subbands, embedding_dimension)
        self.stem = nn.Sequential(
            nn.Conv2d(
                1 + embedding_dimension,
                channels,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
        )
        dilation_cycle = (1, 2, 3, 1, 2, 1)
        self.backbone = nn.Sequential(
            *[
                ResidualBlock(
                    channels,
                    dilation_cycle[index % len(dilation_cycle)],
                )
                for index in range(residual_blocks)
            ]
        )
        self.mean_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, 1, kernel_size=1),
        )
        # Start exactly at the unconditional baseline. Learning must earn every
        # non-zero conditional residual.
        final = self.mean_head[-1]
        assert isinstance(final, nn.Conv2d)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def spatial_features(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        context_mean = self.context_mean[subband, None, None, None]
        context_scale = self.context_scale[subband, None, None, None]
        normalized = (context - context_mean) / context_scale
        embedding = self.embedding(subband)[:, :, None, None].expand(
            -1,
            -1,
            normalized.shape[-2],
            normalized.shape[-1],
        )
        features = self.stem(torch.cat((normalized, embedding), dim=1))
        return self.backbone(features)

    def forward(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        return self.mean_from_features(
            self.spatial_features(context, subband), subband
        )

    def mean_from_features(
        self,
        features: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        standardized_residual = self.mean_head(features)
        start = self.crop_start
        stop = start + self.patch_size
        standardized_residual = standardized_residual[
            :, 0, start:stop, start:stop
        ].flatten(1)
        return (
            self.target_mean[subband]
            + self.target_scale[subband] * standardized_residual
        )


class FrozenMeanScalePredictor(nn.Module):
    """A scale head trained without modifying the established mean model."""

    def __init__(
        self,
        mean_model: SpatialMeanPredictor,
        s_min: float = 1e-4,
    ) -> None:
        super().__init__()
        self.mean_model = mean_model
        self.s_min = float(s_min)
        for parameter in self.mean_model.parameters():
            parameter.requires_grad_(False)
        channels = mean_model.channels
        self.scale_head = nn.Sequential(
            nn.Conv2d(channels, max(channels // 2, 4), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(max(channels // 2, 4), 1, 1),
        )
        final = self.scale_head[-1]
        assert isinstance(final, nn.Conv2d)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def train(self, mode: bool = True) -> FrozenMeanScalePredictor:
        super().train(mode)
        self.mean_model.eval()
        return self

    def forward(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            features = self.mean_model.spatial_features(context, subband)
            mean = self.mean_model.mean_from_features(features, subband)
        log_ratio = self.scale_head(features)
        start = self.mean_model.crop_start
        stop = start + self.mean_model.patch_size
        log_ratio = log_ratio[:, 0, start:stop, start:stop].flatten(1)
        base = self.mean_model.target_scale[subband]
        scale = self.s_min + (base - self.s_min) * torch.exp(
            torch.clamp(log_ratio, min=-5.0, max=5.0)
        )
        return mean, scale


def fit_context_normalization(
    samples: SampleBatch,
    subband_count: int,
    floor: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(subband_count, dtype=np.float64)
    scales = np.zeros(subband_count, dtype=np.float64)
    for subband in range(subband_count):
        values = samples.contexts[samples.subbands == subband].astype(
            np.float64
        )
        means[subband] = np.mean(values)
        scales[subband] = max(float(np.std(values, ddof=1)), floor)
    return means.astype(np.float32), scales.astype(np.float32)


def predict_mean(
    model: SpatialMeanPredictor,
    samples: SampleBatch,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    dataset = TensorDataset(
        torch.from_numpy(samples.contexts),
        torch.from_numpy(samples.subbands),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    output: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for context, subband in loader:
            mean = model(
                context.to(device, non_blocking=True),
                subband.to(device, non_blocking=True),
            )
            output.append(mean.float().cpu().numpy())
    return np.concatenate(output)


def predict_mean_scale(
    model: FrozenMeanScalePredictor,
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


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if np.std(left) <= 1e-15 or np.std(right) <= 1e-15:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def mean_validation_metrics(
    samples: SampleBatch,
    conditional_mean: np.ndarray,
    unconditional_mean: np.ndarray,
    unconditional_scale: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    target = samples.targets.astype(np.float64)
    conditional = conditional_mean.astype(np.float64)
    raw = unconditional_mean[samples.subbands].astype(np.float64)
    scale = unconditional_scale[samples.subbands].astype(np.float64)
    conditional_error = (target - conditional) ** 2
    raw_error = (target - raw) ** 2
    normalized_error = ((target - conditional) / scale) ** 2
    image_count = len(samples.image_paths)
    conditional_image = aggregate_by_image(
        conditional_error, samples.images, image_count
    )
    raw_image = aggregate_by_image(raw_error, samples.images, image_count)
    normalized_image = aggregate_by_image(
        normalized_error, samples.images, image_count
    )
    gain = raw_image - conditional_image
    gain_ci = paired_mean_bootstrap_interval(
        gain, bootstrap_replicates, seed
    )
    raw_mse = float(np.mean(raw_image))
    conditional_mse = float(np.mean(conditional_image))

    target_component = target - raw
    predicted_component = conditional - raw
    target_rms = float(np.sqrt(np.mean(target_component**2)))
    predicted_rms = float(np.sqrt(np.mean(predicted_component**2)))
    subband_rows: dict[str, dict[str, float]] = {}
    for subband, name in enumerate(samples.subband_names):
        mask = samples.subbands == subband
        target_sub = target[mask]
        conditional_sub = conditional[mask]
        raw_sub = raw[mask]
        raw_sub_mse = float(np.mean((target_sub - raw_sub) ** 2))
        cond_sub_mse = float(np.mean((target_sub - conditional_sub) ** 2))
        target_sub_component = target_sub - raw_sub
        pred_sub_component = conditional_sub - raw_sub
        subband_rows[name] = {
            "unconditional_mse": raw_sub_mse,
            "conditional_mse": cond_sub_mse,
            "relative_mse_gain": (
                1.0 - cond_sub_mse / raw_sub_mse
                if raw_sub_mse > 0.0
                else 0.0
            ),
            "component_correlation": _safe_correlation(
                target_sub_component, pred_sub_component
            ),
            "predicted_to_target_component_rms": (
                float(np.sqrt(np.mean(pred_sub_component**2)))
                / max(
                    float(np.sqrt(np.mean(target_sub_component**2))),
                    1e-15,
                )
            ),
        }
    return {
        "validation_image_count": image_count,
        "unconditional_mse": raw_mse,
        "conditional_mse": conditional_mse,
        "absolute_mse_gain": raw_mse - conditional_mse,
        "relative_mse_gain": (
            1.0 - conditional_mse / raw_mse if raw_mse > 0.0 else 0.0
        ),
        "mse_gain_ci95": list(gain_ci),
        "normalized_mse": float(np.mean(normalized_image)),
        "component_correlation": _safe_correlation(
            target_component, predicted_component
        ),
        "predicted_to_target_component_rms": (
            predicted_rms / max(target_rms, 1e-15)
        ),
        "subbands": subband_rows,
        "per_image": {
            "path": samples.image_paths,
            "conditional_mse": conditional_image.tolist(),
            "unconditional_mse": raw_image.tolist(),
            "mse_gain": gain.tolist(),
            "normalized_mse": normalized_image.tolist(),
        },
        "gate": {
            "mean_mse_gain_above_zero": raw_mse - conditional_mse > 0.0,
            "mse_gain_lower_ci_above_zero": gain_ci[0] > 0.0,
        },
    }


def train_spatial_mean(
    train: SampleBatch,
    validation: SampleBatch,
    model: SpatialMeanPredictor,
    device: torch.device,
    config: MeanV2Config,
    unconditional_mean: np.ndarray,
    unconditional_scale: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[
    SpatialMeanPredictor,
    list[dict[str, float]],
    dict[str, object],
]:
    dataset = TensorDataset(
        torch.from_numpy(train.contexts),
        torch.from_numpy(train.subbands),
        torch.from_numpy(train.targets),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    model.to(device)
    best_state = copy.deepcopy(model.state_dict())
    best_validation = math.inf
    bad_epochs = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for context, subband, target in loader:
            context = context.to(device, non_blocking=True)
            subband = subband.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            mean = model(context, subband)
            target_scale = model.target_scale[subband]
            loss = ((target - mean) / target_scale).square().mean()
            loss.backward()
            optimizer.step()
            count = len(target)
            total_loss += float(loss.detach().cpu()) * count
            total_items += count

        validation_mean = predict_mean(
            model, validation, device, config.batch_size
        )
        quick = mean_validation_metrics(
            validation,
            validation_mean,
            unconditional_mean,
            unconditional_scale,
            bootstrap_replicates=200,
            seed=seed + epoch * 100,
        )
        validation_loss = float(quick["normalized_mse"])
        history.append(
            {
                "epoch": float(epoch),
                "train_normalized_mse": total_loss / total_items,
                "validation_normalized_mse": validation_loss,
                "validation_relative_mse_gain": float(
                    quick["relative_mse_gain"]
                ),
                "validation_component_correlation": float(
                    quick["component_correlation"]
                ),
                "validation_predicted_to_target_component_rms": float(
                    quick["predicted_to_target_component_rms"]
                ),
            }
        )
        print(
            (
                f"epoch={epoch} "
                f"train_nmse={history[-1]['train_normalized_mse']:.6f} "
                f"val_nmse={validation_loss:.6f} "
                f"val_r2={history[-1]['validation_relative_mse_gain']:.4%} "
                f"corr={history[-1]['validation_component_correlation']:.4f} "
                f"rms_ratio="
                f"{history[-1]['validation_predicted_to_target_component_rms']:.4f}"
            ),
            flush=True,
        )
        if validation_loss < best_validation - 1e-7:
            best_validation = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    model.load_state_dict(best_state)
    conditional_mean = predict_mean(
        model, validation, device, config.batch_size
    )
    final_metrics = mean_validation_metrics(
        validation,
        conditional_mean,
        unconditional_mean,
        unconditional_scale,
        bootstrap_replicates,
        seed + 9999,
    )
    return model, history, final_metrics


def train_frozen_mean_scale(
    train: SampleBatch,
    validation: SampleBatch,
    model: FrozenMeanScalePredictor,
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
) -> tuple[
    FrozenMeanScalePredictor,
    list[dict[str, float]],
    dict[str, object],
]:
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
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.scale_head.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    model.to(device)
    best_state = copy.deepcopy(model.scale_head.state_dict())
    best_validation = math.inf
    bad_epochs = 0
    history: list[dict[str, float]] = []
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
            loss = 0.5 * (
                ((target.float() - mean.float()) / scale.float()).square()
                + 2.0 * torch.log(scale.float())
                + math.log(2.0 * math.pi)
            )
            loss = loss.mean()
            loss.backward()
            optimizer.step()
            count = len(target)
            total_loss += float(loss.detach().cpu()) * count
            total_items += count

        conditional_mean, conditional_scale = predict_mean_scale(
            model, validation, device, batch_size
        )
        quick = validation_metrics(
            validation,
            conditional_mean,
            conditional_scale,
            unconditional_mean,
            unconditional_scale,
            bootstrap_replicates=200,
            seed=seed + epoch * 100,
        )
        validation_nll = float(quick["conditional_mean_nll"])
        history.append(
            {
                "epoch": float(epoch),
                "train_nll": total_loss / total_items,
                "validation_nll": validation_nll,
                "validation_nll_delta": float(
                    quick["mean_nll_delta_conditional_minus_unconditional"]
                ),
                "validation_residual_mean_squared": float(
                    quick["residual"]["mean_squared"]
                ),
            }
        )
        print(
            (
                f"scale_epoch={epoch} "
                f"train_nll={history[-1]['train_nll']:.6f} "
                f"val_nll={validation_nll:.6f} "
                f"delta={history[-1]['validation_nll_delta']:.6f} "
                f"E[r2]={history[-1]['validation_residual_mean_squared']:.4f}"
            ),
            flush=True,
        )
        if validation_nll < best_validation - 1e-7:
            best_validation = validation_nll
            best_state = copy.deepcopy(model.scale_head.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.scale_head.load_state_dict(best_state)
    conditional_mean, conditional_scale = predict_mean_scale(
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
