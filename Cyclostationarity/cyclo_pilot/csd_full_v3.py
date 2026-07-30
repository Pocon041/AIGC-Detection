from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cyclo_pilot.csd import (
    CSDPatchConfig,
    load_luma_center_crop,
    paired_mean_bootstrap_interval,
    swt_subbands,
)
from cyclo_pilot.csd_mean_v2 import ResidualBlock


@dataclass
class FullMapStore:
    contexts: np.ndarray
    targets: np.ndarray
    image_paths: list[str]
    subband_names: tuple[str, ...]
    source_start: int

    @property
    def image_count(self) -> int:
        return len(self.image_paths)

    @property
    def subband_count(self) -> int:
        return len(self.subband_names)

    def prefix(self, count: int) -> FullMapStore:
        count = min(int(count), self.image_count)
        return FullMapStore(
            contexts=self.contexts[:count],
            targets=self.targets[:count],
            image_paths=self.image_paths[:count],
            subband_names=self.subband_names,
            source_start=self.source_start,
        )


class RandomCropMapDataset(Dataset):
    def __init__(
        self,
        store: FullMapStore,
        crop_size: int,
        crops_per_map: int,
        seed: int,
    ) -> None:
        self.store = store
        self.crop_size = int(crop_size)
        self.crops_per_map = int(crops_per_map)
        self.seed = int(seed)
        self.epoch = 0
        height, width = store.contexts.shape[-2:]
        if crop_size > height or crop_size > width:
            raise ValueError("crop_size exceeds stored map")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (
            self.store.image_count
            * self.store.subband_count
            * self.crops_per_map
        )

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        map_count = self.store.image_count * self.store.subband_count
        map_index = index % map_count
        image = map_index // self.store.subband_count
        subband = map_index % self.store.subband_count
        height, width = self.store.contexts.shape[-2:]
        # Index-derived randomness is deterministic and changes every epoch.
        sequence = np.random.SeedSequence(
            [self.seed, self.epoch, index, image, subband]
        )
        rng = np.random.default_rng(sequence)
        top = int(rng.integers(0, height - self.crop_size + 1))
        left = int(rng.integers(0, width - self.crop_size + 1))
        context = self.store.contexts[
            image,
            subband,
            top:top + self.crop_size,
            left:left + self.crop_size,
        ].astype(np.float32)
        target = self.store.targets[
            image,
            subband,
            top:top + self.crop_size,
            left:left + self.crop_size,
        ].astype(np.float32)
        return (
            torch.from_numpy(context[None, :, :]),
            torch.tensor(subband, dtype=torch.int64),
            torch.from_numpy(target),
        )


class FullMapDataset(Dataset):
    def __init__(self, store: FullMapStore) -> None:
        self.store = store

    def __len__(self) -> int:
        return self.store.image_count * self.store.subband_count

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image = index // self.store.subband_count
        subband = index % self.store.subband_count
        return (
            torch.from_numpy(
                self.store.contexts[image, subband].astype(np.float32)[
                    None, :, :
                ]
            ),
            torch.tensor(subband, dtype=torch.int64),
            torch.tensor(image, dtype=torch.int64),
            torch.from_numpy(
                self.store.targets[image, subband].astype(np.float32)
            ),
        )


class FullSpatialPredictor(nn.Module):
    """Translation-equivariant full-map conditional Gaussian predictor."""

    def __init__(
        self,
        context_mean: np.ndarray,
        context_scale: np.ndarray,
        target_mean: np.ndarray,
        target_scale: np.ndarray,
        channels: int = 16,
        residual_blocks: int = 3,
        embedding_dimension: int = 8,
        s_min: float = 1e-4,
    ) -> None:
        super().__init__()
        subbands = len(target_mean)
        for name, values in (
            ("context_mean", context_mean),
            ("context_scale", context_scale),
            ("target_mean", target_mean),
            ("target_scale", target_scale),
        ):
            if values.shape != (subbands,):
                raise ValueError(f"{name} must be scalar per subband")
        self.channels = int(channels)
        self.residual_blocks = int(residual_blocks)
        self.embedding_dimension = int(embedding_dimension)
        self.s_min = float(s_min)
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
        dilation_cycle = (1, 2, 3)
        self.backbone = nn.Sequential(
            *[
                ResidualBlock(
                    channels,
                    dilation_cycle[index % len(dilation_cycle)],
                )
                for index in range(residual_blocks)
            ]
        )
        head_channels = max(channels // 2, 4)
        self.mean_head = nn.Sequential(
            nn.Conv2d(channels, head_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(head_channels, 1, kernel_size=1),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(channels, head_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(head_channels, 1, kernel_size=1),
        )
        for head in (self.mean_head, self.scale_head):
            final = head[-1]
            assert isinstance(final, nn.Conv2d)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    @property
    def receptive_radius(self) -> int:
        # stem 3x3 + two convolutions per residual block + mean/scale 3x3
        dilations = (1, 2, 3)
        return (
            1
            + sum(
                2 * dilations[index % len(dilations)]
                for index in range(self.residual_blocks)
            )
            + 1
        )

    def spatial_features(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        center = self.context_mean[subband, None, None, None]
        scale = self.context_scale[subband, None, None, None]
        normalized = (context - center) / scale
        embedding = self.embedding(subband)[:, :, None, None].expand(
            -1,
            -1,
            normalized.shape[-2],
            normalized.shape[-1],
        )
        return self.backbone(
            self.stem(torch.cat((normalized, embedding), dim=1))
        )

    def mean_from_features(
        self,
        features: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        standardized = self.mean_head(features)[:, 0]
        return (
            self.target_mean[subband, None, None]
            + self.target_scale[subband, None, None] * standardized
        )

    def scale_from_features(
        self,
        features: torch.Tensor,
        subband: torch.Tensor,
    ) -> torch.Tensor:
        log_ratio = torch.clamp(
            self.scale_head(features)[:, 0], min=-5.0, max=5.0
        )
        base = self.target_scale[subband, None, None]
        return self.s_min + (base - self.s_min) * torch.exp(log_ratio)

    def forward(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.spatial_features(context, subband)
        return (
            self.mean_from_features(features, subband),
            self.scale_from_features(features, subband),
        )


def build_full_map_store(
    paths: list[Path],
    wavelet_config: CSDPatchConfig,
    source_start: int,
    storage_dtype: np.dtype = np.float16,
) -> FullMapStore:
    source_stop = wavelet_config.resolution - source_start
    context_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    accepted: list[str] = []
    names: tuple[str, ...] | None = None
    for path in paths:
        try:
            luma = load_luma_center_crop(path, wavelet_config.resolution)
        except (OSError, ValueError):
            continue
        bands = swt_subbands(luma, wavelet_config)
        current_names = tuple(row[0] for row in bands)
        if names is None:
            names = current_names
        elif names != current_names:
            raise RuntimeError("Inconsistent SWT subband ordering")
        context_rows.append(
            np.stack(
                [
                    approximation[
                        source_start:source_stop,
                        source_start:source_stop,
                    ]
                    for _, approximation, _ in bands
                ]
            ).astype(storage_dtype)
        )
        target_rows.append(
            np.stack(
                [
                    detail[
                        source_start:source_stop,
                        source_start:source_stop,
                    ]
                    for _, _, detail in bands
                ]
            ).astype(storage_dtype)
        )
        accepted.append(str(path))
    if not accepted or names is None:
        raise ValueError("No eligible full-map images")
    return FullMapStore(
        contexts=np.stack(context_rows),
        targets=np.stack(target_rows),
        image_paths=accepted,
        subband_names=names,
        source_start=source_start,
    )


def fit_scalar_statistics(
    store: FullMapStore,
    loss_margin: int,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subbands = store.subband_count
    context_mean = np.empty(subbands, dtype=np.float64)
    context_scale = np.empty(subbands, dtype=np.float64)
    target_mean = np.empty(subbands, dtype=np.float64)
    target_scale = np.empty(subbands, dtype=np.float64)
    valid = np.s_[..., loss_margin:-loss_margin, loss_margin:-loss_margin]
    for subband in range(subbands):
        context = store.contexts[:, subband].astype(np.float64)
        target = store.targets[:, subband][valid].astype(np.float64)
        context_mean[subband] = np.mean(context)
        context_scale[subband] = max(float(np.std(context, ddof=1)), floor)
        target_mean[subband] = np.mean(target)
        target_scale[subband] = max(float(np.std(target, ddof=1)), floor)
    return tuple(
        values.astype(np.float32)
        for values in (
            context_mean,
            context_scale,
            target_mean,
            target_scale,
        )
    )


def predict_full_maps(
    model: FullSpatialPredictor,
    store: FullMapStore,
    device: torch.device,
    batch_size: int,
    loss_margin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = FullMapDataset(store)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    height = store.contexts.shape[-2] - 2 * loss_margin
    width = store.contexts.shape[-1] - 2 * loss_margin
    means = np.empty(
        (store.image_count, store.subband_count, height, width),
        dtype=np.float32,
    )
    scales = np.empty_like(means)
    targets = np.empty_like(means)
    model.eval()
    valid = np.s_[..., loss_margin:-loss_margin, loss_margin:-loss_margin]
    with torch.inference_mode():
        for context, subband, image, target in loader:
            mean, scale = model(
                context.to(device, non_blocking=True),
                subband.to(device, non_blocking=True),
            )
            mean = mean[valid].float().cpu().numpy()
            scale = scale[valid].float().cpu().numpy()
            target = target[valid].float().numpy()
            for row in range(len(image)):
                image_index = int(image[row])
                subband_index = int(subband[row])
                means[image_index, subband_index] = mean[row]
                scales[image_index, subband_index] = scale[row]
                targets[image_index, subband_index] = target[row]
    return means, scales, targets


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left64 = left.astype(np.float64).reshape(-1)
    right64 = right.astype(np.float64).reshape(-1)
    if np.std(left64) <= 1e-15 or np.std(right64) <= 1e-15:
        return 0.0
    return float(np.corrcoef(left64, right64)[0, 1])


def full_map_metrics(
    store: FullMapStore,
    mean: np.ndarray,
    scale: np.ndarray,
    target: np.ndarray,
    target_mean: np.ndarray,
    target_scale: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    raw_mean = target_mean[None, :, None, None].astype(np.float64)
    raw_scale = target_scale[None, :, None, None].astype(np.float64)
    target64 = target.astype(np.float64)
    mean64 = mean.astype(np.float64)
    scale64 = scale.astype(np.float64)
    raw_error = (target64 - raw_mean) ** 2
    conditional_error = (target64 - mean64) ** 2
    raw_image_mse = np.mean(raw_error, axis=(1, 2, 3))
    conditional_image_mse = np.mean(
        conditional_error, axis=(1, 2, 3)
    )
    mse_gain = raw_image_mse - conditional_image_mse
    mse_ci = paired_mean_bootstrap_interval(
        mse_gain, bootstrap_replicates, seed
    )
    constant = math.log(2.0 * math.pi)
    raw_nll = 0.5 * (
        ((target64 - raw_mean) / raw_scale) ** 2
        + 2.0 * np.log(raw_scale)
        + constant
    )
    conditional_nll = 0.5 * (
        ((target64 - mean64) / scale64) ** 2
        + 2.0 * np.log(scale64)
        + constant
    )
    raw_image_nll = np.mean(raw_nll, axis=(1, 2, 3))
    conditional_image_nll = np.mean(
        conditional_nll, axis=(1, 2, 3)
    )
    nll_delta = conditional_image_nll - raw_image_nll
    nll_ci = paired_mean_bootstrap_interval(
        nll_delta, bootstrap_replicates, seed + 1
    )
    target_component = target64 - raw_mean
    predicted_component = mean64 - raw_mean
    residual = (target64 - mean64) / scale64
    raw_mse = float(np.mean(raw_image_mse))
    conditional_mse = float(np.mean(conditional_image_mse))

    subband_rows: dict[str, dict[str, float]] = {}
    for subband, name in enumerate(store.subband_names):
        sub_raw = float(np.mean(raw_error[:, subband]))
        sub_cond = float(np.mean(conditional_error[:, subband]))
        sub_target = target_component[:, subband]
        sub_predicted = predicted_component[:, subband]
        subband_rows[name] = {
            "relative_mse_gain": 1.0 - sub_cond / sub_raw,
            "component_correlation": _correlation(
                sub_target, sub_predicted
            ),
            "predicted_to_target_component_rms": (
                float(np.sqrt(np.mean(sub_predicted**2)))
                / max(float(np.sqrt(np.mean(sub_target**2))), 1e-15)
            ),
        }

    phase_rows: dict[str, dict[str, float]] = {}
    phase_scale_means: list[float] = []
    phase_r2_values: list[float] = []
    for y_phase in range(4):
        for x_phase in range(4):
            phase = np.s_[
                :, :, y_phase::4, x_phase::4
            ]
            phase_raw = float(np.mean(raw_error[phase]))
            phase_cond = float(np.mean(conditional_error[phase]))
            phase_r2 = 1.0 - phase_cond / phase_raw
            phase_scale = float(np.mean(scale64[phase]))
            phase_rows[f"{y_phase},{x_phase}"] = {
                "relative_mse_gain": phase_r2,
                "mean_predicted_scale": phase_scale,
            }
            phase_r2_values.append(phase_r2)
            phase_scale_means.append(phase_scale)
    scale_phase_range = (
        max(phase_scale_means) - min(phase_scale_means)
    ) / max(float(np.mean(phase_scale_means)), 1e-15)
    r2_phase_range = max(phase_r2_values) - min(phase_r2_values)

    return {
        "validation_image_count": store.image_count,
        "unconditional_mse": raw_mse,
        "conditional_mse": conditional_mse,
        "absolute_mse_gain": raw_mse - conditional_mse,
        "relative_mse_gain": 1.0 - conditional_mse / raw_mse,
        "mse_gain_ci95": list(mse_ci),
        "component_correlation": _correlation(
            target_component, predicted_component
        ),
        "predicted_to_target_component_rms": (
            float(np.sqrt(np.mean(predicted_component**2)))
            / max(
                float(np.sqrt(np.mean(target_component**2))),
                1e-15,
            )
        ),
        "conditional_nll": float(np.mean(conditional_image_nll)),
        "unconditional_nll": float(np.mean(raw_image_nll)),
        "nll_delta": float(np.mean(nll_delta)),
        "nll_delta_ci95": list(nll_ci),
        "residual": {
            "mean": float(np.mean(residual)),
            "mean_squared": float(np.mean(residual**2)),
            "coverage_abs_le_1": float(np.mean(np.abs(residual) <= 1.0)),
            "coverage_abs_le_2": float(np.mean(np.abs(residual) <= 2.0)),
        },
        "phase_audit": {
            "scale_phase_relative_range": scale_phase_range,
            "relative_mse_gain_phase_range": r2_phase_range,
            "phases": phase_rows,
        },
        "subbands": subband_rows,
        "per_image": {
            "path": store.image_paths,
            "unconditional_mse": raw_image_mse.tolist(),
            "conditional_mse": conditional_image_mse.tolist(),
            "mse_gain": mse_gain.tolist(),
            "unconditional_nll": raw_image_nll.tolist(),
            "conditional_nll": conditional_image_nll.tolist(),
            "nll_delta": nll_delta.tolist(),
        },
        "gate": {
            "mean_gain_lower_ci_above_zero": mse_ci[0] > 0.0,
            "nll_upper_ci_below_zero": nll_ci[1] < 0.0,
            "scale_phase_relative_range_below_2pct": (
                scale_phase_range < 0.02
            ),
        },
    }


def train_full_mean(
    model: FullSpatialPredictor,
    train: FullMapStore,
    validation: FullMapStore,
    quick_validation: FullMapStore,
    device: torch.device,
    crop_size: int,
    crops_per_map: int,
    loss_margin: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, float]], dict[str, object]]:
    dataset = RandomCropMapDataset(
        train, crop_size, crops_per_map, seed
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
    parameters = (
        list(model.embedding.parameters())
        + list(model.stem.parameters())
        + list(model.backbone.parameters())
        + list(model.mean_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=weight_decay
    )
    model.to(device)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = math.inf
    bad_epochs = 0
    history: list[dict[str, float]] = []
    valid = np.s_[..., loss_margin:-loss_margin, loss_margin:-loss_margin]
    for epoch in range(1, max_epochs + 1):
        dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        total_items = 0
        for context, subband, target in loader:
            context = context.to(device, non_blocking=True)
            subband = subband.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            features = model.spatial_features(context, subband)
            mean = model.mean_from_features(features, subband)
            base_scale = model.target_scale[subband, None, None]
            loss = (
                ((target[valid] - mean[valid]) / base_scale).square().mean()
            )
            loss.backward()
            optimizer.step()
            count = len(target)
            total_loss += float(loss.detach().cpu()) * count
            total_items += count

        mean, scale, target = predict_full_maps(
            model, quick_validation, device, batch_size, loss_margin
        )
        metrics = full_map_metrics(
            quick_validation,
            mean,
            scale,
            target,
            model.target_mean.detach().cpu().numpy(),
            model.target_scale.detach().cpu().numpy(),
            bootstrap_replicates=200,
            seed=seed + epoch * 100,
        )
        validation_loss = float(metrics["conditional_mse"])
        history.append(
            {
                "epoch": float(epoch),
                "train_normalized_mse": total_loss / total_items,
                "validation_mse": validation_loss,
                "validation_relative_mse_gain": float(
                    metrics["relative_mse_gain"]
                ),
                "validation_component_correlation": float(
                    metrics["component_correlation"]
                ),
                "validation_component_rms_ratio": float(
                    metrics["predicted_to_target_component_rms"]
                ),
            }
        )
        print(
            (
                f"mean_epoch={epoch} "
                f"train_nmse={history[-1]['train_normalized_mse']:.6f} "
                f"val_r2={history[-1]['validation_relative_mse_gain']:.4%} "
                f"corr={history[-1]['validation_component_correlation']:.4f} "
                f"rms={history[-1]['validation_component_rms_ratio']:.4f}"
            ),
            flush=True,
        )
        if validation_loss < best_loss - 1e-9:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    mean, scale, target = predict_full_maps(
        model, validation, device, batch_size, loss_margin
    )
    metrics = full_map_metrics(
        validation,
        mean,
        scale,
        target,
        model.target_mean.detach().cpu().numpy(),
        model.target_scale.detach().cpu().numpy(),
        bootstrap_replicates,
        seed + 9999,
    )
    return history, metrics


def train_full_scale(
    model: FullSpatialPredictor,
    train: FullMapStore,
    validation: FullMapStore,
    quick_validation: FullMapStore,
    device: torch.device,
    crop_size: int,
    crops_per_map: int,
    loss_margin: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, float]], dict[str, object]]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.scale_head.parameters():
        parameter.requires_grad_(True)
    dataset = RandomCropMapDataset(
        train, crop_size, crops_per_map, seed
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
    best_state = copy.deepcopy(model.scale_head.state_dict())
    best_nll = math.inf
    bad_epochs = 0
    history: list[dict[str, float]] = []
    valid = np.s_[..., loss_margin:-loss_margin, loss_margin:-loss_margin]
    for epoch in range(1, max_epochs + 1):
        dataset.set_epoch(epoch)
        model.eval()
        model.scale_head.train()
        total_loss = 0.0
        total_items = 0
        for context, subband, target in loader:
            context = context.to(device, non_blocking=True)
            subband = subband.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                features = model.spatial_features(context, subband)
                mean = model.mean_from_features(features, subband)
            scale = model.scale_from_features(features.detach(), subband)
            residual = (target[valid].float() - mean[valid].float())
            scale_valid = scale[valid].float()
            loss = 0.5 * (
                (residual / scale_valid).square()
                + 2.0 * torch.log(scale_valid)
                + math.log(2.0 * math.pi)
            )
            loss = loss.mean()
            loss.backward()
            optimizer.step()
            count = len(target)
            total_loss += float(loss.detach().cpu()) * count
            total_items += count

        mean, scale, target = predict_full_maps(
            model, quick_validation, device, batch_size, loss_margin
        )
        metrics = full_map_metrics(
            quick_validation,
            mean,
            scale,
            target,
            model.target_mean.detach().cpu().numpy(),
            model.target_scale.detach().cpu().numpy(),
            bootstrap_replicates=200,
            seed=seed + epoch * 100,
        )
        validation_nll = float(metrics["conditional_nll"])
        history.append(
            {
                "epoch": float(epoch),
                "train_nll": total_loss / total_items,
                "validation_nll": validation_nll,
                "validation_nll_delta": float(metrics["nll_delta"]),
                "validation_residual_mean_squared": float(
                    metrics["residual"]["mean_squared"]
                ),
                "scale_phase_relative_range": float(
                    metrics["phase_audit"][
                        "scale_phase_relative_range"
                    ]
                ),
            }
        )
        print(
            (
                f"scale_epoch={epoch} "
                f"train_nll={history[-1]['train_nll']:.6f} "
                f"delta={history[-1]['validation_nll_delta']:.6f} "
                f"E[r2]={history[-1]['validation_residual_mean_squared']:.4f} "
                f"phase_range="
                f"{history[-1]['scale_phase_relative_range']:.4%}"
            ),
            flush=True,
        )
        if validation_nll < best_nll - 1e-8:
            best_nll = validation_nll
            best_state = copy.deepcopy(model.scale_head.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.scale_head.load_state_dict(best_state)
    mean, scale, target = predict_full_maps(
        model, validation, device, batch_size, loss_margin
    )
    metrics = full_map_metrics(
        validation,
        mean,
        scale,
        target,
        model.target_mean.detach().cpu().numpy(),
        model.target_scale.detach().cpu().numpy(),
        bootstrap_replicates,
        seed + 9999,
    )
    return history, metrics
