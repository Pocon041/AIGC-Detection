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
    paired_mean_bootstrap_interval,
)
from cyclo_pilot.csd_full_v3 import (
    FullMapStore,
    build_full_map_store,
    predict_full_maps,
)
from cyclo_pilot.crw import FullSpatialPredictor


@dataclass
class ResidualMapStore:
    contexts: np.ndarray
    residuals: np.ndarray
    image_paths: list[str]
    subband_names: tuple[str, ...]

    @property
    def image_count(self) -> int:
        return len(self.image_paths)

    @property
    def subband_count(self) -> int:
        return len(self.subband_names)

    def prefix(self, count: int) -> ResidualMapStore:
        count = min(int(count), self.image_count)
        return ResidualMapStore(
            contexts=self.contexts[:count],
            residuals=self.residuals[:count],
            image_paths=self.image_paths[:count],
            subband_names=self.subband_names,
        )


@dataclass
class VIFeatureBatch:
    paths: list[str]
    subband_names: tuple[str, ...]
    features: np.ndarray


class RandomResidualCropDataset(Dataset):
    def __init__(
        self,
        store: ResidualMapStore,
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
        if self.crop_size > height or self.crop_size > width:
            raise ValueError("crop_size exceeds residual map")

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
        sequence = np.random.SeedSequence(
            [self.seed, self.epoch, index, image, subband]
        )
        rng = np.random.default_rng(sequence)
        height, width = self.store.contexts.shape[-2:]
        top = int(rng.integers(0, height - self.crop_size + 1))
        left = int(rng.integers(0, width - self.crop_size + 1))
        context = self.store.contexts[
            image,
            subband,
            top:top + self.crop_size,
            left:left + self.crop_size,
        ].astype(np.float32)
        residual = self.store.residuals[
            image,
            subband,
            top:top + self.crop_size,
            left:left + self.crop_size,
        ].astype(np.float32)
        return (
            torch.from_numpy(context[None]),
            torch.tensor(subband, dtype=torch.int64),
            torch.from_numpy(residual[None]),
        )


class ResidualMapDataset(Dataset):
    def __init__(self, store: ResidualMapStore) -> None:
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
                    None
                ]
            ),
            torch.tensor(subband, dtype=torch.int64),
            torch.tensor(image, dtype=torch.int64),
            torch.from_numpy(
                self.store.residuals[image, subband].astype(np.float32)[
                    None
                ]
            ),
        )


class LocalResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(values + self.layers(values))


class LocalTower(nn.Module):
    def __init__(
        self, input_channels: int, channels: int, residual_blocks: int
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, channels, kernel_size=3, padding=1
            ),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[
                LocalResidualBlock(channels)
                for _ in range(residual_blocks)
            ]
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(values))


class VariationalResidualModel(nn.Module):
    """Translation-equivariant full-resolution conditional residual VAE."""

    def __init__(
        self,
        context_mean: np.ndarray,
        context_scale: np.ndarray,
        latent_channels: int = 2,
        channels: int = 16,
        residual_blocks: int = 2,
        embedding_dimension: int = 8,
        residual_clip: float = 12.0,
        decoder_s_min: float = 0.05,
    ) -> None:
        super().__init__()
        if context_mean.shape != context_scale.shape:
            raise ValueError("Context statistics must have matching shape")
        subbands = len(context_mean)
        self.latent_channels = int(latent_channels)
        self.channels = int(channels)
        self.residual_blocks = int(residual_blocks)
        self.embedding_dimension = int(embedding_dimension)
        self.residual_clip = float(residual_clip)
        self.decoder_s_min = float(decoder_s_min)
        self.register_buffer(
            "context_mean",
            torch.as_tensor(context_mean, dtype=torch.float32),
        )
        self.register_buffer(
            "context_scale",
            torch.as_tensor(context_scale, dtype=torch.float32),
        )
        self.embedding = nn.Embedding(subbands, embedding_dimension)
        common_channels = 1 + embedding_dimension
        self.prior_tower = LocalTower(
            common_channels, channels, residual_blocks
        )
        self.posterior_tower = LocalTower(
            common_channels + 1, channels, residual_blocks
        )
        self.decoder_tower = LocalTower(
            common_channels + latent_channels,
            channels,
            residual_blocks,
        )
        self.prior_head = nn.Conv2d(
            channels, 2 * latent_channels, kernel_size=1
        )
        self.posterior_head = nn.Conv2d(
            channels, 2 * latent_channels, kernel_size=1
        )
        self.decoder_mean_head = nn.Conv2d(
            channels, 1, kernel_size=1
        )
        self.decoder_scale_head = nn.Conv2d(
            channels, 1, kernel_size=1
        )
        for head in (
            self.prior_head,
            self.posterior_head,
            self.decoder_mean_head,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.decoder_scale_head.weight)
        initial_scale = max(1.0 - self.decoder_s_min, 1e-4)
        inverse_softplus = math.log(math.expm1(initial_scale))
        nn.init.constant_(self.decoder_scale_head.bias, inverse_softplus)

    @property
    def encoder_radius(self) -> int:
        return 1 + 2 * self.residual_blocks

    @property
    def decoder_radius(self) -> int:
        return 1 + 2 * self.residual_blocks

    @property
    def posterior_reconstruction_radius(self) -> int:
        return self.encoder_radius + self.decoder_radius

    def common_input(
        self, context: torch.Tensor, subband: torch.Tensor
    ) -> torch.Tensor:
        center = self.context_mean[subband, None, None, None]
        scale = self.context_scale[subband, None, None, None]
        normalized = torch.clamp(
            (context - center) / scale, min=-12.0, max=12.0
        )
        embedding = self.embedding(subband)[:, :, None, None].expand(
            -1,
            -1,
            normalized.shape[-2],
            normalized.shape[-1],
        )
        return torch.cat((normalized, embedding), dim=1)

    @staticmethod
    def split_gaussian(
        parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_variance = torch.chunk(parameters, 2, dim=1)
        return mean, torch.clamp(log_variance, min=-8.0, max=6.0)

    def prior(
        self, context: torch.Tensor, subband: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        common = self.common_input(context, subband)
        return self.split_gaussian(
            self.prior_head(self.prior_tower(common))
        )

    def posterior(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        common = self.common_input(context, subband)
        clipped = torch.clamp(
            residual, min=-self.residual_clip, max=self.residual_clip
        )
        return self.split_gaussian(
            self.posterior_head(
                self.posterior_tower(torch.cat((common, clipped), dim=1))
            )
        )

    def decode(
        self,
        context: torch.Tensor,
        subband: torch.Tensor,
        latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        common = self.common_input(context, subband)
        features = self.decoder_tower(torch.cat((common, latent), dim=1))
        mean = self.decoder_mean_head(features)
        raw_scale = torch.clamp(
            self.decoder_scale_head(features), min=-8.0, max=5.0
        )
        scale = torch.nn.functional.softplus(raw_scale) + self.decoder_s_min
        return mean, scale


def diagonal_gaussian_kl(
    posterior_mean: torch.Tensor,
    posterior_log_variance: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_log_variance: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        prior_log_variance
        - posterior_log_variance
        + (
            torch.exp(posterior_log_variance)
            + (posterior_mean - prior_mean) ** 2
        )
        / torch.exp(prior_log_variance)
        - 1.0
    )


def gaussian_nll(
    values: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        ((values - mean) / scale) ** 2
        + 2.0 * torch.log(scale)
        + math.log(2.0 * math.pi)
    )


def build_residual_map_store(
    paths: list[Path],
    predictor: FullSpatialPredictor,
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    source_start: int,
    prediction_margin: int,
    prediction_batch_size: int = 8,
    storage_dtype: np.dtype = np.float16,
) -> ResidualMapStore:
    full = build_full_map_store(
        paths,
        wavelet_config,
        source_start=source_start,
        storage_dtype=storage_dtype,
    )
    mean, scale, target = predict_full_maps(
        predictor,
        full,
        device,
        batch_size=prediction_batch_size,
        loss_margin=prediction_margin,
    )
    valid = np.s_[
        :,
        :,
        prediction_margin:-prediction_margin,
        prediction_margin:-prediction_margin,
    ]
    contexts = full.contexts[valid]
    residual = (target - mean) / scale
    if not np.all(np.isfinite(residual)):
        raise RuntimeError("Non-finite V3 standardized residual")
    return ResidualMapStore(
        contexts=contexts.astype(storage_dtype),
        residuals=residual.astype(storage_dtype),
        image_paths=full.image_paths,
        subband_names=full.subband_names,
    )


def _valid(values: torch.Tensor, margin: int) -> torch.Tensor:
    if margin <= 0:
        return values
    return values[..., margin:-margin, margin:-margin]


def evaluate_variational_model(
    model: VariationalResidualModel,
    store: ResidualMapStore,
    device: torch.device,
    batch_size: int,
    loss_margin: int,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    loader = DataLoader(
        ResidualMapDataset(store),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    prior_sum = np.zeros(store.image_count, dtype=np.float64)
    posterior_sum = np.zeros(store.image_count, dtype=np.float64)
    map_count = np.zeros(store.image_count, dtype=np.int64)
    kl_sum = np.zeros(model.latent_channels, dtype=np.float64)
    kl_count = 0
    residual_sum = 0.0
    residual_squared_sum = 0.0
    coverage_one = 0
    coverage_two = 0
    pixel_count = 0
    phase_scale_sum = np.zeros((4, 4), dtype=np.float64)
    phase_mean_squared_sum = np.zeros((4, 4), dtype=np.float64)
    phase_count = np.zeros((4, 4), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for context, subband, image, residual in loader:
            context = context.to(device)
            subband = subband.to(device)
            residual = residual.to(device)
            prior_mean, prior_logvar = model.prior(context, subband)
            post_mean, post_logvar = model.posterior(
                context, subband, residual
            )
            prior_decoded_mean, prior_scale = model.decode(
                context, subband, prior_mean
            )
            post_decoded_mean, post_scale = model.decode(
                context, subband, post_mean
            )
            prior_nll = _valid(
                gaussian_nll(
                    residual, prior_decoded_mean, prior_scale
                ),
                loss_margin,
            )
            post_nll = _valid(
                gaussian_nll(residual, post_decoded_mean, post_scale),
                loss_margin,
            )
            kl = _valid(
                diagonal_gaussian_kl(
                    post_mean,
                    post_logvar,
                    prior_mean,
                    prior_logvar,
                ),
                loss_margin,
            )
            standardized = _valid(
                (residual - post_decoded_mean) / post_scale,
                loss_margin,
            )
            decoded_mean = _valid(post_decoded_mean, loss_margin)
            decoded_scale = _valid(post_scale, loss_margin)
            prior_map = prior_nll.mean(dim=(1, 2, 3)).cpu().numpy()
            post_map = post_nll.mean(dim=(1, 2, 3)).cpu().numpy()
            for row, image_index in enumerate(image.numpy()):
                prior_sum[image_index] += float(prior_map[row])
                posterior_sum[image_index] += float(post_map[row])
                map_count[image_index] += 1
            kl_sum += (
                kl.sum(dim=(0, 2, 3)).double().cpu().numpy()
            )
            kl_count += kl.shape[0] * kl.shape[2] * kl.shape[3]
            standardized_np = standardized.float().cpu().numpy()
            residual_sum += float(np.sum(standardized_np))
            residual_squared_sum += float(
                np.sum(standardized_np**2)
            )
            coverage_one += int(np.sum(np.abs(standardized_np) <= 1.0))
            coverage_two += int(np.sum(np.abs(standardized_np) <= 2.0))
            pixel_count += standardized_np.size
            mean_np = decoded_mean.float().cpu().numpy()
            scale_np = decoded_scale.float().cpu().numpy()
            for y_phase in range(4):
                for x_phase in range(4):
                    phase_mean = mean_np[
                        :, :, y_phase::4, x_phase::4
                    ]
                    phase_scale = scale_np[
                        :, :, y_phase::4, x_phase::4
                    ]
                    phase_mean_squared_sum[y_phase, x_phase] += float(
                        np.sum(phase_mean**2)
                    )
                    phase_scale_sum[y_phase, x_phase] += float(
                        np.sum(phase_scale)
                    )
                    phase_count[y_phase, x_phase] += phase_mean.size
    prior_image = prior_sum / map_count
    posterior_image = posterior_sum / map_count
    improvement = prior_image - posterior_image
    improvement_ci = paired_mean_bootstrap_interval(
        improvement, bootstrap_replicates, seed
    )
    mean_kl_by_channel = kl_sum / kl_count
    phase_scale = phase_scale_sum / phase_count
    phase_mean_squared = phase_mean_squared_sum / phase_count
    scale_phase_range = float(
        (np.max(phase_scale) - np.min(phase_scale))
        / max(float(np.mean(phase_scale)), 1e-12)
    )
    mean_energy_phase_range = float(
        (np.max(phase_mean_squared) - np.min(phase_mean_squared))
        / max(float(np.mean(phase_mean_squared)), 1e-12)
    )
    return {
        "image_count": store.image_count,
        "prior_mean_reconstruction_nll": float(np.mean(prior_image)),
        "posterior_mean_reconstruction_nll": float(
            np.mean(posterior_image)
        ),
        "posterior_nll_improvement": float(np.mean(improvement)),
        "posterior_nll_improvement_ci95": list(improvement_ci),
        "mean_kl_nats_by_latent_channel": mean_kl_by_channel.tolist(),
        "posterior_standardized_residual": {
            "mean": residual_sum / pixel_count,
            "mean_squared": residual_squared_sum / pixel_count,
            "coverage_abs_le_1": coverage_one / pixel_count,
            "coverage_abs_le_2": coverage_two / pixel_count,
        },
        "phase_audit": {
            "decoder_scale_modulo4_relative_range": scale_phase_range,
            "decoder_mean_energy_modulo4_relative_range": (
                mean_energy_phase_range
            ),
            "decoder_scale_by_phase": phase_scale.tolist(),
            "decoder_mean_energy_by_phase": phase_mean_squared.tolist(),
        },
        "per_image": {
            "path": store.image_paths,
            "prior_mean_reconstruction_nll": prior_image.tolist(),
            "posterior_mean_reconstruction_nll": (
                posterior_image.tolist()
            ),
            "posterior_nll_improvement": improvement.tolist(),
        },
    }


def evaluate_predictive_distributions(
    model: VariationalResidualModel,
    store: ResidualMapStore,
    device: torch.device,
    batch_size: int,
    loss_margin: int,
    predictive_samples: int,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    if predictive_samples < 2:
        raise ValueError("Predictive audit needs at least two samples")
    loader = DataLoader(
        ResidualMapDataset(store),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    standard_sum = np.zeros(store.image_count, dtype=np.float64)
    prior_sum = np.zeros(store.image_count, dtype=np.float64)
    posterior_sum = np.zeros(store.image_count, dtype=np.float64)
    map_count = np.zeros(store.image_count, dtype=np.int64)
    kl_sum = np.zeros(model.latent_channels, dtype=np.float64)
    kl_count = 0
    residual_sum = 0.0
    residual_squared_sum = 0.0
    coverage_one = 0
    coverage_two = 0
    pixel_count = 0
    phase_scale_sum = np.zeros((4, 4), dtype=np.float64)
    phase_mean_squared_sum = np.zeros((4, 4), dtype=np.float64)
    phase_count = np.zeros((4, 4), dtype=np.int64)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    model.eval()
    with torch.inference_mode():
        for context, subband, image, residual in loader:
            context = context.to(device)
            subband_device = subband.to(device)
            residual = residual.to(device)
            prior_mean, prior_logvar = model.prior(
                context, subband_device
            )
            post_mean, post_logvar = model.posterior(
                context, subband_device, residual
            )
            prior_log_prob: list[torch.Tensor] = []
            posterior_log_prob: list[torch.Tensor] = []
            posterior_mean_sum = None
            posterior_second_sum = None
            for _ in range(predictive_samples):
                prior_noise = torch.randn(
                    prior_mean.shape,
                    dtype=prior_mean.dtype,
                    device=device,
                    generator=generator,
                )
                post_noise = torch.randn(
                    post_mean.shape,
                    dtype=post_mean.dtype,
                    device=device,
                    generator=generator,
                )
                prior_latent = prior_mean + torch.exp(
                    0.5 * prior_logvar
                ) * prior_noise
                post_latent = post_mean + torch.exp(
                    0.5 * post_logvar
                ) * post_noise
                prior_decoded_mean, prior_scale = model.decode(
                    context, subband_device, prior_latent
                )
                post_decoded_mean, post_scale = model.decode(
                    context, subband_device, post_latent
                )
                prior_log_prob.append(
                    -_valid(
                        gaussian_nll(
                            residual,
                            prior_decoded_mean,
                            prior_scale,
                        ),
                        loss_margin,
                    )
                )
                posterior_log_prob.append(
                    -_valid(
                        gaussian_nll(
                            residual,
                            post_decoded_mean,
                            post_scale,
                        ),
                        loss_margin,
                    )
                )
                post_mean_valid = _valid(
                    post_decoded_mean, loss_margin
                )
                post_second = _valid(
                    post_scale**2 + post_decoded_mean**2,
                    loss_margin,
                )
                if posterior_mean_sum is None:
                    posterior_mean_sum = post_mean_valid
                    posterior_second_sum = post_second
                else:
                    posterior_mean_sum = (
                        posterior_mean_sum + post_mean_valid
                    )
                    posterior_second_sum = (
                        posterior_second_sum + post_second
                    )
            prior_mixture_nll = -torch.logsumexp(
                torch.stack(prior_log_prob), dim=0
            ) + math.log(predictive_samples)
            posterior_mixture_nll = -torch.logsumexp(
                torch.stack(posterior_log_prob), dim=0
            ) + math.log(predictive_samples)
            standard_nll = _valid(
                gaussian_nll(
                    residual,
                    torch.zeros_like(residual),
                    torch.ones_like(residual),
                ),
                loss_margin,
            )
            assert posterior_mean_sum is not None
            assert posterior_second_sum is not None
            mixture_mean = posterior_mean_sum / predictive_samples
            mixture_variance = torch.clamp(
                posterior_second_sum / predictive_samples
                - mixture_mean**2,
                min=1e-8,
            )
            mixture_scale = torch.sqrt(mixture_variance)
            residual_valid = _valid(residual, loss_margin)
            standardized = (
                residual_valid - mixture_mean
            ) / mixture_scale
            kl = _valid(
                diagonal_gaussian_kl(
                    post_mean,
                    post_logvar,
                    prior_mean,
                    prior_logvar,
                ),
                loss_margin,
            )
            standard_map = (
                standard_nll.mean(dim=(1, 2, 3)).cpu().numpy()
            )
            prior_map = (
                prior_mixture_nll.mean(dim=(1, 2, 3)).cpu().numpy()
            )
            posterior_map = (
                posterior_mixture_nll.mean(dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
            for row, image_index in enumerate(image.numpy()):
                standard_sum[image_index] += float(standard_map[row])
                prior_sum[image_index] += float(prior_map[row])
                posterior_sum[image_index] += float(
                    posterior_map[row]
                )
                map_count[image_index] += 1
            kl_sum += (
                kl.sum(dim=(0, 2, 3)).double().cpu().numpy()
            )
            kl_count += kl.shape[0] * kl.shape[2] * kl.shape[3]
            standardized_np = standardized.float().cpu().numpy()
            residual_sum += float(np.sum(standardized_np))
            residual_squared_sum += float(
                np.sum(standardized_np**2)
            )
            coverage_one += int(np.sum(np.abs(standardized_np) <= 1.0))
            coverage_two += int(np.sum(np.abs(standardized_np) <= 2.0))
            pixel_count += standardized_np.size
            mean_np = mixture_mean.float().cpu().numpy()
            scale_np = mixture_scale.float().cpu().numpy()
            for y_phase in range(4):
                for x_phase in range(4):
                    phase_mean = mean_np[
                        :, :, y_phase::4, x_phase::4
                    ]
                    phase_scale = scale_np[
                        :, :, y_phase::4, x_phase::4
                    ]
                    phase_mean_squared_sum[y_phase, x_phase] += float(
                        np.sum(phase_mean**2)
                    )
                    phase_scale_sum[y_phase, x_phase] += float(
                        np.sum(phase_scale)
                    )
                    phase_count[y_phase, x_phase] += phase_mean.size
    standard_image = standard_sum / map_count
    prior_image = prior_sum / map_count
    posterior_image = posterior_sum / map_count
    posterior_gain = prior_image - posterior_image
    prior_gain = standard_image - prior_image
    posterior_gain_ci = paired_mean_bootstrap_interval(
        posterior_gain, bootstrap_replicates, seed + 1
    )
    prior_gain_ci = paired_mean_bootstrap_interval(
        prior_gain, bootstrap_replicates, seed + 2
    )
    phase_scale = phase_scale_sum / phase_count
    phase_mean_squared = phase_mean_squared_sum / phase_count
    scale_phase_range = float(
        (np.max(phase_scale) - np.min(phase_scale))
        / max(float(np.mean(phase_scale)), 1e-12)
    )
    mean_energy_phase_range = float(
        (np.max(phase_mean_squared) - np.min(phase_mean_squared))
        / max(float(np.mean(phase_mean_squared)), 1e-12)
    )
    return {
        "image_count": store.image_count,
        "predictive_samples": predictive_samples,
        "standard_normal_nll": float(np.mean(standard_image)),
        "prior_predictive_nll": float(np.mean(prior_image)),
        "posterior_predictive_nll": float(np.mean(posterior_image)),
        "prior_gain_over_standard_normal": float(np.mean(prior_gain)),
        "prior_gain_over_standard_normal_ci95": list(prior_gain_ci),
        "posterior_gain_over_prior": float(np.mean(posterior_gain)),
        "posterior_gain_over_prior_ci95": list(posterior_gain_ci),
        "mean_kl_nats_by_latent_channel": (
            kl_sum / kl_count
        ).tolist(),
        "posterior_predictive_standardized_residual": {
            "mean": residual_sum / pixel_count,
            "mean_squared": residual_squared_sum / pixel_count,
            "coverage_abs_le_1": coverage_one / pixel_count,
            "coverage_abs_le_2": coverage_two / pixel_count,
        },
        "phase_audit": {
            "predictive_scale_modulo4_relative_range": (
                scale_phase_range
            ),
            "predictive_mean_energy_modulo4_relative_range": (
                mean_energy_phase_range
            ),
            "predictive_scale_by_phase": phase_scale.tolist(),
            "predictive_mean_energy_by_phase": (
                phase_mean_squared.tolist()
            ),
        },
        "per_image": {
            "path": store.image_paths,
            "standard_normal_nll": standard_image.tolist(),
            "prior_predictive_nll": prior_image.tolist(),
            "posterior_predictive_nll": posterior_image.tolist(),
            "prior_gain_over_standard_normal": prior_gain.tolist(),
            "posterior_gain_over_prior": posterior_gain.tolist(),
        },
    }


def train_variational_model(
    model: VariationalResidualModel,
    train: ResidualMapStore,
    validation: ResidualMapStore,
    quick_validation: ResidualMapStore,
    device: torch.device,
    crop_size: int,
    crops_per_map: int,
    loss_margin: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    beta_max: float,
    beta_warmup_epochs: int,
    free_bits: float,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[list[dict[str, float]], dict[str, object]]:
    if model.posterior_reconstruction_radius != loss_margin:
        raise ValueError(
            "VI posterior reconstruction radius must equal loss margin"
        )
    dataset = RandomResidualCropDataset(
        train, crop_size, crops_per_map, seed
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_nll = math.inf
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        dataset.set_epoch(epoch)
        model.train()
        beta = beta_max * min(
            1.0, (epoch + 1) / max(beta_warmup_epochs, 1)
        )
        nll_total = 0.0
        kl_total = 0.0
        loss_total = 0.0
        batches = 0
        for context, subband, residual in loader:
            context = context.to(device, non_blocking=True)
            subband = subband.to(device, non_blocking=True)
            residual = residual.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=False
            ):
                prior_mean, prior_logvar = model.prior(
                    context.float(), subband
                )
                post_mean, post_logvar = model.posterior(
                    context.float(), subband, residual.float()
                )
                noise = torch.randn_like(post_mean)
                latent = post_mean + torch.exp(0.5 * post_logvar) * noise
                decoded_mean, decoded_scale = model.decode(
                    context.float(), subband, latent
                )
                nll = _valid(
                    gaussian_nll(
                        residual.float(), decoded_mean, decoded_scale
                    ),
                    loss_margin,
                ).mean()
                kl = _valid(
                    diagonal_gaussian_kl(
                        post_mean,
                        post_logvar,
                        prior_mean,
                        prior_logvar,
                    ),
                    loss_margin,
                )
                kl_by_channel = kl.mean(dim=(0, 2, 3))
                free_kl = torch.clamp(
                    kl_by_channel, min=free_bits
                ).sum()
                loss = nll + beta * free_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            nll_total += float(nll.detach())
            kl_total += float(kl_by_channel.sum().detach())
            loss_total += float(loss.detach())
            batches += 1
        quick = evaluate_variational_model(
            model,
            quick_validation,
            device,
            batch_size=max(1, batch_size // 4),
            loss_margin=loss_margin,
            bootstrap_replicates=200,
            seed=seed + epoch,
        )
        val_nll = float(quick["posterior_mean_reconstruction_nll"])
        history.append(
            {
                "epoch": float(epoch + 1),
                "beta": beta,
                "train_loss": loss_total / batches,
                "train_reconstruction_nll": nll_total / batches,
                "train_raw_kl_nats": kl_total / batches,
                "quick_validation_posterior_nll": val_nll,
                "quick_validation_prior_nll": float(
                    quick["prior_mean_reconstruction_nll"]
                ),
                "quick_validation_nll_improvement": float(
                    quick["posterior_nll_improvement"]
                ),
                "quick_validation_mean_kl": float(
                    np.mean(
                        quick["mean_kl_nats_by_latent_channel"]
                    )
                ),
            }
        )
        print(
            f"VI epoch {epoch + 1}: "
            f"loss={history[-1]['train_loss']:.5f}, "
            f"post_nll={val_nll:.5f}, "
            f"gain={history[-1]['quick_validation_nll_improvement']:.5f}, "
            f"KL={history[-1]['quick_validation_mean_kl']:.5f}",
            flush=True,
        )
        if val_nll < best_nll - 1e-5:
            best_nll = val_nll
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    final = evaluate_variational_model(
        model,
        validation,
        device,
        batch_size=max(1, batch_size // 4),
        loss_margin=loss_margin,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed + 10000,
    )
    return history, final


def extract_vi_features(
    model: VariationalResidualModel,
    store: ResidualMapStore,
    device: torch.device,
    batch_size: int,
    loss_margin: int,
) -> VIFeatureBatch:
    loader = DataLoader(
        ResidualMapDataset(store),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    output = np.empty(
        (store.image_count, store.subband_count, 2), dtype=np.float64
    )
    model.eval()
    with torch.inference_mode():
        for context, subband, image, residual in loader:
            context = context.to(device)
            subband_device = subband.to(device)
            residual = residual.to(device)
            prior_mean, prior_logvar = model.prior(
                context, subband_device
            )
            post_mean, post_logvar = model.posterior(
                context, subband_device, residual
            )
            decoded_mean, decoded_scale = model.decode(
                context, subband_device, post_mean
            )
            kl = _valid(
                diagonal_gaussian_kl(
                    post_mean,
                    post_logvar,
                    prior_mean,
                    prior_logvar,
                ),
                loss_margin,
            ).mean(dim=(1, 2, 3))
            nll = _valid(
                gaussian_nll(
                    residual, decoded_mean, decoded_scale
                ),
                loss_margin,
            ).mean(dim=(1, 2, 3))
            for row in range(len(image)):
                output[int(image[row]), int(subband[row]), 0] = float(
                    kl[row]
                )
                output[int(image[row]), int(subband[row]), 1] = float(
                    nll[row]
                )
    return VIFeatureBatch(
        paths=store.image_paths,
        subband_names=store.subband_names,
        features=output,
    )
