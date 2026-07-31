from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cyclo_pilot.codec_match import center_crop_rgb, rgb_to_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, swt_subbands


SUBBAND_COUNT = 9
VARIANT_NAMES = ("original", "matched_blur", "nyquist")
TRAIN_RESAMPLE_MODES = (
    ("bicubic", Image.Resampling.BICUBIC),
    ("lanczos", Image.Resampling.LANCZOS),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast real-only deep pilot on conditional SWT residual maps. "
            "Fake labels are used only after training for evaluation."
        )
    )
    parser.add_argument(
        "--real-manifest",
        type=Path,
        default=Path(
            "outputs/realonly_srn_cpl_ecg_d0/fresh_real_manifest.csv"
        ),
    )
    parser.add_argument(
        "--test-manifest",
        type=Path,
        default=Path(
            "outputs/exploratory_lcid8_quick_genimage/selection_manifest.csv"
        ),
    )
    parser.add_argument(
        "--predictor",
        type=Path,
        default=Path(
            "outputs/csd_full_v4_imagenet_1k/"
            "full_map_predictor_checkpoint.pt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/deep_nyquist_residual_pilot_v0"),
    )
    parser.add_argument("--seed", type=int, default=2026073117)
    parser.add_argument("--train-per-source", type=int, default=24)
    parser.add_argument("--val-per-source", type=int, default=8)
    parser.add_argument("--test-per-group", type=int, default=32)
    parser.add_argument("--test-offset", type=int, default=0)
    parser.add_argument("--map-size", type=int, default=64)
    parser.add_argument(
        "--input-mode",
        choices=("shape", "amplitude", "hybrid"),
        default="shape",
        help=(
            "shape removes per-image/band RMS, amplitude retains conditional "
            "residual magnitude, hybrid supplies both."
        ),
    )
    parser.add_argument(
        "--architecture",
        choices=("cross_scale", "polyphase_set"),
        default="cross_scale",
    )
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--normal-alignment-weight", type=float, default=0.5
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--predictor-batch-images", type=int, default=4)
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_digest(seed: int, value: str) -> str:
    return hashlib.sha256(
        f"{seed}|{value.lower()}".encode("utf-8")
    ).hexdigest()


def select_real(
    manifest: pd.DataFrame,
    role: str,
    count_per_source: int,
    seed: int,
) -> pd.DataFrame:
    frame = manifest.loc[manifest["role"].eq(role)].copy()
    groups = []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_key"] = group["path"].astype(str).map(
            lambda path: stable_digest(seed, path)
        )
        groups.append(
            group.sort_values("_key").head(count_per_source).drop(
                columns="_key"
            )
        )
    if not groups:
        raise ValueError(f"No rows found for real role {role!r}")
    return pd.concat(groups, ignore_index=True)


def select_test(
    manifest: pd.DataFrame, count_per_group: int, offset: int
) -> pd.DataFrame:
    groups = []
    for _, group in manifest.groupby(["label", "generator"], sort=True):
        ordered = group.sort_values("selection_rank")
        groups.append(ordered.iloc[offset : offset + count_per_group])
    frame = pd.concat(groups, ignore_index=True)
    expected = frame.groupby(["label", "generator"]).size()
    if int(expected.min()) != count_per_group:
        raise ValueError(
            f"A test group has fewer than {count_per_group} eligible images"
        )
    return frame


def jpeg_roundtrip(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=75,
        subsampling=2,
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def shifted_crop(image: Image.Image, dy: int, dx: int) -> Image.Image:
    array = np.asarray(image)
    padded = np.pad(array, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    height, width = array.shape[:2]
    shifted = padded[2 + dy : 2 + dy + height, 2 + dx : 2 + dx + width]
    return Image.fromarray(shifted, mode="RGB")


def gradient_energy(image: Image.Image) -> float:
    values = rgb_to_luma(image).astype(np.float64)
    dy = np.diff(values, axis=0)
    dx = np.diff(values, axis=1)
    return float(0.5 * (np.mean(dx * dx) + np.mean(dy * dy)))


def energy_matched_blur(
    image: Image.Image,
    target_energy: float,
    iterations: int = 7,
) -> tuple[Image.Image, float]:
    original_energy = gradient_energy(image)
    if target_energy >= original_energy:
        return image.copy(), 0.0
    low, high = 0.0, 4.0
    best = image.copy()
    best_sigma = 0.0
    best_error = abs(original_energy - target_energy)
    for _ in range(iterations):
        sigma = 0.5 * (low + high)
        candidate = image.filter(ImageFilter.GaussianBlur(radius=sigma))
        energy = gradient_energy(candidate)
        error = abs(energy - target_energy)
        if error < best_error:
            best, best_sigma, best_error = candidate, sigma, error
        if energy > target_energy:
            low = sigma
        else:
            high = sigma
    return best, best_sigma


@dataclass(frozen=True)
class VariantBundle:
    path: str
    lumas: tuple[np.ndarray, np.ndarray, np.ndarray]
    blur_sigma: float
    down_kernel: str
    up_kernel: str
    phase_y: int
    phase_x: int


def make_variant_bundle(
    item: tuple[str, int, int, bool],
) -> VariantBundle:
    path_text, resolution, seed, heldout_kernel = item
    path = Path(path_text)
    digest = hashlib.sha256(
        f"{seed}|{path_text.lower()}".encode("utf-8")
    ).digest()
    phase_y, phase_x = int(digest[0] & 1), int(digest[1] & 1)
    if heldout_kernel:
        down_name, down_mode = "box", Image.Resampling.BOX
        up_name, up_mode = "bicubic", Image.Resampling.BICUBIC
    else:
        down_name, down_mode = TRAIN_RESAMPLE_MODES[
            digest[2] % len(TRAIN_RESAMPLE_MODES)
        ]
        up_name, up_mode = TRAIN_RESAMPLE_MODES[
            digest[3] % len(TRAIN_RESAMPLE_MODES)
        ]
    crop, _, _ = center_crop_rgb(path, resolution)
    base = shifted_crop(crop, phase_y, phase_x)
    low = base.resize(
        (resolution // 2, resolution // 2), resample=down_mode
    )
    nyquist = low.resize((resolution, resolution), resample=up_mode)
    blur, sigma = energy_matched_blur(base, gradient_energy(nyquist))
    decoded = tuple(
        rgb_to_luma(jpeg_roundtrip(image))
        for image in (base, blur, nyquist)
    )
    return VariantBundle(
        path=path_text,
        lumas=decoded,
        blur_sigma=float(sigma),
        down_kernel=down_name,
        up_kernel=up_name,
        phase_y=phase_y,
        phase_x=phase_x,
    )


def make_original_luma(item: tuple[str, int]) -> tuple[str, np.ndarray]:
    path_text, resolution = item
    crop, _, _ = center_crop_rgb(Path(path_text), resolution)
    return path_text, rgb_to_luma(jpeg_roundtrip(crop))


def encode_luma_batch(
    lumas: list[np.ndarray],
    predictor: nn.Module,
    expected_names: tuple[str, ...],
    device: torch.device,
    config: CSDPatchConfig,
    map_size: int,
    input_mode: str,
) -> np.ndarray:
    contexts, targets = [], []
    for luma in lumas:
        bands = swt_subbands(luma, config)
        names = tuple(row[0] for row in bands)
        if names != expected_names:
            raise RuntimeError("SWT/checkpoint subband order mismatch")
        contexts.append(np.stack([row[1] for row in bands]))
        targets.append(np.stack([row[2] for row in bands]))
    context = torch.from_numpy(np.stack(contexts))[:, :, None]
    target = torch.from_numpy(np.stack(targets))
    image_count = context.shape[0]
    context = context.reshape(image_count * SUBBAND_COUNT, 1, 256, 256).to(
        device
    )
    subbands = torch.arange(SUBBAND_COUNT, device=device).repeat(image_count)
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            mean, scale = predictor(context, subbands)
    mean = mean.float().reshape(image_count, SUBBAND_COUNT, 256, 256).cpu()
    scale = scale.float().reshape(image_count, SUBBAND_COUNT, 256, 256).cpu()
    border = int(config.border)
    target = target[:, :, border:-border, border:-border]
    mean = mean[:, :, border:-border, border:-border]
    scale = scale[:, :, border:-border, border:-border]
    z = (target - mean) / torch.clamp_min(scale, 1e-6)
    amplitude = torch.tanh(torch.clamp(z, -6.0, 6.0) / 3.0)
    shape = z - z.mean(dim=(2, 3), keepdim=True)
    shape = shape / torch.sqrt(
        shape.square().mean(dim=(2, 3), keepdim=True) + 1e-6
    )
    shape = torch.clamp(shape, -5.0, 5.0) / 5.0
    if input_mode == "shape":
        features = shape
    elif input_mode == "amplitude":
        features = amplitude
    elif input_mode == "hybrid":
        shape = shape.reshape(image_count, 3, 3, 192, 192)
        amplitude = amplitude.reshape(image_count, 3, 3, 192, 192)
        features = torch.cat((shape, amplitude), dim=2).reshape(
            image_count, 18, 192, 192
        )
    else:
        raise ValueError(f"Unknown input mode: {input_mode}")
    features = F.adaptive_avg_pool2d(features, (map_size, map_size))
    return features.numpy().astype(np.float16)


def extract_triplet_cache(
    metadata: pd.DataFrame,
    cache_path: Path,
    predictor: nn.Module,
    expected_names: tuple[str, ...],
    device: torch.device,
    config: CSDPatchConfig,
    map_size: int,
    batch_images: int,
    workers: int,
    seed: int,
    heldout_kernel: bool,
    input_mode: str,
) -> None:
    feature_rows, audit_rows = [], []
    items = [
        (str(path), config.resolution, seed, heldout_kernel)
        for path in metadata["path"].astype(str)
    ]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        iterator = executor.map(make_variant_bundle, items)
        pending: list[VariantBundle] = []
        for index, bundle in enumerate(iterator, 1):
            pending.append(bundle)
            if len(pending) == batch_images or index == len(items):
                flat_lumas = [luma for row in pending for luma in row.lumas]
                encoded = encode_luma_batch(
                    flat_lumas,
                    predictor,
                    expected_names,
                    device,
                    config,
                    map_size,
                    input_mode,
                )
                channels = 18 if input_mode == "hybrid" else 9
                encoded = encoded.reshape(
                    len(pending), 3, channels, map_size, map_size
                )
                feature_rows.append(encoded)
                audit_rows.extend(
                    {
                        "path": row.path,
                        "blur_sigma": row.blur_sigma,
                        "down_kernel": row.down_kernel,
                        "up_kernel": row.up_kernel,
                        "phase_y": row.phase_y,
                        "phase_x": row.phase_x,
                    }
                    for row in pending
                )
                pending.clear()
            if index % 16 == 0 or index == len(items):
                print(f"  triplet maps {index}/{len(items)}", flush=True)
    features = np.concatenate(feature_rows, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        features=features,
        paths=metadata["path"].astype(str).to_numpy(),
        sources=metadata["source"].astype(str).to_numpy(),
        variants=np.asarray(VARIANT_NAMES),
    )
    pd.DataFrame(audit_rows).to_csv(
        cache_path.with_suffix(".audit.csv"), index=False
    )


def extract_test_cache(
    metadata: pd.DataFrame,
    cache_path: Path,
    predictor: nn.Module,
    expected_names: tuple[str, ...],
    device: torch.device,
    config: CSDPatchConfig,
    map_size: int,
    batch_images: int,
    workers: int,
    input_mode: str,
) -> None:
    items = [
        (str(path), config.resolution)
        for path in metadata["path"].astype(str)
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        iterator = executor.map(make_original_luma, items)
        pending: list[np.ndarray] = []
        for index, (_, luma) in enumerate(iterator, 1):
            pending.append(luma)
            if len(pending) == batch_images or index == len(items):
                rows.append(
                    encode_luma_batch(
                        pending,
                        predictor,
                        expected_names,
                        device,
                        config,
                        map_size,
                        input_mode,
                    )
                )
                pending.clear()
            if index % 32 == 0 or index == len(items):
                print(f"  test maps {index}/{len(items)}", flush=True)
    np.savez(
        cache_path,
        features=np.concatenate(rows, axis=0),
        paths=metadata["path"].astype(str).to_numpy(),
        labels=metadata["label"].astype(str).to_numpy(),
        generators=metadata["generator"].astype(str).to_numpy(),
    )


class TripletDataset(Dataset):
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.values[index].astype(np.float32))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = math.gcd(channels, 8)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.silu(values + self.block(values))


class CrossScaleResidualEncoder(nn.Module):
    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        channels_per_level: int,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "input_center", torch.as_tensor(center, dtype=torch.float32)
        )
        self.register_buffer(
            "input_scale", torch.as_tensor(scale, dtype=torch.float32)
        )
        self.level_stem = nn.Sequential(
            nn.Conv2d(channels_per_level, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            ResidualBlock(16),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(80, 48, 1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            ResidualBlock(48),
            ResidualBlock(48),
            ResidualBlock(48),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = (values - self.input_center) / self.input_scale
        batch, _, height, width = values.shape
        channels_per_level = values.shape[1] // 3
        levels = values.reshape(
            batch, 3, channels_per_level, height, width
        )
        encoded = self.level_stem(
            levels.reshape(batch * 3, channels_per_level, height, width)
        )
        encoded = encoded.reshape(batch, 3, 16, height, width)
        level0, level1, level2 = encoded.unbind(dim=1)
        fused = self.fusion(
            torch.cat(
                (level0, level1, level2, level0 - level1, level1 - level2),
                dim=1,
            )
        )
        mean = fused.mean(dim=(2, 3))
        std = torch.sqrt(fused.var(dim=(2, 3), unbiased=False) + 1e-6)
        return self.head(torch.cat((mean, std), dim=1))[:, 0]


class PolyphaseSetEncoder(nn.Module):
    """Phase-permutation-invariant encoder for factor-two sampling geometry."""

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        channels_per_level: int,
    ) -> None:
        super().__init__()
        self.channels_per_level = int(channels_per_level)
        self.register_buffer(
            "input_center", torch.as_tensor(center, dtype=torch.float32)
        )
        self.register_buffer(
            "input_scale", torch.as_tensor(scale, dtype=torch.float32)
        )
        self.phase_stem = nn.Sequential(
            nn.Conv2d(channels_per_level, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            ResidualBlock(16),
        )
        # Each level contributes phase-set mean/std/range (3 x 16 channels).
        # Three levels plus two adjacent-level contrasts gives 5 x 48.
        self.fusion = nn.Sequential(
            nn.Conv2d(240, 64, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = (values - self.input_center) / self.input_scale
        batch, _, height, width = values.shape
        if height % 2 or width % 2:
            raise ValueError("Polyphase encoder requires even spatial dimensions")
        levels = values.reshape(
            batch * 3, self.channels_per_level, height, width
        )
        phases = F.pixel_unshuffle(levels, 2).reshape(
            batch * 3,
            self.channels_per_level,
            4,
            height // 2,
            width // 2,
        )
        phases = phases.permute(0, 2, 1, 3, 4).reshape(
            batch * 3 * 4,
            self.channels_per_level,
            height // 2,
            width // 2,
        )
        encoded = self.phase_stem(phases).reshape(
            batch, 3, 4, 16, height // 2, width // 2
        )
        phase_mean = encoded.mean(dim=2)
        phase_std = torch.sqrt(encoded.var(dim=2, unbiased=False) + 1e-6)
        phase_range = encoded.amax(dim=2) - encoded.amin(dim=2)
        level_features = torch.cat(
            (phase_mean, phase_std, phase_range), dim=2
        )
        level0, level1, level2 = level_features.unbind(dim=1)
        fused = self.fusion(
            torch.cat(
                (level0, level1, level2, level0 - level1, level1 - level2),
                dim=1,
            )
        )
        mean = fused.mean(dim=(2, 3))
        std = torch.sqrt(fused.var(dim=(2, 3), unbiased=False) + 1e-6)
        return self.head(torch.cat((mean, std), dim=1))[:, 0]


def robust_channel_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Fit only on the two normal views, never on Nyquist positives or fakes.
    values = features[:, :2].astype(np.float32)
    channels = int(values.shape[2])
    center = np.median(values, axis=(0, 1, 3, 4)).reshape(
        1, channels, 1, 1
    )
    mad = 1.4826 * np.median(
        np.abs(values - center[:, None]), axis=(0, 1, 3, 4)
    ).reshape(1, channels, 1, 1)
    return center.astype(np.float32), np.maximum(mad, 0.05).astype(np.float32)


def triplet_logits(
    model: nn.Module, features: np.ndarray, device: torch.device, batch: int
) -> np.ndarray:
    rows = []
    with torch.inference_mode():
        for start in range(0, len(features), batch):
            values = torch.from_numpy(
                features[start : start + batch].astype(np.float32)
            ).to(device)
            count = values.shape[0]
            logits = model(values.reshape(count * 3, *values.shape[2:]))
            rows.append(logits.reshape(count, 3).cpu().numpy())
    return np.concatenate(rows)


def surrogate_metrics(logits: np.ndarray) -> dict[str, float]:
    normal = logits[:, :2].reshape(-1)
    positive = logits[:, 2]
    labels = np.concatenate(
        (np.zeros(len(normal), dtype=np.int64), np.ones(len(positive), dtype=np.int64))
    )
    scores = np.concatenate((normal, positive))
    blur_labels = np.concatenate(
        (
            np.zeros(len(logits), dtype=np.int64),
            np.ones(len(logits), dtype=np.int64),
        )
    )
    blur_auc = float(
        roc_auc_score(blur_labels, np.concatenate((logits[:, 0], logits[:, 1])))
    )
    auc = float(roc_auc_score(labels, scores))
    return {
        "auc": auc,
        "blur_vs_original_auc": blur_auc,
        "blur_discriminability": abs(blur_auc - 0.5),
        "selection_score": auc - abs(blur_auc - 0.5),
        "pair_original_accuracy": float(np.mean(positive > logits[:, 0])),
        "pair_blur_accuracy": float(np.mean(positive > logits[:, 1])),
        "median_margin_original": float(np.median(positive - logits[:, 0])),
        "median_margin_blur": float(np.median(positive - logits[:, 1])),
    }


def train_model(
    train_features: np.ndarray,
    val_features: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    normal_alignment_weight: float,
    architecture: str,
) -> tuple[nn.Module, list[dict[str, float]], int]:
    center, scale = robust_channel_stats(train_features)
    channels_per_level = int(train_features.shape[2] // 3)
    if architecture == "cross_scale":
        model: nn.Module = CrossScaleResidualEncoder(
            center, scale, channels_per_level
        )
    elif architecture == "polyphase_set":
        model = PolyphaseSetEncoder(center, scale, channels_per_level)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    loader = DataLoader(
        TripletDataset(train_features),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    best_selection, best_epoch, best_state = -math.inf, -1, None
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for triplets in loader:
            triplets = triplets.to(device)
            batch = triplets.shape[0]
            scores = model(triplets.reshape(batch * 3, *triplets.shape[2:]))
            original, blur, nyquist = scores.reshape(batch, 3).unbind(dim=1)
            rank_loss = 0.5 * (
                F.softplus(0.5 - (nyquist - original)).mean()
                + F.softplus(0.5 - (nyquist - blur)).mean()
            )
            normal_alignment = float(normal_alignment_weight) * F.smooth_l1_loss(
                blur, original
            )
            score_anchor = 5e-4 * scores.square().mean()
            loss = rank_loss + normal_alignment + score_anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        val_logits = triplet_logits(model, val_features, device, batch_size)
        val = surrogate_metrics(val_logits)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val["selection_score"] > best_selection + 1e-6:
            best_selection = val["selection_score"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def score_test(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    rows = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            values = torch.from_numpy(
                features[start : start + batch_size].astype(np.float32)
            ).to(device)
            rows.append(model(values).cpu().numpy())
    return np.concatenate(rows)


def test_metrics(frame: pd.DataFrame) -> dict[str, object]:
    real = frame.loc[frame["label"].eq("real")]
    fake = frame.loc[frame["label"].eq("fake")]
    labels = frame["label"].eq("fake").astype(int).to_numpy()
    pooled = {
        "auroc": float(roc_auc_score(labels, frame["score"])),
        "average_precision": float(
            average_precision_score(labels, frame["score"])
        ),
    }
    by_generator: dict[str, dict[str, float]] = {}
    for generator, group in fake.groupby("generator", sort=True):
        pair = pd.concat((real, group), ignore_index=True)
        pair_labels = pair["label"].eq("fake").astype(int).to_numpy()
        by_generator[str(generator)] = {
            "auroc": float(roc_auc_score(pair_labels, pair["score"])),
            "average_precision": float(
                average_precision_score(pair_labels, pair["score"])
            ),
        }
    aucs = [row["auroc"] for row in by_generator.values()]
    aps = [row["average_precision"] for row in by_generator.values()]
    return {
        "sample_count": len(frame),
        "pooled": pooled,
        "macro_auroc": float(np.mean(aucs)),
        "macro_average_precision": float(np.mean(aps)),
        "minimum_generator_auroc": float(np.min(aucs)),
        "by_generator": by_generator,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_manifest = pd.read_csv(args.real_manifest)
    test_manifest = pd.read_csv(args.test_manifest)
    train_meta = select_real(
        real_manifest, "model_train", args.train_per_source, args.seed
    )
    val_meta = select_real(
        real_manifest, "conditional_gate", args.val_per_source, args.seed + 1
    )
    test_meta = select_test(
        test_manifest, args.test_per_group, args.test_offset
    )
    train_paths = set(train_meta["normalized_path"].astype(str))
    val_paths = set(val_meta["normalized_path"].astype(str))
    if train_paths & val_paths:
        raise RuntimeError("Train/validation path overlap")
    predictor, checkpoint = load_full_predictor(args.predictor, device)
    expected_names = tuple(checkpoint["subband_names"])
    config = CSDPatchConfig(resolution=256, wavelet="sym4", levels=3, border=32)
    caches = {
        "train": args.output / "train_triplets.npz",
        "validation": args.output / "validation_triplets.npz",
        "test": args.output / "genimage_test_originals.npz",
    }
    if args.rebuild_cache:
        for path in caches.values():
            path.unlink(missing_ok=True)
    if not caches["train"].exists():
        print("Extracting train triplets", flush=True)
        extract_triplet_cache(
            train_meta,
            caches["train"],
            predictor,
            expected_names,
            device,
            config,
            args.map_size,
            args.predictor_batch_images,
            args.workers,
            args.seed,
            False,
            args.input_mode,
        )
    if not caches["validation"].exists():
        print("Extracting validation triplets", flush=True)
        extract_triplet_cache(
            val_meta,
            caches["validation"],
            predictor,
            expected_names,
            device,
            config,
            args.map_size,
            args.predictor_batch_images,
            args.workers,
            args.seed + 1,
            True,
            args.input_mode,
        )
    if not caches["test"].exists():
        print("Extracting already-open GenImage test block", flush=True)
        extract_test_cache(
            test_meta,
            caches["test"],
            predictor,
            expected_names,
            device,
            config,
            args.map_size,
            args.predictor_batch_images,
            args.workers,
            args.input_mode,
        )
    del predictor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    with np.load(caches["train"], allow_pickle=False) as saved:
        train_features = saved["features"]
    with np.load(caches["validation"], allow_pickle=False) as saved:
        val_features = saved["features"]
    with np.load(caches["test"], allow_pickle=False) as saved:
        test_features = saved["features"]
    print("Training cross-scale residual encoder", flush=True)
    model, history, best_epoch = train_model(
        train_features,
        val_features,
        device,
        args.epochs,
        args.batch_size,
        args.seed,
        args.normal_alignment_weight,
        args.architecture,
    )
    validation_logits = triplet_logits(
        model, val_features, device, args.batch_size
    )
    validation = surrogate_metrics(validation_logits)
    scores = score_test(model, test_features, device, args.batch_size)
    scored = test_meta[["label", "generator", "path", "selection_rank"]].copy()
    scored["score"] = scores
    scored.to_csv(args.output / "genimage_scores.csv", index=False)
    metrics = test_metrics(scored)
    checkpoint_out = {
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "history": history,
        "args": vars(args),
        "subband_names": expected_names,
    }
    torch.save(checkpoint_out, args.output / "deep_residual_encoder.pt")
    result = {
        "status": "exploratory_quick_screen",
        "real_only_training": True,
        "fake_labels_used_for_training_or_selection": False,
        "device": str(device),
        "input_mode": args.input_mode,
        "architecture": args.architecture,
        "normal_alignment_weight": args.normal_alignment_weight,
        "runtime_seconds": time.perf_counter() - started,
        "sample_counts": {
            "train_real": len(train_meta),
            "validation_real": len(val_meta),
            "test_per_group": args.test_per_group,
            "test_offset": args.test_offset,
            "test_total": len(test_meta),
        },
        "best_epoch": best_epoch,
        "validation_surrogate": validation,
        "genimage": metrics,
        "history": history,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    report = (
        "# Deep Nyquist residual pilot v0\n\n"
        "Exploratory only: a small cross-scale CNN was trained exclusively "
        "on real originals/matched blurs versus paired factor-2 Nyquist "
        "surrogates. Fake labels were read only for the final quick screen.\n\n"
        f"- Real train/validation: {len(train_meta)}/{len(val_meta)}\n"
        f"- Input mode: {args.input_mode}\n"
        f"- Architecture: {args.architecture}\n"
        f"- Best epoch: {best_epoch}\n"
        f"- Surrogate validation AUC: {validation['auc']:.4f}\n"
        f"- GenImage Macro-AUROC: {metrics['macro_auroc']:.4f}\n"
        f"- GenImage Macro-AP: {metrics['macro_average_precision']:.4f}\n"
        f"- Minimum generator AUROC: "
        f"{metrics['minimum_generator_auroc']:.4f}\n"
        f"- Pooled AUROC/AP: {metrics['pooled']['auroc']:.4f}/"
        f"{metrics['pooled']['average_precision']:.4f}\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
