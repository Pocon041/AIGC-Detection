from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import convolve


ORIENTATIONS: dict[str, tuple[int, int]] = {
    "x": (0, 1),
    "y": (1, 0),
    "diag": (1, 1),
    "anti": (1, -1),
}


@dataclass(frozen=True)
class FeatureConfig:
    window_size: int = 64
    stride: int = 16
    max_windows: int = 16
    periods: tuple[int, ...] = (2, 4, 8, 16)
    control_separations: tuple[int, ...] = (6, 10)
    radial_min: float = 0.08
    radial_max: float = 0.48
    eps: float = 1e-8

    def validate(self) -> None:
        if self.window_size <= 0 or self.stride <= 0:
            raise ValueError("window_size and stride must be positive")
        if self.max_windows < 2:
            raise ValueError("max_windows must be at least two")
        for period in self.periods:
            if self.window_size % (2 * period) != 0:
                raise ValueError(
                    f"window_size={self.window_size} must be divisible by "
                    f"2*period={2 * period}"
                )
        for separation in self.control_separations:
            if separation % 2:
                raise ValueError("control separations must be even")


def laplacian_residual(image: np.ndarray) -> np.ndarray:
    kernel = np.asarray(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        dtype=np.float32,
    )
    channels = [
        convolve(image[:, :, c], kernel, mode="reflect")
        for c in range(image.shape[2])
    ]
    return np.stack(channels, axis=-1).astype(np.float32, copy=False)


def _window_origins(
    height: int,
    width: int,
    size: int,
    stride: int,
    maximum: int,
) -> list[tuple[int, int]]:
    ys = list(range(0, height - size + 1, stride))
    xs = list(range(0, width - size + 1, stride))
    origins = [(y, x) for y in ys for x in xs]
    if len(origins) <= maximum:
        return origins
    indices = np.linspace(0, len(origins) - 1, maximum, dtype=int)
    return [origins[index] for index in indices]


def residual_fft_windows(
    residual: np.ndarray,
    config: FeatureConfig,
) -> np.ndarray:
    height, width = residual.shape[:2]
    origins = _window_origins(
        height,
        width,
        config.window_size,
        config.stride,
        config.max_windows,
    )
    if len(origins) < 2:
        raise ValueError(
            f"Image {width}x{height} is too small for at least two "
            f"{config.window_size}x{config.window_size} windows"
        )
    taper_1d = np.hanning(config.window_size).astype(np.float32)
    taper = taper_1d[:, None] * taper_1d[None, :]
    taper = taper / np.sqrt(np.mean(taper**2))
    patches = []
    for y, x in origins:
        patch = residual[
            y: y + config.window_size,
            x: x + config.window_size,
            :,
        ].copy()
        patch -= patch.mean(axis=(0, 1), keepdims=True)
        patch *= taper[:, :, None]
        patches.append(np.fft.fft2(patch, axes=(0, 1), norm="ortho"))
    return np.stack(patches, axis=0)


def _frequency_mask(config: FeatureConfig) -> np.ndarray:
    frequency = np.fft.fftfreq(config.window_size)
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    radius = np.sqrt(fx**2 + fy**2)
    return (radius >= config.radial_min) & (radius <= config.radial_max)


def cyclic_coherence(
    fft_windows: np.ndarray,
    half_shift: tuple[int, int],
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return complex cyclic spectrum and magnitude-squared coherence.

    ``half_shift`` is alpha/2 in DFT-bin units. The full cyclic-frequency
    separation is therefore twice this value.
    """
    dy, dx = half_shift
    plus = np.roll(fft_windows, shift=(-dy, -dx), axis=(1, 2))
    minus = np.roll(fft_windows, shift=(dy, dx), axis=(1, 2))
    cyclic = np.mean(plus * np.conj(minus), axis=0)
    power_plus = np.mean(np.abs(plus) ** 2, axis=0)
    power_minus = np.mean(np.abs(minus) ** 2, axis=0)
    coherence2 = np.abs(cyclic) ** 2 / (power_plus * power_minus + eps)
    return cyclic, np.clip(coherence2.real, 0.0, 1.0)


def _alpha_bank(config: FeatureConfig) -> list[tuple[str, int, int, str]]:
    bank: list[tuple[str, int, int, str]] = []
    for period in config.periods:
        separation = config.window_size // period
        half = separation // 2
        for orientation, (uy, ux) in ORIENTATIONS.items():
            bank.append(
                (f"p{period}_{orientation}", half * uy, half * ux, "arch")
            )
    for separation in config.control_separations:
        half = separation // 2
        approximate_period = config.window_size / separation
        for orientation, (uy, ux) in ORIENTATIONS.items():
            bank.append(
                (
                    f"ctrl{approximate_period:.2f}_{orientation}",
                    half * uy,
                    half * ux,
                    "control",
                )
            )
    return bank


def _cyclic_features(
    fft_windows: np.ndarray,
    config: FeatureConfig,
) -> dict[str, float]:
    mask = _frequency_mask(config)
    output: dict[str, float] = {}
    channel_names = ("r", "g", "b")
    for tag, dy, dx, bank_type in _alpha_bank(config):
        cyclic, coherence2 = cyclic_coherence(
            fft_windows,
            (dy, dx),
            eps=config.eps,
        )
        channel_q90: list[float] = []
        for channel, name in enumerate(channel_names):
            values = coherence2[:, :, channel][mask]
            prefix = f"cyc_{bank_type}_{tag}_{name}"
            output[f"{prefix}_mean"] = float(np.mean(values))
            q90 = float(np.quantile(values, 0.90))
            output[f"{prefix}_q90"] = q90
            channel_q90.append(q90)
        output[f"cyc_{bank_type}_{tag}_rgb_q90mean"] = float(
            np.mean(channel_q90)
        )

        phase_vectors: list[complex] = []
        for first, second in combinations(range(3), 2):
            cross = cyclic[:, :, first] * np.conj(cyclic[:, :, second])
            phase_unit = cross / np.maximum(np.abs(cross), config.eps)
            weights = np.sqrt(
                coherence2[:, :, first] * coherence2[:, :, second]
            )
            weights = weights[mask]
            phase_unit = phase_unit[mask]
            vector = np.sum(weights * phase_unit) / (
                np.sum(weights) + config.eps
            )
            pair = channel_names[first] + channel_names[second]
            prefix = f"phase_{bank_type}_{tag}_{pair}"
            output[f"{prefix}_cos"] = float(np.real(vector))
            output[f"{prefix}_sin"] = float(np.imag(vector))
            output[f"{prefix}_rho"] = float(np.abs(vector))
            phase_vectors.append(vector)
        output[f"phase_{bank_type}_{tag}_rho_mean"] = float(
            np.mean(np.abs(phase_vectors))
        )
    return output


def cycle_bank_from_fft(
    fft_windows: np.ndarray,
    config: FeatureConfig,
    separations: tuple[int, ...],
) -> dict[str, float]:
    """Compute the frozen RGB-q90 cycle statistic for even-bin separations."""
    mask = _frequency_mask(config)
    output: dict[str, float] = {}
    for separation in separations:
        if separation <= 0 or separation > config.window_size // 2:
            raise ValueError(
                f"separation must be in [2, {config.window_size // 2}]"
            )
        if separation % 2:
            raise ValueError(
                "The symmetric estimator requires even-bin separations"
            )
        half = separation // 2
        for orientation, (uy, ux) in ORIENTATIONS.items():
            _, coherence2 = cyclic_coherence(
                fft_windows,
                (half * uy, half * ux),
                eps=config.eps,
            )
            channel_q90 = [
                float(np.quantile(coherence2[:, :, channel][mask], 0.90))
                for channel in range(3)
            ]
            output[f"cycle_sep{separation}_{orientation}"] = float(
                np.mean(channel_q90)
            )
    return output


def extract_cycle_universe(
    image: np.ndarray,
    config: FeatureConfig,
    separations: tuple[int, ...],
) -> dict[str, float]:
    """Extract only the frozen cycle bank, avoiding unrelated features."""
    config.validate()
    residual = laplacian_residual(image)
    fft_windows = residual_fft_windows(residual, config)
    return cycle_bank_from_fft(fft_windows, config, separations)


def extract_cycle_and_psd(
    image: np.ndarray,
    config: FeatureConfig,
    separations: tuple[int, ...],
) -> dict[str, float]:
    """Extract a specified cycle bank and the frozen PSD summaries once."""
    config.validate()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {image.shape}")
    residual = laplacian_residual(image)
    fft_windows = residual_fft_windows(residual, config)
    return {
        **cycle_bank_from_fft(fft_windows, config, separations),
        **_psd_features(fft_windows),
    }


def _polyphase_features(
    residual: np.ndarray,
    scales: tuple[int, ...] = (2, 4, 8),
    eps: float = 1e-8,
) -> dict[str, float]:
    output: dict[str, float] = {}
    height, width, channels = residual.shape
    for scale in scales:
        usable_h = height - height % scale
        usable_w = width - width % scale
        blocks = residual[:usable_h, :usable_w].reshape(
            usable_h // scale,
            scale,
            usable_w // scale,
            scale,
            channels,
        )
        modes = np.fft.fft2(blocks, axes=(1, 3), norm="ortho")
        energy = np.mean(np.abs(modes) ** 2, axis=(0, 2, 4))
        total = float(np.sum(energy)) + eps
        zero = float(energy[0, 0])
        nonzero = max(total - zero, 0.0)
        probabilities = energy.ravel() / total
        entropy = -float(
            np.sum(probabilities * np.log(np.maximum(probabilities, eps)))
        ) / np.log(scale * scale)
        output[f"poly_s{scale}_nonzero_ratio"] = nonzero / total
        output[f"poly_s{scale}_entropy"] = entropy
        selected = {
            "x1": (0, 1),
            "y1": (1, 0),
            "diag1": (1, 1),
            "anti1": (1, scale - 1),
        }
        if scale % 2 == 0:
            selected.update(
                {
                    "xnyq": (0, scale // 2),
                    "ynyq": (scale // 2, 0),
                    "diagnyq": (scale // 2, scale // 2),
                }
            )
        for name, (ky, kx) in selected.items():
            output[f"poly_s{scale}_{name}_ratio"] = float(
                energy[ky, kx] / total
            )
    return output


def _psd_features(
    fft_windows: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    power = np.mean(np.abs(fft_windows) ** 2, axis=(0, 3))
    size = power.shape[0]
    frequency = np.fft.fftfreq(size)
    fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
    radius = np.sqrt(fx**2 + fy**2)
    total = float(np.sum(power)) + eps
    output: dict[str, float] = {}
    edges = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (radius >= low) & (radius < high)
        output[f"psd_{low:.1f}_{high:.1f}"] = float(
            np.sum(power[mask]) / total
        )
    axial = (
        ((np.abs(fx) > 0.40) & (np.abs(fy) < 0.03))
        | ((np.abs(fy) > 0.40) & (np.abs(fx) < 0.03))
    )
    output["psd_axial_nyquist"] = float(np.sum(power[axial]) / total)
    return output


def _neighbor_features(
    residual: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    centered = residual - residual.mean(axis=(0, 1), keepdims=True)
    variance = np.mean(centered**2, axis=(0, 1))

    def normalized_correlation(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        numerator = np.mean(first * second, axis=(0, 1))
        return float(np.mean(numerator / (variance + eps)))

    return {
        "neighbor_residual_var": float(np.mean(variance)),
        "neighbor_corr_x1": normalized_correlation(
            centered[:, :-1], centered[:, 1:]
        ),
        "neighbor_corr_y1": normalized_correlation(
            centered[:-1, :], centered[1:, :]
        ),
        "neighbor_corr_diag1": normalized_correlation(
            centered[:-1, :-1], centered[1:, 1:]
        ),
        "neighbor_corr_x2": normalized_correlation(
            centered[:, :-2], centered[:, 2:]
        ),
        "neighbor_corr_y2": normalized_correlation(
            centered[:-2, :], centered[2:, :]
        ),
    }


def extract_features(
    image: np.ndarray,
    config: FeatureConfig,
) -> dict[str, float]:
    config.validate()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {image.shape}")
    residual = laplacian_residual(image)
    fft_windows = residual_fft_windows(residual, config)
    features: dict[str, float] = {
        "residual_abs_mean": float(np.mean(np.abs(residual))),
        "n_windows": float(fft_windows.shape[0]),
    }
    features.update(_cyclic_features(fft_windows, config))
    features.update(_polyphase_features(residual))
    features.update(_psd_features(fft_windows))
    features.update(_neighbor_features(residual))
    return features
