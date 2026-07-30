from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import pi
from typing import Iterable

import numpy as np
import torch


ORIENTATIONS: dict[str, tuple[int, int]] = {
    "x": (0, 1),
    "y": (1, 0),
    "diag": (1, 1),
    "anti": (1, -1),
}


@dataclass(frozen=True)
class ProbeSpec:
    channel_fraction: float
    center_y: float
    center_x: float
    orientation: str
    phase: float


def frozen_probe_specs() -> tuple[ProbeSpec, ...]:
    return (
        ProbeSpec(0.0, 0.25, 0.25, "x", 0.0),
        ProbeSpec(1.0 / 3.0, 0.25, 0.75, "y", pi / 2.0),
        ProbeSpec(2.0 / 3.0, 0.75, 0.25, "diag", pi),
        ProbeSpec(1.0, 0.75, 0.75, "anti", 3.0 * pi / 2.0),
    )


def localized_probe(
    shape: tuple[int, int, int],
    spec: ProbeSpec,
    sigma_fraction: float = 0.18,
    carrier_cycles: float = 1.0,
) -> np.ndarray:
    channels, height, width = shape
    if channels <= 0 or height <= 1 or width <= 1:
        raise ValueError("Probe shape must be CxHxW with H,W > 1")
    if spec.orientation not in ORIENTATIONS:
        raise ValueError(f"Unknown orientation: {spec.orientation}")
    channel = int(round(spec.channel_fraction * (channels - 1)))
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    dy, dx = ORIENTATIONS[spec.orientation]
    envelope = np.exp(
        -(
            (y - spec.center_y) ** 2
            + (x - spec.center_x) ** 2
        )
        / (2.0 * sigma_fraction**2)
    )
    carrier = np.cos(
        2.0 * np.pi * carrier_cycles * (dy * y + dx * x)
        + spec.phase
    )
    probe = np.zeros((channels, height, width), dtype=np.float32)
    probe[channel] = envelope * carrier
    rms = float(np.sqrt(np.mean(probe**2)))
    if rms <= 1e-8:
        raise ValueError("Degenerate probe")
    return probe / rms


def response_power(response: np.ndarray) -> np.ndarray:
    """Return a normalized, shifted 2-D power map from CxHxW response."""
    if response.ndim != 3:
        raise ValueError("response must have shape CxHxW")
    _, height, width = response.shape
    taper = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    spectrum = np.fft.fftshift(
        np.fft.fft2(response * taper[None], axes=(-2, -1)),
        axes=(-2, -1),
    )
    power = np.mean(np.abs(spectrum) ** 2, axis=0)
    return power / max(float(power.sum()), 1e-20)


def candidate_key(separation: int, orientation: str) -> str:
    return f"sep{separation}_{orientation}"


def candidate_readout(
    power: np.ndarray,
    separations: Iterable[int],
    radius: int = 1,
) -> dict[str, float]:
    height, width = power.shape
    center_y, center_x = height // 2, width // 2
    values: dict[str, float] = {}
    for separation in separations:
        normalized = separation / 64.0
        for orientation, (dy, dx) in ORIENTATIONS.items():
            y = center_y + int(round(normalized * height * dy))
            x = center_x + int(round(normalized * width * dx))
            y0, y1 = max(0, y - radius), min(height, y + radius + 1)
            x0, x1 = max(0, x - radius), min(width, x + radius + 1)
            values[candidate_key(separation, orientation)] = float(
                power[y0:y1, x0:x1].mean()
            )
    return values


def stable_frequency_family(
    rows: list[dict[str, object]],
    epsilons: Iterable[float],
    top_fraction: float,
    probability_threshold: float,
) -> tuple[dict[str, list[str]], list[str]]:
    by_epsilon: dict[str, list[str]] = {}
    for epsilon in epsilons:
        subset = [
            row for row in rows
            if np.isclose(float(row["epsilon"]), float(epsilon))
        ]
        if not subset:
            raise ValueError(f"No rows for epsilon={epsilon}")
        keys = sorted(
            key.removeprefix("value_")
            for key in subset[0]
            if key.startswith("value_")
        )
        top_count = max(1, int(np.ceil(top_fraction * len(keys))))
        counts = dict.fromkeys(keys, 0)
        for row in subset:
            ranking = sorted(
                keys,
                key=lambda key: float(row[f"value_{key}"]),
                reverse=True,
            )
            for key in ranking[:top_count]:
                counts[key] += 1
        selected = sorted(
            key for key, count in counts.items()
            if count / len(subset) >= probability_threshold
        )
        by_epsilon[f"{float(epsilon):.6g}"] = selected
    sets = [set(values) for values in by_epsilon.values()]
    stable = sorted(set.intersection(*sets)) if sets else []
    return by_epsilon, stable


def map_correlations(
    maps_by_epsilon: dict[float, np.ndarray],
) -> dict[str, float]:
    output: dict[str, float] = {}
    for first, second in combinations(sorted(maps_by_epsilon), 2):
        a = maps_by_epsilon[first].ravel()
        b = maps_by_epsilon[second].ravel()
        correlation = float(np.corrcoef(a, b)[0, 1])
        output[f"{first:.6g}_vs_{second:.6g}"] = correlation
    return output


def family_jaccards(
    families: dict[str, list[str]],
) -> dict[str, float]:
    output: dict[str, float] = {}
    for first, second in combinations(sorted(families), 2):
        a, b = set(families[first]), set(families[second])
        union = a | b
        output[f"{first}_vs_{second}"] = (
            float(len(a & b) / len(union)) if union else 1.0
        )
    return output


def stage_module(decoder: torch.nn.Module, name: str) -> torch.nn.Module:
    if name == "mid_block":
        return decoder.mid_block
    if name.startswith("up_blocks."):
        return decoder.up_blocks[int(name.rsplit(".", 1)[1])]
    raise KeyError(name)
