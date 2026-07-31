"""Reusable real-reference conditional tail scan (CITS) primitives.

The module deliberately separates predictor inference from reference fitting.  A
caller may therefore build all references from registered real images before any
other image population is opened.  The detector uses raw signed prediction
errors, a single frozen real-only MAD normalization, non-overlapping 16x16 patch
energies, context-stratified Ledoit-Wolf distances, empirical upper-tail p-values,
and a one-sided Berk-Jones scan.
"""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class TailScanConfig:
    subbands: int = 9
    border: int = 32
    patch_size: int = 16
    context_bins: int = 4
    epsilon: float = 1e-8
    squared_residual_clip: float = 16.0
    mad_floor: float = 1e-6
    mad_max_pixels_per_subband: int | None = 1_000_000
    min_fit_patches_per_bin: int = 2
    min_calibration_patches_per_bin: int = 2
    scan_pvalue_max: float = 0.1

    def validate(self) -> None:
        if self.subbands != 9:
            raise ValueError("CITS is frozen to nine SWT detail subbands")
        if self.border < 0 or self.patch_size <= 0:
            raise ValueError("border must be nonnegative and patch_size positive")
        if self.context_bins < 1:
            raise ValueError("context_bins must be positive")
        if self.epsilon <= 0.0 or self.squared_residual_clip <= 0.0:
            raise ValueError("epsilon and squared_residual_clip must be positive")
        if self.mad_floor <= 0.0:
            raise ValueError("mad_floor must be positive")
        if self.mad_max_pixels_per_subband is not None:
            if self.mad_max_pixels_per_subband < 2:
                raise ValueError("MAD pixel cap must be at least two")
        if self.min_fit_patches_per_bin < 2:
            raise ValueError("LedoitWolf needs at least two fit patches per bin")
        if self.min_calibration_patches_per_bin < 1:
            raise ValueError("calibration bins cannot be empty")
        if not 0.0 < self.scan_pvalue_max <= 1.0:
            raise ValueError("scan_pvalue_max must be in (0, 1]")


@dataclass(frozen=True)
class FixedRealMAD:
    """Frozen center and Gaussian-consistent MAD scale for nine subbands."""

    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        if center.shape != (9,) or scale.shape != (9,):
            raise ValueError("MAD center and scale must each have shape (9,)")
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
            raise ValueError("MAD parameters must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("MAD scales must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)

    def transform(self, residual_maps: np.ndarray) -> np.ndarray:
        values = _validate_maps(residual_maps, "residual_maps")
        return (
            values.astype(np.float64, copy=False)
            - self.center[:, None, None]
        ) / self.scale[:, None, None]


@dataclass(frozen=True)
class ResidualMapSample:
    """One image's signed residual and exogenous predictor-context maps."""

    residual_maps: np.ndarray
    context_maps: np.ndarray
    already_cropped: bool = False

    def __post_init__(self) -> None:
        residual = _validate_maps(self.residual_maps, "residual_maps")
        context = np.asarray(self.context_maps)
        if context.ndim != 3 or context.shape[0] != 9:
            raise ValueError("context_maps must have shape (9,H,W)")
        if context.shape[-2:] != residual.shape[-2:]:
            raise ValueError("residual and context maps must have equal spatial shape")
        if not np.all(np.isfinite(context)):
            raise ValueError("context_maps contain non-finite values")
        object.__setattr__(self, "residual_maps", residual)
        object.__setattr__(self, "context_maps", context)


@dataclass(frozen=True)
class PatchFeatureSet:
    energy: np.ndarray
    context: np.ndarray

    def __post_init__(self) -> None:
        energy = np.asarray(self.energy, dtype=np.float64)
        context = np.asarray(self.context, dtype=np.float64)
        if energy.ndim != 2 or energy.shape[1] != 9:
            raise ValueError("energy must have shape (patches, 9)")
        if context.shape != (len(energy),):
            raise ValueError("context must have one scalar per patch")
        if len(energy) == 0:
            raise ValueError("feature set cannot be empty")
        if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(context)):
            raise ValueError("patch features must be finite")
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "context", context)


@dataclass(frozen=True)
class _BinReference:
    location: np.ndarray
    precision: np.ndarray
    sorted_calibration_distances: np.ndarray


@dataclass(frozen=True)
class SourceReference:
    context_edges: np.ndarray
    bins: tuple[_BinReference, ...]


@dataclass(frozen=True)
class TailScanResult:
    score: float
    best_matching_source: str
    source_scores: dict[str, float]
    source_patch_pvalues: dict[str, np.ndarray]


@dataclass(frozen=True)
class LoadedFullMapPredictor:
    model: object
    device: object
    subband_names: tuple[str, ...]
    source_start: int
    evaluation_border: int
    protocol_sha256: str


def _validate_maps(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 3 or array.shape[0] != 9:
        raise ValueError(f"{name} must have shape (9,H,W)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contain non-finite values")
    return array


def _crop(values: np.ndarray, border: int, already_cropped: bool) -> np.ndarray:
    if already_cropped or border == 0:
        return values
    if values.shape[-2] <= 2 * border or values.shape[-1] <= 2 * border:
        raise ValueError("border removes the entire map")
    return values[..., border:-border, border:-border]


def _patch_view(values: np.ndarray, patch_size: int) -> np.ndarray:
    channels, height, width = values.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"cropped map {height}x{width} is not divisible by patch_size={patch_size}"
        )
    rows = height // patch_size
    columns = width // patch_size
    return (
        values.reshape(channels, rows, patch_size, columns, patch_size)
        .transpose(1, 3, 0, 2, 4)
        .reshape(rows * columns, channels, patch_size * patch_size)
    )


def _offset_and_trim(
    values: np.ndarray,
    patch_size: int,
    offset: tuple[int, int],
) -> np.ndarray:
    if len(offset) != 2:
        raise ValueError("offset must contain (dy, dx)")
    dy, dx = (int(value) for value in offset)
    if dy < 0 or dx < 0 or dy >= patch_size or dx >= patch_size:
        raise ValueError("offset coordinates must be in [0, patch_size)")
    shifted = values[..., dy:, dx:]
    height = (shifted.shape[-2] // patch_size) * patch_size
    width = (shifted.shape[-1] // patch_size) * patch_size
    if height == 0 or width == 0:
        raise ValueError("offset leaves no complete patch")
    return shifted[..., :height, :width]


def fit_fixed_real_mad(
    samples: Sequence[ResidualMapSample],
    config: TailScanConfig = TailScanConfig(),
) -> FixedRealMAD:
    """Fit one deterministic real-only MAD transform shared by all sources.

    The optional cap bounds memory for large registrations.  When active, each
    image contributes the same deterministic, evenly spaced pixel quota.
    """

    config.validate()
    if not samples:
        raise ValueError("at least one registered real fit sample is required")
    cap = config.mad_max_pixels_per_subband
    quota = None if cap is None else max(2, cap // len(samples))
    rows: list[list[np.ndarray]] = [[] for _ in range(9)]
    for sample in samples:
        residual = _crop(
            sample.residual_maps, config.border, sample.already_cropped
        ).astype(np.float64, copy=False)
        for subband in range(9):
            flat = residual[subband].reshape(-1)
            if quota is not None and len(flat) > quota:
                indices = np.linspace(0, len(flat) - 1, quota, dtype=np.int64)
                flat = flat[indices]
            rows[subband].append(flat)
    center = np.empty(9, dtype=np.float64)
    scale = np.empty(9, dtype=np.float64)
    for subband, pieces in enumerate(rows):
        values = np.concatenate(pieces)
        center[subband] = np.median(values)
        mad = np.median(np.abs(values - center[subband]))
        scale[subband] = max(1.4826 * float(mad), config.mad_floor)
    return FixedRealMAD(center=center, scale=scale)


def extract_patch_features(
    sample: ResidualMapSample,
    normalizer: FixedRealMAD,
    config: TailScanConfig = TailScanConfig(),
    offset: tuple[int, int] = (0, 0),
) -> PatchFeatureSet:
    """Create 9-D clipped log-energy vectors and one context value per patch.

    Context is the log local first-difference energy of the three unique SWT
    approximation levels at context-map indices 0, 3, and 6.
    """

    config.validate()
    residual = _crop(
        sample.residual_maps, config.border, sample.already_cropped
    )
    context = _crop(sample.context_maps, config.border, sample.already_cropped)
    residual = _offset_and_trim(residual, config.patch_size, offset)
    context = _offset_and_trim(context, config.patch_size, offset)
    standardized = normalizer.transform(residual)
    residual_patches = _patch_view(standardized, config.patch_size)
    squared = np.minimum(residual_patches**2, config.squared_residual_clip)
    energy = np.log(config.epsilon + np.mean(squared, axis=2))

    context_patches = _patch_view(
        context[[0, 3, 6]].astype(np.float64), config.patch_size
    ).reshape(-1, 3, config.patch_size, config.patch_size)
    horizontal = np.diff(context_patches, axis=3) ** 2
    vertical = np.diff(context_patches, axis=2) ** 2
    gradient_energy = (
        np.sum(horizontal, axis=(1, 2, 3))
        + np.sum(vertical, axis=(1, 2, 3))
    ) / (horizontal.shape[1] * horizontal.shape[2] * horizontal.shape[3]
         + vertical.shape[1] * vertical.shape[2] * vertical.shape[3])
    context_value = np.log(config.epsilon + gradient_energy)
    return PatchFeatureSet(energy=energy, context=context_value)


def empirical_upper_tail_pvalues(
    query: np.ndarray, sorted_calibration: np.ndarray
) -> np.ndarray:
    """Add-one-smoothed empirical upper-tail p-values, with ties included."""

    query = np.asarray(query, dtype=np.float64)
    calibration = np.asarray(sorted_calibration, dtype=np.float64)
    if query.ndim != 1 or calibration.ndim != 1 or len(calibration) == 0:
        raise ValueError("query and nonempty calibration must be one-dimensional")
    if not np.all(np.diff(calibration) >= 0.0):
        raise ValueError("calibration values must be sorted ascending")
    count_greater_or_equal = len(calibration) - np.searchsorted(
        calibration, query, side="left"
    )
    return (1.0 + count_greater_or_equal) / (len(calibration) + 1.0)


def berk_jones_scan(
    pvalues: np.ndarray, scan_pvalue_max: float = 0.1
) -> float:
    """One-sided Berk-Jones scan statistic for an excess of small p-values."""

    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("pvalues must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0) or np.any(values > 1.0):
        raise ValueError("pvalues must be finite and in (0, 1]")
    if not 0.0 < scan_pvalue_max <= 1.0:
        raise ValueError("scan_pvalue_max must be in (0, 1]")
    ordered = np.sort(values)
    count = len(ordered)
    best = 0.0
    tiny = np.finfo(np.float64).tiny
    almost_one = np.nextafter(1.0, 0.0)
    for index in range(1, count + 1):
        observed = index / count
        tail = float(ordered[index - 1])
        if tail > scan_pvalue_max:
            break
        if tail >= observed:
            continue
        tail = min(max(tail, tiny), almost_one)
        complement = 0.0
        if index < count:
            complement = (count - index) * math.log(
                (1.0 - observed) / (1.0 - tail)
            )
        statistic = index * math.log(observed / tail) + complement
        best = max(best, statistic)
    return float(best)


def _combine(features: Sequence[PatchFeatureSet]) -> PatchFeatureSet:
    if not features:
        raise ValueError("each source split needs at least one image")
    return PatchFeatureSet(
        energy=np.concatenate([row.energy for row in features], axis=0),
        context=np.concatenate([row.context for row in features], axis=0),
    )


def _mahalanobis(values: np.ndarray, reference: _BinReference) -> np.ndarray:
    centered = values - reference.location
    return np.einsum("ij,jk,ik->i", centered, reference.precision, centered)


class ConditionalTailScanner:
    """Context-conditional multi-source real reference and image scorer."""

    def __init__(self, config: TailScanConfig = TailScanConfig()) -> None:
        config.validate()
        self.config = config
        self.normalizer: FixedRealMAD | None = None
        self.references: dict[str, SourceReference] = {}

    def fit_maps(
        self,
        fit_by_source: Mapping[str, Sequence[ResidualMapSample]],
        calibration_by_source: Mapping[str, Sequence[ResidualMapSample]],
        offset: tuple[int, int] = (0, 0),
    ) -> "ConditionalTailScanner":
        """Fit only from disjoint registered-real fit and calibration splits."""

        self._validate_source_sets(fit_by_source, calibration_by_source)
        all_fit = [sample for rows in fit_by_source.values() for sample in rows]
        self.normalizer = fit_fixed_real_mad(all_fit, self.config)
        fit_features = {
            source: [
                extract_patch_features(
                    sample, self.normalizer, self.config, offset=offset
                )
                for sample in samples
            ]
            for source, samples in fit_by_source.items()
        }
        calibration_features = {
            source: [
                extract_patch_features(
                    sample, self.normalizer, self.config, offset=offset
                )
                for sample in samples
            ]
            for source, samples in calibration_by_source.items()
        }
        return self.fit_features(fit_features, calibration_features)

    def fit_features(
        self,
        fit_by_source: Mapping[str, Sequence[PatchFeatureSet]],
        calibration_by_source: Mapping[str, Sequence[PatchFeatureSet]],
    ) -> "ConditionalTailScanner":
        self._validate_source_sets(fit_by_source, calibration_by_source)
        fit = {source: _combine(rows) for source, rows in fit_by_source.items()}
        calibration = {
            source: _combine(rows) for source, rows in calibration_by_source.items()
        }
        references: dict[str, SourceReference] = {}
        for source in sorted(fit):
            if self.config.context_bins == 1:
                edges = np.empty(0, dtype=np.float64)
            else:
                probabilities = (
                    np.arange(1, self.config.context_bins)
                    / self.config.context_bins
                )
                edges = np.quantile(fit[source].context, probabilities)
                if len(np.unique(edges)) != len(edges):
                    raise ValueError(
                        f"source {source!r} context quantiles do not define "
                        "distinct bins"
                    )
            fit_bins = np.searchsorted(edges, fit[source].context, side="right")
            calibration_bins = np.searchsorted(
                edges, calibration[source].context, side="right"
            )
            bins: list[_BinReference] = []
            for bin_index in range(self.config.context_bins):
                fit_values = fit[source].energy[fit_bins == bin_index]
                calibration_values = calibration[source].energy[
                    calibration_bins == bin_index
                ]
                if len(fit_values) < self.config.min_fit_patches_per_bin:
                    raise ValueError(
                        f"source {source!r} bin {bin_index} has only "
                        f"{len(fit_values)} fit patches"
                    )
                if len(calibration_values) < self.config.min_calibration_patches_per_bin:
                    raise ValueError(
                        f"source {source!r} bin {bin_index} has only "
                        f"{len(calibration_values)} calibration patches"
                    )
                location = np.median(fit_values, axis=0)
                estimator = LedoitWolf(assume_centered=True).fit(
                    fit_values - location
                )
                provisional = _BinReference(
                    location=location.astype(np.float64),
                    precision=estimator.precision_.astype(np.float64),
                    sorted_calibration_distances=np.empty(0, dtype=np.float64),
                )
                distances = np.sort(_mahalanobis(calibration_values, provisional))
                bins.append(
                    _BinReference(
                        location=provisional.location,
                        precision=provisional.precision,
                        sorted_calibration_distances=distances,
                    )
                )
            references[source] = SourceReference(
                context_edges=edges.astype(np.float64),
                bins=tuple(bins),
            )
        self.references = references
        return self

    @staticmethod
    def _validate_source_sets(left: Mapping[str, Sequence[object]], right: Mapping[str, Sequence[object]]) -> None:
        if not left or set(left) != set(right):
            raise ValueError("fit and calibration must contain the same nonempty source set")
        if any(not source for source in left):
            raise ValueError("source names cannot be empty")

    def score_maps(
        self,
        sample: ResidualMapSample,
        offset: tuple[int, int] = (0, 0),
    ) -> TailScanResult:
        if self.normalizer is None:
            raise RuntimeError("score_maps requires a scanner fitted with fit_maps")
        return self.score_features(
            extract_patch_features(
                sample, self.normalizer, self.config, offset=offset
            )
        )

    def clone_recalibrated(
        self,
        calibration_by_source: Mapping[str, Sequence[PatchFeatureSet]],
    ) -> "ConditionalTailScanner":
        """Clone frozen density references and replace only empirical pools.

        This is the offset-calibration operation: context edges, coordinate
        medians, and Ledoit-Wolf precision matrices remain bitwise unchanged.
        """

        if not self.references:
            raise RuntimeError("scanner has not been fitted")
        if set(calibration_by_source) != set(self.references):
            raise ValueError("calibration sources differ from frozen references")
        calibration = {
            source: _combine(rows)
            for source, rows in calibration_by_source.items()
        }
        clone = ConditionalTailScanner(self.config)
        clone.normalizer = self.normalizer
        references: dict[str, SourceReference] = {}
        for source, reference in self.references.items():
            values = calibration[source]
            bin_ids = np.searchsorted(
                reference.context_edges, values.context, side="right"
            )
            bins: list[_BinReference] = []
            for bin_index, frozen in enumerate(reference.bins):
                selected = values.energy[bin_ids == bin_index]
                if len(selected) < self.config.min_calibration_patches_per_bin:
                    raise ValueError(
                        f"source {source!r} bin {bin_index} has only "
                        f"{len(selected)} offset calibration patches"
                    )
                bins.append(
                    _BinReference(
                        location=frozen.location.copy(),
                        precision=frozen.precision.copy(),
                        sorted_calibration_distances=np.sort(
                            _mahalanobis(selected, frozen)
                        ),
                    )
                )
            references[source] = SourceReference(
                context_edges=reference.context_edges.copy(),
                bins=tuple(bins),
            )
        clone.references = references
        return clone

    def recalibrate_offset(
        self,
        calibration_by_source: Mapping[str, Sequence[PatchFeatureSet]],
    ) -> "ConditionalTailScanner":
        """Alias emphasizing that offset recalibration returns a new scanner."""

        return self.clone_recalibrated(calibration_by_source)

    def score_features(self, features: PatchFeatureSet) -> TailScanResult:
        if not self.references:
            raise RuntimeError("scanner has not been fitted")
        source_scores: dict[str, float] = {}
        source_pvalues: dict[str, np.ndarray] = {}
        for source, reference in self.references.items():
            bin_ids = np.searchsorted(
                reference.context_edges, features.context, side="right"
            )
            pvalues = np.empty(len(features.energy), dtype=np.float64)
            for bin_index, bin_reference in enumerate(reference.bins):
                selected = bin_ids == bin_index
                if not np.any(selected):
                    continue
                distances = _mahalanobis(features.energy[selected], bin_reference)
                pvalues[selected] = empirical_upper_tail_pvalues(
                    distances, bin_reference.sorted_calibration_distances
                )
            source_pvalues[source] = pvalues
            source_scores[source] = berk_jones_scan(
                pvalues, self.config.scan_pvalue_max
            )
        best_source = min(source_scores, key=lambda source: (source_scores[source], source))
        return TailScanResult(
            score=source_scores[best_source],
            best_matching_source=best_source,
            source_scores=source_scores,
            source_patch_pvalues=source_pvalues,
        )


def load_full_map_predictor_checkpoint(
    checkpoint_path: str | Path,
    project_root: str | Path,
    device: str = "cpu",
) -> LoadedFullMapPredictor:
    """Safely load the V3-class/V4-data full-map checkpoint.

    Only tensor/primitive checkpoint content is accepted through
    ``torch.load(..., weights_only=True)``.  ``project_root`` is used solely to
    import the existing ``cyclo_pilot`` model definition.
    """

    import torch

    root = str(Path(project_root).resolve())
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        module = importlib.import_module("cyclo_pilot.csd_full_v3")
    finally:
        if added:
            sys.path.remove(root)
    payload = torch.load(
        Path(checkpoint_path), map_location="cpu", weights_only=True
    )
    required = {
        "model_state_dict",
        "model_config",
        "statistics",
        "subband_names",
        "source_start",
        "evaluation_border",
        "protocol_sha256",
    }
    if set(payload) != required:
        raise ValueError(f"checkpoint keys changed: {sorted(set(payload) ^ required)}")
    names = tuple(str(value) for value in payload["subband_names"])
    expected_names = tuple(
        f"j{level}_{orientation}"
        for level in range(1, 4)
        for orientation in ("D", "H", "V")
    )
    if names != expected_names:
        raise ValueError(f"unexpected subband order: {names}")
    statistics = payload["statistics"]
    arrays = {
        name: statistics[name].detach().cpu().numpy()
        for name in ("context_mean", "context_scale", "target_mean", "target_scale")
    }
    config = payload["model_config"]
    model = module.FullSpatialPredictor(
        **arrays,
        channels=int(config["channels"]),
        residual_blocks=int(config["residual_blocks"]),
        embedding_dimension=int(config["embedding_dimension"]),
        s_min=float(config["s_min"]),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    source_start = int(payload["source_start"])
    evaluation_border = int(payload["evaluation_border"])
    if source_start + int(model.receptive_radius) != evaluation_border:
        raise ValueError("checkpoint source border and model radius do not make border 32")
    torch_device = torch.device(device)
    model.to(torch_device).eval()
    return LoadedFullMapPredictor(
        model=model,
        device=torch_device,
        subband_names=names,
        source_start=source_start,
        evaluation_border=evaluation_border,
        protocol_sha256=str(payload["protocol_sha256"]),
    )


def predict_signed_residual_maps(
    luma: np.ndarray,
    predictor: LoadedFullMapPredictor,
) -> ResidualMapSample:
    """Run the frozen predictor on an in-memory luma image, reading no files.

    The returned residual is ``detail - predicted_mean``.  Predicted conditional
    scales are intentionally discarded because CITS uses the frozen real MAD.
    """

    import torch

    values = np.asarray(luma, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("luma must be a square two-dimensional array")
    csd = importlib.import_module("cyclo_pilot.csd")
    wavelet_config = csd.CSDPatchConfig(resolution=values.shape[0])
    bands = csd.swt_subbands(values, wavelet_config)
    names = tuple(row[0] for row in bands)
    if names != predictor.subband_names:
        raise ValueError("runtime SWT subband order differs from checkpoint")
    start = predictor.source_start
    stop = values.shape[0] - start
    contexts = np.stack(
        [row[1][start:stop, start:stop] for row in bands]
    ).astype(np.float32)
    targets = np.stack(
        [row[2][start:stop, start:stop] for row in bands]
    ).astype(np.float32)
    context_tensor = torch.from_numpy(contexts[:, None]).to(predictor.device)
    subband_tensor = torch.arange(9, dtype=torch.int64, device=predictor.device)
    with torch.inference_mode():
        predicted_mean, _ = predictor.model(context_tensor, subband_tensor)
    radius = int(predictor.model.receptive_radius)
    valid = np.s_[..., radius:-radius, radius:-radius]
    prediction = predicted_mean[valid].float().cpu().numpy()
    target = targets[valid].astype(np.float32, copy=False)
    full_context = np.stack(
        [
            row[1][
                predictor.evaluation_border:-predictor.evaluation_border,
                predictor.evaluation_border:-predictor.evaluation_border,
            ]
            for row in bands
        ]
    ).astype(np.float32)
    if prediction.shape != target.shape or prediction.shape != full_context.shape:
        raise RuntimeError("predictor output is not aligned to evaluation border")
    return ResidualMapSample(
        residual_maps=target - prediction,
        context_maps=full_context,
        already_cropped=True,
    )
