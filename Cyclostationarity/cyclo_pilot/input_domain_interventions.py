"""Auditable input-domain multiscale interventions for CIMC experiments.

The operators in this module act on an image *before* any SWT, conditional
predictor, or innovation calculation.  They deliberately have no dependency on
``mu``, ``s``, ``q``, or a detector score.

The default transform is a shift-stable undecimated Gaussian--Laplacian
pyramid.  It uses a fixed 5-tap binomial kernel at dyadically increasing
dilations, never downsamples, and reconstructs exactly by the telescoping
identity ``image = sum(bands) + final_low``.  Periodic/wrap padding is forbidden.

A critically sampled orthonormal Haar pyramid is retained only as a numerical
control.  It has perfect reconstruction and Parseval energy on an aligned
lattice, but its 2x2 sampling phase can create checkerboard responses; it is
therefore explicitly not the default mechanism.

Two interventions are exposed:

``suppress_fine_scale``
    Apply the registered ``(1-lambda, 1-lambda/2, 1)`` fine/mid/coarse profile.

``amplify_fine_scale``
    Apply the symmetric excess profile only as a sign sanity check.

``redistribute_cross_scale_energy``
    Rotate the finest and middle bands with the same local 2x2 orthogonal
    matrix, preserving their squared energy at every channel and pixel.

Registered band-energy conservation and reconstructed-image energy are reported
separately.  The undecimated Laplacian bands are redundant, so their registered
energy metric is not claimed to be Parseval image energy.

Default mechanism outputs use a smooth range-preserving composition on the raw
response.  It maps valid unit-range inputs back to ``[0, 1]`` without hard
clipping.  Supplying ``clip_range`` is retained only as an explicitly ineligible
numeric control.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


DEFAULT_TRANSFORM_NAME = "undecimated_binomial_laplacian_v1"
HAAR_NUMERIC_CONTROL_NAME = "critically_sampled_haar_numeric_control_v1"
# Compatibility alias: TRANSFORM_NAME now identifies the registered default.
TRANSFORM_NAME = DEFAULT_TRANSFORM_NAME
REPORT_VERSION = 1
SUPPORTED_BOUNDARY_MODES = frozenset({"symmetric", "reflect"})
BINOMIAL_KERNEL_5 = (
    1.0 / 16.0,
    4.0 / 16.0,
    6.0 / 16.0,
    4.0 / 16.0,
    1.0 / 16.0,
)
REGISTERED_ENERGY_DENOMINATOR_EPSILON = 1e-12
DEFAULT_GAMUT_EPSILON = 1.0 / 255.0
SYNTHETIC_PROBE_VERSION = "analytic_natural_style_v1"
SYNTHETIC_PROBE_SEED = None
SYNTHETIC_PROBE_SHAPE = (112, 120, 3)


@dataclass(frozen=True)
class PyramidLevelShape:
    """Shape and non-periodic extension used at one analysis level."""

    level: int
    input_height: int
    input_width: int
    pad_bottom: int
    pad_right: int

    @property
    def padded_height(self) -> int:
        return self.input_height + self.pad_bottom

    @property
    def padded_width(self) -> int:
        return self.input_width + self.pad_right


@dataclass(frozen=True)
class HaarPyramid:
    """Multichannel Haar coefficients with exact synthesis metadata.

    Arrays use ``(channels, height, width)`` internally.  ``details[0]`` is the
    finest level.  Each detail tuple is ``(vertical, horizontal, diagonal)``.
    """

    approximation: NDArray[np.float64]
    details: tuple[
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        ...,
    ]
    shapes: tuple[PyramidLevelShape, ...]
    original_shape: tuple[int, ...]
    original_ndim: int
    boundary: str

    @property
    def levels(self) -> int:
        return len(self.details)


@dataclass(frozen=True)
class LaplacianPyramid:
    """Shift-stable undecimated binomial Laplacian pyramid.

    All arrays use ``(channels, height, width)`` and retain the input spatial
    lattice.  ``bands[0]`` is the finest band.  The exact synthesis identity is
    ``sum(bands) + final_low``.
    """

    final_low: NDArray[np.float64]
    bands: tuple[NDArray[np.float64], ...]
    dilations: tuple[int, ...]
    original_shape: tuple[int, ...]
    original_ndim: int
    boundary: str

    @property
    def levels(self) -> int:
        return len(self.bands)


@dataclass(frozen=True)
class InterventionResult:
    """Reconstructed image and a JSON-serializable numerical audit."""

    image: NDArray[np.float64]
    report: dict[str, Any]


def _validate_image(image: ArrayLike) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    array = np.asarray(image)
    original_shape = tuple(int(value) for value in array.shape)
    if array.ndim not in (2, 3):
        raise ValueError("image must have shape (H, W) or (H, W, C)")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("both spatial dimensions must be at least two")
    if array.ndim == 3 and array.shape[2] < 1:
        raise ValueError("the image must contain at least one channel")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("image must be numeric")

    working = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(working)):
        raise ValueError("image must contain only finite values")
    if working.ndim == 2:
        working = working[np.newaxis, :, :]
    else:
        working = np.moveaxis(working, -1, 0)
    return np.ascontiguousarray(working), original_shape


def _restore_layout(
    image_chw: NDArray[np.float64], original_ndim: int
) -> NDArray[np.float64]:
    if original_ndim == 2:
        return np.ascontiguousarray(image_chw[0])
    return np.ascontiguousarray(np.moveaxis(image_chw, 0, -1))


def _validate_boundary(boundary: str) -> None:
    if boundary not in SUPPORTED_BOUNDARY_MODES:
        allowed = ", ".join(sorted(SUPPORTED_BOUNDARY_MODES))
        raise ValueError(
            f"boundary must be one of {{{allowed}}}; periodic/wrap padding is forbidden"
        )


def _validate_positive_levels(levels: int) -> int:
    if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
        raise TypeError("levels must be an integer")
    normalized = int(levels)
    if normalized < 1:
        raise ValueError("levels must be at least one")
    return normalized


def _dilated_binomial_blur(
    image: NDArray[np.float64], *, dilation: int, boundary: str
) -> NDArray[np.float64]:
    """Apply the separable 5-tap binomial filter without downsampling."""

    _validate_boundary(boundary)
    if isinstance(dilation, bool) or not isinstance(dilation, (int, np.integer)):
        raise TypeError("dilation must be an integer")
    dilation = int(dilation)
    if dilation < 1:
        raise ValueError("dilation must be positive")

    kernel = np.asarray(BINOMIAL_KERNEL_5, dtype=np.float64)
    radius = 2 * dilation
    width = image.shape[2]
    padded_x = np.pad(image, ((0, 0), (0, 0), (radius, radius)), mode=boundary)
    horizontal = np.zeros_like(image, dtype=np.float64)
    for tap, weight in enumerate(kernel):
        start = tap * dilation
        horizontal += weight * padded_x[:, :, start : start + width]

    height = image.shape[1]
    padded_y = np.pad(
        horizontal, ((0, 0), (radius, radius), (0, 0)), mode=boundary
    )
    output = np.zeros_like(horizontal, dtype=np.float64)
    for tap, weight in enumerate(kernel):
        start = tap * dilation
        output += weight * padded_y[:, start : start + height, :]
    return np.ascontiguousarray(output)


def laplacian_decompose(
    image: ArrayLike,
    *,
    levels: int = 3,
    boundary: str = "reflect",
) -> LaplacianPyramid:
    """Build the default undecimated 5-tap binomial Laplacian pyramid."""

    current, original_shape = _validate_image(image)
    levels = _validate_positive_levels(levels)
    _validate_boundary(boundary)

    bands: list[NDArray[np.float64]] = []
    dilations: list[int] = []
    for level in range(levels):
        dilation = 1 << level
        low = _dilated_binomial_blur(
            current, dilation=dilation, boundary=boundary
        )
        bands.append(np.ascontiguousarray(current - low))
        dilations.append(dilation)
        current = low

    return LaplacianPyramid(
        final_low=np.ascontiguousarray(current),
        bands=tuple(bands),
        dilations=tuple(dilations),
        original_shape=original_shape,
        original_ndim=len(original_shape),
        boundary=boundary,
    )


def laplacian_reconstruct(pyramid: LaplacianPyramid) -> NDArray[np.float64]:
    """Reconstruct exactly through the telescoping Laplacian identity."""

    if pyramid.levels < 1 or len(pyramid.dilations) != pyramid.levels:
        raise ValueError("pyramid must have matching non-empty bands and dilations")
    current = np.asarray(pyramid.final_low, dtype=np.float64).copy()
    for band in reversed(pyramid.bands):
        if band.shape != current.shape:
            raise ValueError("all undecimated bands must match the final-low shape")
        current += band
    restored = _restore_layout(np.ascontiguousarray(current), pyramid.original_ndim)
    if restored.shape != pyramid.original_shape:
        raise RuntimeError("synthesis did not recover the registered original shape")
    return restored


def _validate_transform_parameters(
    height: int, width: int, levels: int, boundary: str
) -> None:
    levels = _validate_positive_levels(levels)
    maximum_levels = int(math.floor(math.log2(min(height, width))))
    if levels > maximum_levels:
        raise ValueError(
            f"levels={levels} exceeds the supported maximum {maximum_levels} "
            f"for spatial shape {(height, width)}"
        )
    _validate_boundary(boundary)


def _haar_analysis_level(
    image: NDArray[np.float64], boundary: str, level: int
) -> tuple[
    NDArray[np.float64],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    PyramidLevelShape,
]:
    height, width = int(image.shape[1]), int(image.shape[2])
    pad_bottom, pad_right = height % 2, width % 2
    if pad_bottom or pad_right:
        image = np.pad(
            image,
            ((0, 0), (0, pad_bottom), (0, pad_right)),
            mode=boundary,
        )

    x00 = image[:, 0::2, 0::2]
    x01 = image[:, 0::2, 1::2]
    x10 = image[:, 1::2, 0::2]
    x11 = image[:, 1::2, 1::2]

    approximation = 0.5 * (x00 + x01 + x10 + x11)
    vertical = 0.5 * (x00 + x01 - x10 - x11)
    horizontal = 0.5 * (x00 - x01 + x10 - x11)
    diagonal = 0.5 * (x00 - x01 - x10 + x11)
    shape = PyramidLevelShape(
        level=level,
        input_height=height,
        input_width=width,
        pad_bottom=pad_bottom,
        pad_right=pad_right,
    )
    return approximation, (vertical, horizontal, diagonal), shape


def _haar_synthesis_level(
    approximation: NDArray[np.float64],
    details: tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
    ],
    shape: PyramidLevelShape,
) -> NDArray[np.float64]:
    vertical, horizontal, diagonal = details
    expected_shape = approximation.shape
    if any(detail.shape != expected_shape for detail in details):
        raise ValueError("all detail arrays must match the approximation shape")
    if expected_shape[1:] != (
        shape.padded_height // 2,
        shape.padded_width // 2,
    ):
        raise ValueError("coefficient shape is inconsistent with pyramid metadata")

    x00 = 0.5 * (approximation + vertical + horizontal + diagonal)
    x01 = 0.5 * (approximation + vertical - horizontal - diagonal)
    x10 = 0.5 * (approximation - vertical + horizontal - diagonal)
    x11 = 0.5 * (approximation - vertical - horizontal + diagonal)

    reconstructed = np.empty(
        (
            approximation.shape[0],
            shape.padded_height,
            shape.padded_width,
        ),
        dtype=np.float64,
    )
    reconstructed[:, 0::2, 0::2] = x00
    reconstructed[:, 0::2, 1::2] = x01
    reconstructed[:, 1::2, 0::2] = x10
    reconstructed[:, 1::2, 1::2] = x11
    return np.ascontiguousarray(
        reconstructed[:, : shape.input_height, : shape.input_width]
    )


def haar_decompose(
    image: ArrayLike,
    *,
    levels: int = 3,
    boundary: str = "symmetric",
) -> HaarPyramid:
    """Decompose an ``H x W`` or ``H x W x C`` image into a Haar pyramid."""

    current, original_shape = _validate_image(image)
    _validate_transform_parameters(current.shape[1], current.shape[2], levels, boundary)

    details: list[
        tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    ] = []
    shapes: list[PyramidLevelShape] = []
    for level in range(1, levels + 1):
        current, level_details, shape = _haar_analysis_level(
            current, boundary, level
        )
        details.append(level_details)
        shapes.append(shape)

    return HaarPyramid(
        approximation=np.ascontiguousarray(current),
        details=tuple(details),
        shapes=tuple(shapes),
        original_shape=original_shape,
        original_ndim=len(original_shape),
        boundary=boundary,
    )


def haar_reconstruct(pyramid: HaarPyramid) -> NDArray[np.float64]:
    """Synthesize an image from a :class:`HaarPyramid`."""

    if pyramid.levels < 1 or len(pyramid.shapes) != pyramid.levels:
        raise ValueError("pyramid must have matching non-empty details and shapes")
    current = np.asarray(pyramid.approximation, dtype=np.float64)
    for details, shape in zip(
        reversed(pyramid.details), reversed(pyramid.shapes), strict=True
    ):
        current = _haar_synthesis_level(current, details, shape)
    restored = _restore_layout(current, pyramid.original_ndim)
    if restored.shape != pyramid.original_shape:
        raise RuntimeError("synthesis did not recover the registered original shape")
    return restored


def detail_energy_by_level(
    pyramid: HaarPyramid | LaplacianPyramid,
) -> tuple[float, ...]:
    """Return registered squared L2 band energy (finest first)."""

    if isinstance(pyramid, HaarPyramid):
        return tuple(
            float(
                math.fsum(
                    float(np.vdot(detail.ravel(), detail.ravel()).real)
                    for detail in level_details
                )
            )
            for level_details in pyramid.details
        )
    if isinstance(pyramid, LaplacianPyramid):
        return tuple(_array_energy(band) for band in pyramid.bands)
    raise TypeError("unsupported pyramid type")


def coefficient_energy(pyramid: HaarPyramid | LaplacianPyramid) -> float:
    """Return the registered low-plus-band squared L2 energy metric.

    This is Parseval coefficient energy for aligned Haar, but only a registered
    redundant-band metric for the default undecimated Laplacian pyramid.
    """

    if isinstance(pyramid, HaarPyramid):
        low = pyramid.approximation
    elif isinstance(pyramid, LaplacianPyramid):
        low = pyramid.final_low
    else:
        raise TypeError("unsupported pyramid type")
    low_energy = _array_energy(low)
    return float(math.fsum((low_energy, *detail_energy_by_level(pyramid))))


def _copy_with_detail_scales(
    pyramid: HaarPyramid, scales: dict[int, float]
) -> HaarPyramid:
    details = []
    for level, level_details in enumerate(pyramid.details, start=1):
        factor = float(scales.get(level, 1.0))
        details.append(
            tuple(
                np.ascontiguousarray(detail * factor) for detail in level_details
            )
        )
    return replace(pyramid, details=tuple(details))


def _copy_with_band_scales(
    pyramid: LaplacianPyramid, scales: dict[int, float]
) -> LaplacianPyramid:
    bands = tuple(
        np.ascontiguousarray(band * float(scales.get(level, 1.0)))
        for level, band in enumerate(pyramid.bands, start=1)
    )
    return replace(pyramid, bands=bands)


def _relative_change(before: float, after: float) -> float | None:
    if before == 0.0:
        return 0.0 if after == 0.0 else None
    return float((after - before) / before)


def _array_energy(array: NDArray[np.float64]) -> float:
    flattened = np.asarray(array, dtype=np.float64).ravel()
    return float(np.vdot(flattened, flattened).real)


def _output_sha256(array: NDArray[np.float64]) -> str:
    canonical = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(json.dumps(list(canonical.shape), separators=(",", ":")).encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _padding_report(
    pyramid: HaarPyramid | LaplacianPyramid,
) -> list[dict[str, Any]]:
    if isinstance(pyramid, HaarPyramid):
        return [
            {
                "level": shape.level,
                "input_height": shape.input_height,
                "input_width": shape.input_width,
                "pad_bottom": shape.pad_bottom,
                "pad_right": shape.pad_right,
                "cropped_after_synthesis": bool(
                    shape.pad_bottom or shape.pad_right
                ),
            }
            for shape in pyramid.shapes
        ]
    if isinstance(pyramid, LaplacianPyramid):
        return [
            {
                "level": level,
                "extension_radius": 2 * dilation,
                "mode": pyramid.boundary,
                "cropped_after_filtering": True,
                "downsampled": False,
            }
            for level, dilation in enumerate(pyramid.dilations, start=1)
        ]
    raise TypeError("unsupported pyramid type")


def _pyramid_reconstruct(
    pyramid: HaarPyramid | LaplacianPyramid,
) -> NDArray[np.float64]:
    if isinstance(pyramid, HaarPyramid):
        return haar_reconstruct(pyramid)
    if isinstance(pyramid, LaplacianPyramid):
        return laplacian_reconstruct(pyramid)
    raise TypeError("unsupported pyramid type")


def _pyramid_transform_name(pyramid: HaarPyramid | LaplacianPyramid) -> str:
    if isinstance(pyramid, HaarPyramid):
        return HAAR_NUMERIC_CONTROL_NAME
    if isinstance(pyramid, LaplacianPyramid):
        return DEFAULT_TRANSFORM_NAME
    raise TypeError("unsupported pyramid type")


def _energy_metric_descriptor(
    pyramid: HaarPyramid | LaplacianPyramid,
) -> dict[str, Any]:
    if isinstance(pyramid, HaarPyramid):
        return {
            "name": "sum_squared_orthonormal_haar_coefficients",
            "parseval_image_energy_on_unpadded_lattice": True,
            "redundant": False,
        }
    if isinstance(pyramid, LaplacianPyramid):
        return {
            "name": "sum_squared_laplacian_bands_plus_final_low",
            "parseval_image_energy_on_unpadded_lattice": False,
            "redundant": True,
        }
    raise TypeError("unsupported pyramid type")


def _transform_parameters_descriptor(
    pyramid: HaarPyramid | LaplacianPyramid,
) -> dict[str, Any]:
    if isinstance(pyramid, HaarPyramid):
        return {
            "basis": "orthonormal_haar",
            "critical_sampling": True,
            "numeric_control_only": True,
            "levels": pyramid.levels,
            "boundary": pyramid.boundary,
            "perfect_reconstruction_identity": "orthonormal_synthesis",
        }
    if isinstance(pyramid, LaplacianPyramid):
        return {
            "basis": "undecimated_5tap_binomial_gaussian_laplacian",
            "kernel_1d": list(BINOMIAL_KERNEL_5),
            "dilations": list(pyramid.dilations),
            "critical_sampling": False,
            "numeric_control_only": False,
            "levels": pyramid.levels,
            "boundary": pyramid.boundary,
            "perfect_reconstruction_identity": "sum_bands_plus_final_low",
        }
    raise TypeError("unsupported pyramid type")


def _validate_clip_range(
    clip_range: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if clip_range is None:
        return None
    if len(clip_range) != 2:
        raise ValueError("clip_range must contain exactly (minimum, maximum)")
    lower, upper = float(clip_range[0]), float(clip_range[1])
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("clip_range must contain finite increasing bounds")
    return lower, upper


def smooth_range_preserving_compose(
    image: ArrayLike,
    raw_image: ArrayLike,
    *,
    epsilon: float = DEFAULT_GAMUT_EPSILON,
) -> NDArray[np.float64]:
    """Compose an unconstrained response smoothly into the unit image range.

    Let ``d = raw_image - image``.  Positive responses asymptotically approach
    one using the available headroom ``1-image``; negative responses approach
    zero using ``image``.  The mapping is deterministic, has exact zero-response
    identity, uses no hard clipping, and never accesses detector quantities.
    """

    base, base_shape = _validate_image(image)
    raw, raw_shape = _validate_image(raw_image)
    if raw_shape != base_shape:
        raise ValueError("image and raw_image must have identical shapes")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    minimum, maximum = float(np.min(base)), float(np.max(base))
    if minimum < 0.0 or maximum > 1.0:
        raise ValueError(
            "smooth gamut composition requires the base image to lie in [0, 1]"
        )

    response = raw - base
    positive_response = np.maximum(response, 0.0)
    negative_response = np.minimum(response, 0.0)
    positive_capacity = 1.0 - base
    positive = base + positive_capacity * (
        -np.expm1(-positive_response / (positive_capacity + epsilon))
    )
    negative = base - base * (
        -np.expm1(negative_response / (base + epsilon))
    )
    composed = np.where(response >= 0.0, positive, negative)
    tolerance = 32.0 * np.finfo(np.float64).eps
    if float(np.min(composed)) < -tolerance or float(np.max(composed)) > 1.0 + tolerance:
        raise RuntimeError("smooth gamut composition violated the unit range")
    return _restore_layout(np.ascontiguousarray(composed), len(base_shape))


def _response_summary(response: NDArray[np.float64]) -> dict[str, float]:
    flattened = np.asarray(response, dtype=np.float64).ravel()
    return {
        "l2_norm": float(np.linalg.norm(flattened)),
        "rms": float(np.sqrt(np.mean(flattened**2))),
        "mean": float(np.mean(flattened)),
        "maximum_abs": float(np.max(np.abs(flattened))),
    }


def _finalize_result(
    *,
    kind: str,
    parameters: dict[str, Any],
    original: ArrayLike,
    before: HaarPyramid | LaplacianPyramid,
    after: HaarPyramid | LaplacianPyramid,
    clip_range: tuple[float, float] | None,
    extra_audit: dict[str, Any] | None = None,
    range_mapping: str = "identity_numeric_control",
    gamut_epsilon: float = DEFAULT_GAMUT_EPSILON,
    mechanism_ray_eligible_override: bool | None = None,
    default_mechanism_override: bool | None = None,
) -> InterventionResult:
    original_array = np.asarray(original, dtype=np.float64)
    if type(before) is not type(after):
        raise TypeError("before and after pyramids must use the same transform")
    identity = _pyramid_reconstruct(before)
    preclip = _pyramid_reconstruct(after)
    reconstruction_error = identity - original_array
    if range_mapping not in {"smooth_gamut", "identity_numeric_control"}:
        raise ValueError(
            "range_mapping must be 'smooth_gamut' or 'identity_numeric_control'"
        )
    clip_bounds = _validate_clip_range(clip_range)
    if clip_bounds is not None:
        lower, upper = clip_bounds
        clipped_mask = (preclip < lower) | (preclip > upper)
        clipped_fraction = float(np.mean(clipped_mask))
        output = np.clip(preclip, lower, upper)
        effective_range_mode = "hard_clip_numeric_control"
        mechanism_ray_eligible = False
    elif range_mapping == "smooth_gamut":
        output = smooth_range_preserving_compose(
            original_array,
            preclip,
            epsilon=gamut_epsilon,
        )
        clipped_fraction = 0.0
        effective_range_mode = "smooth_gamut"
        mechanism_ray_eligible = True
    else:
        output = preclip
        clipped_fraction = 0.0
        effective_range_mode = "unbounded_identity_numeric_control"
        mechanism_ray_eligible = False
    if mechanism_ray_eligible_override is not None:
        if not isinstance(mechanism_ray_eligible_override, (bool, np.bool_)):
            raise TypeError("mechanism_ray_eligible_override must be boolean or None")
        mechanism_ray_eligible = bool(mechanism_ray_eligible_override)
    default_mechanism = isinstance(before, LaplacianPyramid)
    if default_mechanism_override is not None:
        if not isinstance(default_mechanism_override, (bool, np.bool_)):
            raise TypeError("default_mechanism_override must be boolean or None")
        default_mechanism = bool(default_mechanism_override)
    output = np.ascontiguousarray(output, dtype=np.float64)

    raw_response = preclip - original_array
    bounded_response = output - original_array
    response_distortion = bounded_response - raw_response
    raw_norm = float(np.linalg.norm(raw_response.ravel()))
    bounded_norm = float(np.linalg.norm(bounded_response.ravel()))
    distortion_norm = float(np.linalg.norm(response_distortion.ravel()))
    if raw_norm == 0.0:
        norm_retention = 1.0 if bounded_norm == 0.0 else None
        relative_distortion = 0.0 if distortion_norm == 0.0 else None
    else:
        norm_retention = bounded_norm / raw_norm
        relative_distortion = distortion_norm / raw_norm

    coefficient_before = coefficient_energy(before)
    coefficient_after = coefficient_energy(after)
    image_before = _array_energy(original_array)
    image_preclip = _array_energy(preclip)
    image_after = _array_energy(output)
    detail_before = detail_energy_by_level(before)
    detail_after = detail_energy_by_level(after)

    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "kind": kind,
        "transform": _pyramid_transform_name(before),
        "default_mechanism": default_mechanism,
        "critically_sampled_numeric_control": isinstance(before, HaarPyramid),
        "known_phase_risk": (
            "period_2_sampling_phase" if isinstance(before, HaarPyramid) else None
        ),
        "transform_parameters": _transform_parameters_descriptor(before),
        "boundary": before.boundary,
        "periodic_or_wrap_boundary": False,
        "levels": before.levels,
        "input_shape": list(original_array.shape),
        "output_shape": list(output.shape),
        "parameters": parameters,
        "padding": _padding_report(before),
        "identity_reconstruction": {
            "max_abs_error": float(np.max(np.abs(reconstruction_error))),
            "rmse": float(np.sqrt(np.mean(reconstruction_error**2))),
        },
        "coefficient_energy": {
            "metric": _energy_metric_descriptor(before),
            "before": coefficient_before,
            "after": coefficient_after,
            "absolute_change": float(coefficient_after - coefficient_before),
            "relative_change": _relative_change(coefficient_before, coefficient_after),
            "detail_by_level_before": list(detail_before),
            "detail_by_level_after": list(detail_after),
        },
        "image_energy": {
            "before": image_before,
            "after_reconstruction_before_clipping": image_preclip,
            "after": image_after,
            "relative_change_before_clipping": _relative_change(
                image_before, image_preclip
            ),
            "relative_change_after_clipping": _relative_change(
                image_before, image_after
            ),
        },
        "clipping": {
            "applied": clip_bounds is not None,
            "range": None if clip_bounds is None else list(clip_bounds),
            "fraction": clipped_fraction,
        },
        "range_composition": {
            "mode": effective_range_mode,
            "gamut_epsilon": (
                float(gamut_epsilon) if effective_range_mode == "smooth_gamut" else None
            ),
            "mechanism_ray_eligible": mechanism_ray_eligible,
            "hard_clip_fraction": (
                clipped_fraction
                if effective_range_mode == "hard_clip_numeric_control"
                else 0.0
            ),
            "raw_response": _response_summary(raw_response),
            "bounded_response": _response_summary(bounded_response),
            "bounded_norm_retention": (
                None if norm_retention is None else float(norm_retention)
            ),
            "relative_response_distortion": (
                None if relative_distortion is None else float(relative_distortion)
            ),
            "raw_period2_phase_peak": period2_phase_peak(raw_response),
            "bounded_period2_phase_peak": period2_phase_peak(bounded_response),
            "output_within_unit_interval": bool(
                float(np.min(output)) >= 0.0 and float(np.max(output)) <= 1.0
            ),
        },
        "output_range": {
            "minimum": float(np.min(output)),
            "maximum": float(np.max(output)),
        },
        "determinism": {
            "deterministic": True,
            "random_state_used": False,
            "output_sha256_float64": _output_sha256(output),
        },
    }
    if extra_audit:
        report["intervention_audit"] = extra_audit
    return InterventionResult(image=output, report=report)


def suppress_fine_scale_haar_numeric_control(
    image: ArrayLike,
    *,
    strength: float,
    levels: int = 3,
    affected_levels: Iterable[int] = (1,),
    boundary: str = "symmetric",
    clip_range: tuple[float, float] | None = None,
) -> InterventionResult:
    """Critically sampled Haar suppression retained only as a numeric control.

    ``strength`` is the removed *amplitude* fraction.  Thus a strength of
    ``0.25`` multiplies affected coefficients by ``0.75`` and their energy by
    ``0.75**2``.  Level 1 is the finest detail level.
    """

    strength = float(strength)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be finite and in [0, 1]")
    normalized_levels = tuple(sorted({int(level) for level in affected_levels}))
    if not normalized_levels:
        raise ValueError("affected_levels must not be empty")
    if any(level < 1 or level > levels for level in normalized_levels):
        raise ValueError("every affected level must lie in [1, levels]")

    before = haar_decompose(image, levels=levels, boundary=boundary)
    amplitude_factor = 1.0 - strength
    after = _copy_with_detail_scales(
        before, {level: amplitude_factor for level in normalized_levels}
    )
    before_by_level = detail_energy_by_level(before)
    after_by_level = detail_energy_by_level(after)
    removed_energy = float(
        math.fsum(
            before_by_level[level - 1] - after_by_level[level - 1]
            for level in normalized_levels
        )
    )
    return _finalize_result(
        kind="fine_scale_suppression_haar_numeric_control",
        parameters={
            "strength_amplitude_fraction": strength,
            "amplitude_factor": amplitude_factor,
            "affected_levels": list(normalized_levels),
            "clip_range": None if clip_range is None else list(clip_range),
        },
        original=image,
        before=before,
        after=after,
        clip_range=clip_range,
        extra_audit={
            "removed_detail_coefficient_energy": removed_energy,
            "energy_conserving": False,
            "registered_default_mechanism": False,
            "warning": "critically sampled 2x2 phase can create checkerboard response",
        },
    )


def redistribute_cross_scale_energy_haar_numeric_control(
    image: ArrayLike,
    *,
    fraction: float,
    source_level: int = 1,
    target_level: int = 2,
    levels: int = 3,
    boundary: str = "symmetric",
    clip_range: tuple[float, float] | None = None,
    degeneracy_epsilon: float = 1e-15,
    allow_padded_coefficient_conservation: bool = False,
) -> InterventionResult:
    """Critically sampled Haar redistribution retained as a numeric control.

    A fraction ``f`` of source detail energy is moved by multiplying the source
    coefficients by ``sqrt(1-f)`` and the target coefficients by

    ``sqrt(1 + f * E_source / E_target)``.

    Consequently, source-plus-target detail energy is conserved to numerical
    precision.  With the default strict setting, spatial dimensions must be
    divisible by ``2**levels`` so the reconstructed, unclipped image energy is
    conserved as well.  ``allow_padded_coefficient_conservation=True`` is an
    explicitly weaker diagnostic mode: it allows non-periodic boundary
    extension/cropping and claims conservation only for the stored coefficients.

    No detector output or residual statistic enters the operation.  If positive
    energy must be transferred into an exactly zero-energy target, the function
    raises instead of injecting an arbitrary synthetic pattern.
    """

    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if isinstance(source_level, bool) or isinstance(target_level, bool):
        raise TypeError("source_level and target_level must be integers")
    source_level, target_level = int(source_level), int(target_level)
    if not (1 <= source_level < target_level <= levels):
        raise ValueError(
            "cross-scale redistribution requires 1 <= source_level < "
            "target_level <= levels"
        )
    degeneracy_epsilon = float(degeneracy_epsilon)
    if not math.isfinite(degeneracy_epsilon) or degeneracy_epsilon < 0.0:
        raise ValueError("degeneracy_epsilon must be finite and non-negative")
    if not isinstance(allow_padded_coefficient_conservation, (bool, np.bool_)):
        raise TypeError("allow_padded_coefficient_conservation must be boolean")

    before = haar_decompose(image, levels=levels, boundary=boundary)
    has_padding = any(
        shape.pad_bottom or shape.pad_right for shape in before.shapes
    )
    if has_padding and not allow_padded_coefficient_conservation:
        raise ValueError(
            "exact reconstructed-image energy conservation requires both spatial "
            "dimensions to be divisible by 2**levels; the explicitly weaker "
            "allow_padded_coefficient_conservation=True mode conserves only "
            "stored coefficient energy"
        )
    energies = detail_energy_by_level(before)
    source_energy = energies[source_level - 1]
    target_energy = energies[target_level - 1]
    transferred_energy = fraction * source_energy

    source_factor = math.sqrt(1.0 - fraction)
    if transferred_energy <= degeneracy_epsilon:
        target_factor = 1.0
    elif target_energy <= degeneracy_epsilon:
        raise ValueError(
            "cannot transfer positive energy into a numerically zero-energy "
            "target level without inventing an arbitrary pattern"
        )
    else:
        target_factor = math.sqrt(1.0 + transferred_energy / target_energy)

    after = _copy_with_detail_scales(
        before,
        {source_level: source_factor, target_level: target_factor},
    )
    energies_after = detail_energy_by_level(after)
    pair_before = source_energy + target_energy
    pair_after = (
        energies_after[source_level - 1] + energies_after[target_level - 1]
    )
    tolerance = 5e-13 * max(1.0, pair_before)
    if abs(pair_after - pair_before) > tolerance:
        raise RuntimeError("cross-scale coefficient-energy conservation failed")

    if not has_padding:
        reconstructed = haar_reconstruct(after)
        input_energy = _array_energy(np.asarray(image, dtype=np.float64))
        reconstructed_energy = _array_energy(reconstructed)
        image_tolerance = 5e-13 * max(1.0, input_energy)
        if abs(reconstructed_energy - input_energy) > image_tolerance:
            raise RuntimeError("unclipped reconstructed-image energy conservation failed")

    return _finalize_result(
        kind="cross_scale_energy_redistribution_haar_numeric_control",
        parameters={
            "fraction_of_source_energy": fraction,
            "source_level": source_level,
            "target_level": target_level,
            "source_amplitude_factor": source_factor,
            "target_amplitude_factor": target_factor,
            "degeneracy_epsilon": degeneracy_epsilon,
            "allow_padded_coefficient_conservation": bool(
                allow_padded_coefficient_conservation
            ),
            "clip_range": None if clip_range is None else list(clip_range),
        },
        original=image,
        before=before,
        after=after,
        clip_range=clip_range,
        extra_audit={
            "source_detail_energy_before": source_energy,
            "source_detail_energy_after": energies_after[source_level - 1],
            "target_detail_energy_before": target_energy,
            "target_detail_energy_after": energies_after[target_level - 1],
            "transferred_coefficient_energy": transferred_energy,
            "source_plus_target_energy_before": pair_before,
            "source_plus_target_energy_after": pair_after,
            "source_plus_target_absolute_change": float(pair_after - pair_before),
            "energy_conserving": True,
            "conservation_domain": "stored_detail_coefficients",
            "unpadded_orthonormal_lattice": not has_padding,
            "unclipped_reconstructed_image_energy_conserving": not has_padding,
            "clipping_can_break_output_image_energy_conservation": (
                clip_range is not None
            ),
            "registered_default_mechanism": False,
            "warning": "critically sampled 2x2 phase can create checkerboard response",
        },
    )


def period2_phase_peak(
    response: ArrayLike, *, crop: int = 0
) -> dict[str, float]:
    """Return normalized period-2 phase correlations for an image response.

    The metric is the maximum absolute normalized projection, per channel, onto
    horizontal Nyquist stripes, vertical Nyquist stripes, and the 2D
    checkerboard.  It lies in ``[0, 1]`` (up to roundoff).  A zero response has
    zero peak by definition.
    """

    working, _ = _validate_image(response)
    if isinstance(crop, bool) or not isinstance(crop, (int, np.integer)):
        raise TypeError("crop must be an integer")
    crop = int(crop)
    if crop < 0 or 2 * crop >= min(working.shape[1:]):
        raise ValueError("crop must leave a non-empty interior")
    if crop:
        working = working[:, crop:-crop, crop:-crop]
    working = working - np.mean(working, axis=(1, 2), keepdims=True)
    height, width = working.shape[1:]
    yy, xx = np.indices((height, width))
    patterns = {
        "horizontal_nyquist": np.where(xx % 2 == 0, 1.0, -1.0),
        "vertical_nyquist": np.where(yy % 2 == 0, 1.0, -1.0),
        "checkerboard_nyquist": np.where((xx + yy) % 2 == 0, 1.0, -1.0),
    }
    peaks: dict[str, float] = {}
    for name, pattern in patterns.items():
        channel_values = []
        pattern_norm = float(np.linalg.norm(pattern))
        for channel in working:
            channel_norm = float(np.linalg.norm(channel))
            if channel_norm == 0.0:
                channel_values.append(0.0)
            else:
                channel_values.append(
                    float(abs(np.sum(channel * pattern)) / (channel_norm * pattern_norm))
                )
        peaks[name] = max(channel_values)
    peaks["maximum"] = max(peaks.values())
    return peaks


def translate_nonperiodic(
    image: ArrayLike,
    *,
    shift_yx: tuple[int, int],
    boundary: str = "reflect",
) -> NDArray[np.float64]:
    """Translate on a reflect/symmetric extension without wrap-around."""

    working, original_shape = _validate_image(image)
    _validate_boundary(boundary)
    if len(shift_yx) != 2 or any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in shift_yx
    ):
        raise TypeError("shift_yx must contain exactly two integers")
    shift_y, shift_x = int(shift_yx[0]), int(shift_yx[1])
    height, width = working.shape[1:]
    if abs(shift_y) >= height or abs(shift_x) >= width:
        raise ValueError("translation magnitude must be smaller than the image")
    pad_y, pad_x = abs(shift_y), abs(shift_x)
    padded = np.pad(
        working,
        ((0, 0), (pad_y, pad_y), (pad_x, pad_x)),
        mode=boundary,
    )
    start_y = pad_y - shift_y
    start_x = pad_x - shift_x
    translated = padded[
        :, start_y : start_y + height, start_x : start_x + width
    ]
    return _restore_layout(np.ascontiguousarray(translated), len(original_shape))


def synthetic_natural_style_probe() -> NDArray[np.float64]:
    """Return the frozen data-independent RGB probe for phase hard gates.

    No RNG is used (registered seed is ``None``).  For normalized coordinates
    ``x`` and ``y`` on a fixed 112x120 grid, the base channel is

    ``0.18 + .31x + .17y + .11 sin(2pi(.043X+.019Y))``
    ``+ .07 cos(2pi(.017X-.031Y))``
    ``+ .23 exp(-((x-.31)^2+(y-.63)^2)/.018)``
    ``- .13 exp(-((x-.76)^2+(y-.29)^2)/.031)``.

    Channels two and three are ``.83*base+.04*x`` and
    ``.71*base+.06*y``.  This analytic mixture contains slopes, oriented smooth
    texture, and localized structures without a period-two component.
    """

    height, width, _ = SYNTHETIC_PROBE_SHAPE
    yy, xx = np.indices((height, width), dtype=np.float64)
    x = xx / float(width - 1)
    y = yy / float(height - 1)
    base = (
        0.18
        + 0.31 * x
        + 0.17 * y
        + 0.11 * np.sin(2.0 * np.pi * (0.043 * xx + 0.019 * yy))
        + 0.07 * np.cos(2.0 * np.pi * (0.017 * xx - 0.031 * yy))
        + 0.23 * np.exp(-((x - 0.31) ** 2 + (y - 0.63) ** 2) / 0.018)
        - 0.13 * np.exp(-((x - 0.76) ** 2 + (y - 0.29) ** 2) / 0.031)
    )
    probe = np.stack(
        (base, 0.83 * base + 0.04 * x, 0.71 * base + 0.06 * y), axis=-1
    )
    if float(np.min(probe)) < 0.0 or float(np.max(probe)) > 1.0:
        raise RuntimeError("registered synthetic probe left the unit image range")
    return np.ascontiguousarray(probe, dtype=np.float64)


def synthetic_probe_specification() -> dict[str, Any]:
    """Return a JSON-safe immutable-description snapshot of the phase probe."""

    probe = synthetic_natural_style_probe()
    return {
        "version": SYNTHETIC_PROBE_VERSION,
        "seed": SYNTHETIC_PROBE_SEED,
        "uses_rng": False,
        "shape": list(SYNTHETIC_PROBE_SHAPE),
        "dtype": "float64",
        "output_sha256_float64": _output_sha256(probe),
        "minimum": float(np.min(probe)),
        "maximum": float(np.max(probe)),
        "formula": (
            "base=.18+.31x+.17y+.11sin(2pi(.043X+.019Y))"
            "+.07cos(2pi(.017X-.031Y))"
            "+.23exp(-((x-.31)^2+(y-.63)^2)/.018)"
            "-.13exp(-((x-.76)^2+(y-.29)^2)/.031);"
            "rgb=(base,.83base+.04x,.71base+.06y)"
        ),
    }


def translation_phase_audit(
    image: ArrayLike,
    *,
    strength: float = 0.5,
    shift_yx: tuple[int, int] = (1, 1),
    boundary: str = "reflect",
    transform: str = "laplacian",
    crop_margin: int = 16,
    intervention: str = "fine_loss",
    rotation_fraction: float = 0.25,
) -> dict[str, float | int | list[int] | str]:
    """Audit intervention equivariance to a non-periodic common translation.

    ``transform='haar_numeric_control'`` deliberately exposes the phase
    sensitivity of the critically sampled control.  The returned relative L2
    error is computed after inverse translation on an interior crop.
    """

    original = np.asarray(image, dtype=np.float64)

    def apply_registered_laplacian(candidate: NDArray[np.float64]) -> NDArray[np.float64]:
        if intervention == "fine_loss":
            return suppress_fine_scale(
                candidate, strength=strength, boundary=boundary
            ).image
        if intervention == "cross_scale_rotation":
            return redistribute_cross_scale_energy(
                candidate, fraction=rotation_fraction, boundary=boundary
            ).image
        raise ValueError(
            "intervention must be 'fine_loss' or 'cross_scale_rotation'"
        )

    if transform == "laplacian":
        baseline = apply_registered_laplacian(original)
    elif transform == "haar_numeric_control" and intervention == "fine_loss":
        pyramid = haar_decompose(original, levels=3, boundary=boundary)
        factors = _registered_fine_profile(strength, direction=-1, levels=3)
        modified = _copy_with_detail_scales(
            pyramid, {level: factor for level, factor in enumerate(factors, start=1)}
        )
        baseline = haar_reconstruct(modified)
    elif transform == "haar_numeric_control":
        raise ValueError(
            "cross_scale_rotation is defined only for same-lattice undecimated bands"
        )
    else:
        raise ValueError("transform must be 'laplacian' or 'haar_numeric_control'")

    shifted_input = translate_nonperiodic(
        original, shift_yx=shift_yx, boundary=boundary
    )
    if transform == "laplacian":
        shifted_output = apply_registered_laplacian(shifted_input)
    else:
        pyramid = haar_decompose(shifted_input, levels=3, boundary=boundary)
        factors = _registered_fine_profile(strength, direction=-1, levels=3)
        modified = _copy_with_detail_scales(
            pyramid, {level: factor for level, factor in enumerate(factors, start=1)}
        )
        shifted_output = haar_reconstruct(modified)

    baseline_response = baseline - original
    shifted_response = shifted_output - shifted_input
    aligned_response = translate_nonperiodic(
        shifted_response,
        shift_yx=(-int(shift_yx[0]), -int(shift_yx[1])),
        boundary=boundary,
    )
    if isinstance(crop_margin, bool) or not isinstance(
        crop_margin, (int, np.integer)
    ):
        raise TypeError("crop_margin must be an integer")
    crop_margin = int(crop_margin)
    if crop_margin < 0 or 2 * crop_margin >= min(original.shape[:2]):
        raise ValueError("crop_margin must leave a non-empty interior")
    if original.ndim == 2:
        crop = np.s_[crop_margin:-crop_margin, crop_margin:-crop_margin]
    else:
        crop = np.s_[crop_margin:-crop_margin, crop_margin:-crop_margin, :]
    reference = baseline_response[crop]
    difference = aligned_response[crop] - reference
    denominator = float(np.linalg.norm(reference.ravel()))
    numerator = float(np.linalg.norm(difference.ravel()))
    relative_error = 0.0 if denominator == 0.0 and numerator == 0.0 else (
        float("inf") if denominator == 0.0 else numerator / denominator
    )
    return {
        "transform": transform,
        "intervention": intervention,
        "boundary": boundary,
        "shift_yx": [int(shift_yx[0]), int(shift_yx[1])],
        "crop_margin": crop_margin,
        "relative_l2_error": float(relative_error),
    }


def _registered_fine_profile(
    strength: float, *, direction: int, levels: int
) -> tuple[float, float, float]:
    strength = float(strength)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be finite and in [0, 1]")
    if levels != 3:
        raise ValueError(
            "the registered fine/mid/coarse profile is frozen to exactly 3 levels"
        )
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 (suppression) or +1 (excess)")
    return (
        1.0 + direction * strength,
        1.0 + direction * strength / 2.0,
        1.0,
    )


def _fine_profile_intervention(
    image: ArrayLike,
    *,
    strength: float,
    direction: int,
    levels: int,
    boundary: str,
    clip_range: tuple[float, float] | None,
) -> InterventionResult:
    factors = _registered_fine_profile(
        strength, direction=direction, levels=levels
    )
    before = laplacian_decompose(image, levels=levels, boundary=boundary)
    after = _copy_with_band_scales(
        before, {level: factor for level, factor in enumerate(factors, start=1)}
    )
    energies_before = detail_energy_by_level(before)
    energies_after = detail_energy_by_level(after)
    deltas = tuple(
        after_energy - before_energy
        for before_energy, after_energy in zip(
            energies_before, energies_after, strict=True
        )
    )
    sign_tolerance = 1e-13 * max(1.0, *energies_before)
    if direction < 0:
        sign_sanity = (
            deltas[0] <= sign_tolerance
            and deltas[1] <= sign_tolerance
            and abs(deltas[2]) <= sign_tolerance
        )
        kind = "fine_scale_suppression"
        expected_signs = ["nonpositive", "nonpositive", "zero"]
    else:
        sign_sanity = (
            deltas[0] >= -sign_tolerance
            and deltas[1] >= -sign_tolerance
            and abs(deltas[2]) <= sign_tolerance
        )
        kind = "fine_scale_excess"
        expected_signs = ["nonnegative", "nonnegative", "zero"]
    if not sign_sanity:
        raise RuntimeError("registered fine/mid/coarse energy-sign sanity failed")
    response = laplacian_reconstruct(after) - np.asarray(image, dtype=np.float64)
    phase_peak = period2_phase_peak(response)

    return _finalize_result(
        kind=kind,
        parameters={
            "strength_lambda": float(strength),
            "registered_amplitude_factors_fine_mid_coarse": list(factors),
            "profile": "(1 +/- lambda, 1 +/- lambda/2, 1)",
            "direction": "suppression" if direction < 0 else "excess",
            "clip_range": None if clip_range is None else list(clip_range),
        },
        original=image,
        before=before,
        after=after,
        clip_range=clip_range,
        range_mapping="smooth_gamut",
        mechanism_ray_eligible_override=False if direction > 0 else None,
        default_mechanism_override=False if direction > 0 else None,
        extra_audit={
            "band_energy_before": list(energies_before),
            "band_energy_after": list(energies_after),
            "signed_band_energy_change": list(deltas),
            "expected_energy_change_signs": expected_signs,
            "sign_sanity_pass": bool(sign_sanity),
            "period2_phase_peak": phase_peak,
            "registered_default_mechanism": direction < 0,
            "protocol_role": (
                "candidate_mechanism" if direction < 0 else "sign_sanity_only"
            ),
            "energy_conserving": False,
        },
    )


def suppress_fine_scale(
    image: ArrayLike,
    *,
    strength: float,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
) -> InterventionResult:
    """Apply the registered shift-stable fine/mid/coarse suppression profile.

    For ``lambda = strength``, the three Laplacian bands receive amplitude
    factors ``(1-lambda, 1-lambda/2, 1)``.  No downsampling occurs.
    """

    return _fine_profile_intervention(
        image,
        strength=strength,
        direction=-1,
        levels=levels,
        boundary=boundary,
        clip_range=clip_range,
    )


def amplify_fine_scale(
    image: ArrayLike,
    *,
    strength: float,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
) -> InterventionResult:
    """Apply the sign-sanity excess profile ``(1+lambda,1+lambda/2,1)``."""

    return _fine_profile_intervention(
        image,
        strength=strength,
        direction=1,
        levels=levels,
        boundary=boundary,
        clip_range=clip_range,
    )


def suppress_fine_and_middle(
    image: ArrayLike,
    *,
    strength: float,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
) -> InterventionResult:
    """Explicit alias for the one-pass registered suppression profile."""

    return suppress_fine_scale(
        image,
        strength=strength,
        levels=levels,
        boundary=boundary,
        clip_range=clip_range,
    )


def amplify_fine_and_middle(
    image: ArrayLike,
    *,
    strength: float,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
) -> InterventionResult:
    """Explicit alias for the one-pass registered excess-sign profile."""

    return amplify_fine_scale(
        image,
        strength=strength,
        levels=levels,
        boundary=boundary,
        clip_range=clip_range,
    )


def redistribute_cross_scale_energy_global_rescale_numeric_control(
    image: ArrayLike,
    *,
    fraction: float,
    source_level: int = 1,
    target_level: int = 2,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
    degeneracy_epsilon: float = 1e-15,
    allow_padded_coefficient_conservation: bool = False,
) -> InterventionResult:
    """Legacy global-energy rescaling retained only as a numeric control.

    This operator depends on whole-image ``E_f/E_m`` and is not translation
    equivariant under finite reflect boundaries.  It must never define a
    mechanism ray; the local orthogonal rotation in
    :func:`redistribute_cross_scale_energy` is the registered default.
    """

    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if levels != 3:
        raise ValueError(
            "the registered redistribution is frozen to exactly 3 levels"
        )
    if isinstance(source_level, bool) or isinstance(target_level, bool):
        raise TypeError("source_level and target_level must be integers")
    source_level, target_level = int(source_level), int(target_level)
    if (source_level, target_level) != (1, 2):
        raise ValueError(
            "the registered redistribution is frozen from band 1 to band 2"
        )
    degeneracy_epsilon = float(degeneracy_epsilon)
    if not math.isfinite(degeneracy_epsilon) or degeneracy_epsilon < 0.0:
        raise ValueError("degeneracy_epsilon must be finite and non-negative")
    if not isinstance(allow_padded_coefficient_conservation, (bool, np.bool_)):
        raise TypeError("allow_padded_coefficient_conservation must be boolean")

    before = laplacian_decompose(image, levels=levels, boundary=boundary)
    energies = detail_energy_by_level(before)
    source_energy = energies[0]
    target_energy = energies[1]
    transferred_energy = fraction * source_energy
    source_factor = math.sqrt(1.0 - fraction)
    if transferred_energy <= degeneracy_epsilon:
        target_factor = 1.0
    elif target_energy <= degeneracy_epsilon:
        raise ValueError(
            "cannot transfer positive energy into a numerically zero-energy "
            "target band without inventing an arbitrary synthetic pattern"
        )
    else:
        target_factor = math.sqrt(
            1.0
            + transferred_energy
            / (target_energy + REGISTERED_ENERGY_DENOMINATOR_EPSILON)
        )

    after = _copy_with_band_scales(
        before,
        {source_level: source_factor, target_level: target_factor},
    )
    energies_after = detail_energy_by_level(after)
    pair_before = source_energy + target_energy
    pair_after = energies_after[0] + energies_after[1]
    tolerance = 5e-13 * max(1.0, pair_before)
    if abs(pair_after - pair_before) > tolerance:
        raise RuntimeError("registered Laplacian band-energy conservation failed")
    response = laplacian_reconstruct(after) - np.asarray(image, dtype=np.float64)
    phase_peak = period2_phase_peak(response)

    return _finalize_result(
        kind="cross_scale_global_rescale_numeric_control",
        parameters={
            "fraction_of_band1_energy": fraction,
            "source_level": 1,
            "target_level": 2,
            "source_amplitude_factor": source_factor,
            "target_amplitude_factor": target_factor,
            "degeneracy_epsilon": degeneracy_epsilon,
            "registered_energy_denominator_epsilon": (
                REGISTERED_ENERGY_DENOMINATOR_EPSILON
            ),
            "compatibility_allow_padded_argument_ignored": bool(
                allow_padded_coefficient_conservation
            ),
            "clip_range": None if clip_range is None else list(clip_range),
        },
        original=image,
        before=before,
        after=after,
        clip_range=clip_range,
        range_mapping="smooth_gamut",
        mechanism_ray_eligible_override=False,
        default_mechanism_override=False,
        extra_audit={
            "source_band_energy_before": source_energy,
            "source_band_energy_after": energies_after[0],
            "target_band_energy_before": target_energy,
            "target_band_energy_after": energies_after[1],
            "transferred_registered_band_energy": transferred_energy,
            "band1_plus_band2_energy_before": pair_before,
            "band1_plus_band2_energy_after": pair_after,
            "band1_plus_band2_absolute_change": float(pair_after - pair_before),
            "energy_conserving": True,
            "conservation_domain": "registered_laplacian_band1_plus_band2_l2",
            "parseval_image_energy_claim": False,
            "period2_phase_peak": phase_peak,
            "registered_default_mechanism": False,
            "numeric_control_only": True,
            "known_failure": "global energy ratio is boundary-dependent and not shift-equivariant",
        },
    )


def redistribute_cross_scale_energy(
    image: ArrayLike,
    *,
    fraction: float,
    source_level: int = 1,
    target_level: int = 2,
    levels: int = 3,
    boundary: str = "reflect",
    clip_range: tuple[float, float] | None = None,
    degeneracy_epsilon: float = 1e-15,
    allow_padded_coefficient_conservation: bool = False,
) -> InterventionResult:
    """Apply the registered pointwise cross-scale orthogonal rotation.

    With ``lambda = fraction``, ``c=sqrt(1-lambda)`` and ``s=sqrt(lambda)``,

    ``B1' = c*B1 - s*B2`` and ``B2' = s*B1 + c*B2``.

    The same 2x2 orthogonal matrix acts independently at every channel and
    spatial location.  It therefore preserves ``B1**2+B2**2`` pointwise, uses
    no whole-image statistic, has no zero-target degeneracy, and commutes with
    common translations on the valid interior of the undecimated pyramid.
    Compatibility parameters from the retired global-rescale implementation are
    accepted and audited but do not affect the rotation.
    """

    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if levels != 3:
        raise ValueError(
            "the registered cross-scale rotation is frozen to exactly 3 levels"
        )
    if isinstance(source_level, bool) or isinstance(target_level, bool):
        raise TypeError("source_level and target_level must be integers")
    source_level, target_level = int(source_level), int(target_level)
    if (source_level, target_level) != (1, 2):
        raise ValueError(
            "the registered cross-scale rotation is frozen from band 1 to band 2"
        )
    degeneracy_epsilon = float(degeneracy_epsilon)
    if not math.isfinite(degeneracy_epsilon) or degeneracy_epsilon < 0.0:
        raise ValueError("degeneracy_epsilon must be finite and non-negative")
    if not isinstance(allow_padded_coefficient_conservation, (bool, np.bool_)):
        raise TypeError("allow_padded_coefficient_conservation must be boolean")

    before = laplacian_decompose(image, levels=levels, boundary=boundary)
    fine, middle, coarse = before.bands
    cosine = math.sqrt(1.0 - fraction)
    sine = math.sqrt(fraction)
    rotated_fine = np.ascontiguousarray(cosine * fine - sine * middle)
    rotated_middle = np.ascontiguousarray(sine * fine + cosine * middle)
    after = replace(
        before,
        bands=(rotated_fine, rotated_middle, np.ascontiguousarray(coarse.copy())),
    )

    pointwise_before = fine**2 + middle**2
    pointwise_after = rotated_fine**2 + rotated_middle**2
    pointwise_error = pointwise_after - pointwise_before
    maximum_pointwise_energy = float(np.max(pointwise_before))
    maximum_absolute_error = float(np.max(np.abs(pointwise_error)))
    pointwise_tolerance = 64.0 * np.finfo(np.float64).eps * max(
        1.0, maximum_pointwise_energy
    )
    if maximum_absolute_error > pointwise_tolerance:
        raise RuntimeError("pointwise cross-scale orthogonal energy check failed")

    energies_before = detail_energy_by_level(before)
    energies_after = detail_energy_by_level(after)
    pair_before = energies_before[0] + energies_before[1]
    pair_after = energies_after[0] + energies_after[1]
    global_tolerance = 5e-13 * max(1.0, pair_before)
    if abs(pair_after - pair_before) > global_tolerance:
        raise RuntimeError("global sum of pointwise rotation energies changed")

    raw_response = laplacian_reconstruct(after) - np.asarray(image, dtype=np.float64)
    phase_peak = period2_phase_peak(raw_response)
    return _finalize_result(
        kind="cross_scale_orthogonal_rotation",
        parameters={
            "lambda_rotation_energy_fraction": fraction,
            "source_level": 1,
            "target_level": 2,
            "cosine_sqrt_one_minus_lambda": cosine,
            "sine_sqrt_lambda": sine,
            "rotation_matrix": [[cosine, -sine], [sine, cosine]],
            "basis": "pointwise_2x2_orthogonal_rotation",
            "compatibility_degeneracy_epsilon_ignored": degeneracy_epsilon,
            "compatibility_allow_padded_argument_ignored": bool(
                allow_padded_coefficient_conservation
            ),
            "clip_range": None if clip_range is None else list(clip_range),
        },
        original=image,
        before=before,
        after=after,
        clip_range=clip_range,
        range_mapping="smooth_gamut",
        extra_audit={
            "pointwise_pair_energy_maximum_absolute_error": maximum_absolute_error,
            "pointwise_pair_energy_tolerance": pointwise_tolerance,
            "pointwise_pair_energy_pass": True,
            "band1_plus_band2_energy_before": pair_before,
            "band1_plus_band2_energy_after": pair_after,
            "band1_plus_band2_absolute_change": float(pair_after - pair_before),
            "energy_conserving": True,
            "conservation_domain": "pointwise_laplacian_band1_band2_l2",
            "parseval_image_energy_claim": False,
            "uses_global_image_statistics": False,
            "zero_target_degeneracy": False,
            "valid_interior_translation_equivariant": True,
            "period2_phase_peak": phase_peak,
            "registered_default_mechanism": True,
        },
    )


__all__ = [
    "BINOMIAL_KERNEL_5",
    "DEFAULT_GAMUT_EPSILON",
    "DEFAULT_TRANSFORM_NAME",
    "HAAR_NUMERIC_CONTROL_NAME",
    "HaarPyramid",
    "InterventionResult",
    "LaplacianPyramid",
    "PyramidLevelShape",
    "REPORT_VERSION",
    "REGISTERED_ENERGY_DENOMINATOR_EPSILON",
    "SUPPORTED_BOUNDARY_MODES",
    "SYNTHETIC_PROBE_SEED",
    "SYNTHETIC_PROBE_SHAPE",
    "SYNTHETIC_PROBE_VERSION",
    "TRANSFORM_NAME",
    "amplify_fine_and_middle",
    "amplify_fine_scale",
    "coefficient_energy",
    "detail_energy_by_level",
    "haar_decompose",
    "haar_reconstruct",
    "laplacian_decompose",
    "laplacian_reconstruct",
    "period2_phase_peak",
    "redistribute_cross_scale_energy",
    "redistribute_cross_scale_energy_global_rescale_numeric_control",
    "redistribute_cross_scale_energy_haar_numeric_control",
    "smooth_range_preserving_compose",
    "suppress_fine_and_middle",
    "suppress_fine_scale",
    "suppress_fine_scale_haar_numeric_control",
    "synthetic_natural_style_probe",
    "synthetic_probe_specification",
    "translate_nonperiodic",
    "translation_phase_audit",
]
