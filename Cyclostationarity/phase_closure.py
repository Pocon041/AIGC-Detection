"""Deterministic real-only normalized phase-closure deficit primitives.

The transform is deliberately frozen to an unwindowed, full-image 256 x 256
FFT.  Normalized bispectral closure cancels both integer circular-translation
phase ramps and any strictly positive, real, even frequency response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


IMAGE_SHAPE = (256, 256)
# The mathematical normalized closure is defined for every non-zero Fourier
# coefficient.  A positive frequency response preserves exact zeros, whereas
# an absolute positive threshold would not be scale invariant.  Numerical
# near-degeneracy is therefore audited by the runner instead of changing the
# feature definition here.
EPSILON = 0.0
MAD_FLOOR = 1e-6
MAD_GAUSSIAN_FACTOR = 1.4826
SCORE_NAME = "S_phase_closure_deficit"

# (name, first-input radial unit, second-input radial unit).  The first two
# families are genuine cross-scale closures; the third is the same-scale
# control.  Units multiply the primitive direction templates below.
RADIAL_FAMILIES = (
    ("cross_low_mid", 6, 12),
    ("cross_mid_high", 12, 24),
    ("same_mid", 12, 12),
)
ANGLE_RELATIONS = (
    "collinear_0",
    "acute_45",
    "orthogonal_90",
    "obtuse_135",
)

# Full zero-sum permutation symmetry makes the ordered same-scale 90-degree
# and 135-degree constructions the same closure classes.  The repeated-input
# same-scale collinear construction also has a different jitter variance and
# is excluded as degenerate.  The frozen profile therefore contains four
# relations for each cross-scale family and two non-degenerate, intrinsically
# distinct relations for the same-scale control.
GROUP_SPECS = (
    *(("cross_low_mid", 6, 12, relation) for relation in ANGLE_RELATIONS),
    *(("cross_mid_high", 12, 24, relation) for relation in ANGLE_RELATIONS),
    ("same_mid", 12, 12, "acute_45"),
    ("same_mid", 12, 12, "right_obtuse_equiv"),
)

# The order is part of the frozen feature definition.
D4_TRANSFORMS = (
    ((1, 0), (0, 1)),
    ((0, -1), (1, 0)),
    ((-1, 0), (0, -1)),
    ((0, 1), (-1, 0)),
    ((1, 0), (0, -1)),
    ((0, 1), (1, 0)),
    ((-1, 0), (0, 1)),
    ((0, -1), (-1, 0)),
)

Coordinate = tuple[int, int]
Triplet = tuple[Coordinate, Coordinate, Coordinate]


@dataclass(frozen=True)
class PhaseClosureGroup:
    """One fixed radial-scale and angle-relation triplet orbit."""

    name: str
    radial_family: str
    input_scales: tuple[int, int]
    angle_relation: str
    triplets: tuple[Triplet, ...]


@dataclass(frozen=True)
class RobustMADNormalizer:
    """Coordinate-wise real-reference median and Gaussian-consistent MAD."""

    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        if center.shape != (len(FEATURE_NAMES),):
            raise ValueError("center has the wrong feature dimension")
        if scale.shape != center.shape:
            raise ValueError("center and scale must have equal shape")
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
            raise ValueError("normalizer parameters must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("normalizer scales must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = _validate_feature_matrix(features, allow_vector=True)
        return (values - self.center) / self.scale


@dataclass(frozen=True)
class StableGroupSelection:
    """Deterministically selected closure directions and their audit effects."""

    indices: tuple[int, ...]
    names: tuple[str, ...]
    condition_keys: tuple[tuple[str, float, int], ...]
    condition_effects: np.ndarray
    min_effect: float

    def __post_init__(self) -> None:
        if self.indices != tuple(sorted(set(self.indices))):
            raise ValueError("stable indices must be unique and increasing")
        if self.names != tuple(FEATURE_NAMES[index] for index in self.indices):
            raise ValueError("stable names and indices disagree")
        effects = np.asarray(self.condition_effects, dtype=np.float64)
        expected = (len(self.condition_keys), len(FEATURE_NAMES))
        if effects.shape != expected:
            raise ValueError("condition_effects has the wrong shape")
        object.__setattr__(self, "condition_effects", effects)


def _transform(vector: Coordinate, matrix: tuple[tuple[int, int], ...]) -> Coordinate:
    x, y = vector
    return (
        matrix[0][0] * x + matrix[0][1] * y,
        matrix[1][0] * x + matrix[1][1] * y,
    )


def _forbidden_frequency(w: Coordinate) -> bool:
    # Signed coordinates use [-128, 127].  Exclude DC and both Nyquist lines.
    return w == (0, 0) or -128 in w


def _primitive_pairs(relation: str) -> tuple[tuple[Coordinate, Coordinate], ...]:
    """Three fixed, non-axis-only base positions for each angle family."""

    pairs = {
        "collinear_0": (
            ((1, 0), (1, 0)),
            ((1, 1), (1, 1)),
            ((2, 1), (2, 1)),
        ),
        "acute_45": (
            ((1, 0), (1, 1)),
            ((1, 1), (0, 1)),
            ((2, 1), (1, 3)),
        ),
        "orthogonal_90": (
            ((1, 0), (0, 1)),
            ((1, 1), (-1, 1)),
            ((2, 1), (-1, 2)),
        ),
        "obtuse_135": (
            ((1, 0), (-1, 1)),
            ((1, 1), (-1, 0)),
            ((2, 1), (-3, 1)),
        ),
    }
    if relation == "right_obtuse_equiv":
        relation = "orthogonal_90"
    return pairs[relation]


def _multiply(vector: Coordinate, scale: int) -> Coordinate:
    return scale * vector[0], scale * vector[1]


def canonical_triplet_key(triplet: Triplet) -> Triplet:
    """Canonicalize all zero-sum permutations and real-signal conjugacy.

    ``X(w1) X(w2) conj(X(w3))`` for a real image equals the symmetric
    zero-sum product ``X(w1) X(w2) X(-w3)``.  Consequently all three
    zero-sum frequencies may be permuted, and negating all three gives the
    complex conjugate.  The returned key quotients both equivalences.
    """

    w1, w2, w3 = triplet
    zero_sum = (w1, w2, (-w3[0], -w3[1]))
    direct = tuple(sorted(zero_sum))
    conjugate = tuple(sorted((-w[0], -w[1]) for w in zero_sum))
    return min(direct, conjugate)


def build_phase_closure_groups() -> tuple[PhaseClosureGroup, ...]:
    """Build the frozen 10-group canonical bank in protocol order.

    Each group is first deduplicated locally under the full zero-sum symmetry.
    A class proposed by more than one geometry group is then assigned to the
    candidate group with the smaller local candidate count (bank order breaks
    ties).  The rule keeps every class exactly once while avoiding the severe
    last-group sparsity caused by naive first-occurrence assignment.
    """

    candidates: list[PhaseClosureGroup] = []
    for family, first_scale, second_scale, relation in GROUP_SPECS:
        orbit: list[Triplet] = []
        local_seen: set[Triplet] = set()
        for primitive_w1, primitive_w2 in _primitive_pairs(relation):
            base_w1 = _multiply(primitive_w1, first_scale)
            base_w2 = _multiply(primitive_w2, second_scale)
            for matrix in D4_TRANSFORMS:
                w1 = _transform(base_w1, matrix)
                w2 = _transform(base_w2, matrix)
                w3 = (w1[0] + w2[0], w1[1] + w2[1])
                triplet = (w1, w2, w3)
                canonical = canonical_triplet_key(triplet)
                if canonical in local_seen:
                    continue
                if any(
                    not (-127 <= value <= 127)
                    for w in triplet
                    for value in w
                ):
                    raise RuntimeError(
                        "frozen triplet overflowed the signed FFT grid"
                    )
                if any(_forbidden_frequency(w) for w in triplet):
                    raise RuntimeError("frozen triplet contains DC or Nyquist")
                local_seen.add(canonical)
                orbit.append(triplet)
        candidates.append(
            PhaseClosureGroup(
                name=f"pcd_{family}_{relation}",
                radial_family=family,
                input_scales=(first_scale, second_scale),
                angle_relation=relation,
                triplets=tuple(orbit),
            )
        )

    proposed_by: dict[Triplet, list[int]] = {}
    for group_index, group in enumerate(candidates):
        for triplet in group.triplets:
            proposed_by.setdefault(canonical_triplet_key(triplet), []).append(
                group_index
            )
    owner = {
        key: min(indices, key=lambda index: (len(candidates[index].triplets), index))
        for key, indices in proposed_by.items()
    }
    groups = tuple(
        PhaseClosureGroup(
            name=group.name,
            radial_family=group.radial_family,
            input_scales=group.input_scales,
            angle_relation=group.angle_relation,
            triplets=tuple(
                triplet
                for triplet in group.triplets
                if owner[canonical_triplet_key(triplet)] == group_index
            ),
        )
        for group_index, group in enumerate(candidates)
    )
    if any(not group.triplets for group in groups):
        raise RuntimeError("canonical cross-group assignment emptied a frozen group")
    return groups


GROUPS = build_phase_closure_groups()
FEATURE_NAMES = tuple(group.name for group in GROUPS)


def validate_triplet_bank(groups: Sequence[PhaseClosureGroup] = GROUPS) -> None:
    """Raise if any group violates the frozen closure-bank constraints."""

    if not groups:
        raise ValueError("the phase-closure bank cannot be empty")
    names: set[str] = set()
    for group in groups:
        if group.name in names or not group.triplets:
            raise ValueError("group names must be unique and groups nonempty")
        names.add(group.name)
        canonical_keys: set[Triplet] = set()
        for w1, w2, w3 in group.triplets:
            if w3 != (w1[0] + w2[0], w1[1] + w2[1]):
                raise ValueError("triplet does not satisfy w3 = w1 + w2")
            for w in (w1, w2, w3):
                if any(not (-127 <= value <= 127) for value in w):
                    raise ValueError("triplet frequency is outside the frozen grid")
                if _forbidden_frequency(w):
                    raise ValueError("triplet contains DC or Nyquist")
            zero_sum = (w1, w2, (-w3[0], -w3[1]))
            if len(set(zero_sum)) != 3:
                raise ValueError(
                    "triplet repeats a zero-sum frequency and changes jitter variance"
                )
            key = canonical_triplet_key((w1, w2, w3))
            if key in canonical_keys:
                raise ValueError("group repeats a permutation/conjugate-equivalent triplet")
            canonical_keys.add(key)
    all_keys = [
        canonical_triplet_key(triplet)
        for group in groups
        for triplet in group.triplets
    ]
    if len(all_keys) != len(set(all_keys)):
        raise ValueError("bank repeats a canonical phase-closure class across groups")


def frequency_reuse_audit(
    groups: Sequence[PhaseClosureGroup] = GROUPS,
) -> dict[str, object]:
    """Report frequency reuse without imposing an after-the-fact bank cap."""

    counts: dict[Coordinate, int] = {}
    for group in groups:
        for triplet in group.triplets:
            # Count a bin at most once per normalized closure.  This matters for
            # collinear triplets where w1 == w2.
            for frequency in set(triplet):
                counts[frequency] = counts.get(frequency, 0) + 1
    ordered_counts = tuple(sorted(counts.items()))
    histogram: dict[int, int] = {}
    for count in counts.values():
        histogram[count] = histogram.get(count, 0) + 1
    return {
        "unique_frequency_count": len(counts),
        "max_frequency_reuse": max(counts.values(), default=0),
        "reuse_histogram": tuple(sorted(histogram.items())),
        "counts": ordered_counts,
    }


def _validate_image(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    if values.shape != IMAGE_SHAPE:
        raise ValueError(f"luma image must have shape {IMAGE_SHAPE}")
    if np.iscomplexobj(values):
        raise ValueError("luma image must be real")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("luma image contains non-finite values")
    return values


def _index(w: Coordinate) -> tuple[int, int]:
    return w[0] % IMAGE_SHAPE[0], w[1] % IMAGE_SHAPE[1]


def extract_phase_closure_features(
    image: np.ndarray,
    *,
    eps: float = EPSILON,
    groups: Sequence[PhaseClosureGroup] = GROUPS,
) -> np.ndarray:
    """Extract absolute group-mean normalized closure from float luma.

    The frozen default treats only exact zeros as degenerate.  A non-zero
    absolute threshold (or an additive denominator ridge) would destroy exact
    invariance to arbitrary strictly-positive frequency responses, so any
    numerical near-degeneracy must be reported separately by the caller.
    """

    values = _validate_image(image)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and nonnegative")
    spectrum = np.fft.fft2(values)
    features = np.empty(len(groups), dtype=np.float64)
    for group_index, group in enumerate(groups):
        closures = np.empty(len(group.triplets), dtype=np.complex128)
        for triplet_index, (w1, w2, w3) in enumerate(group.triplets):
            x1 = spectrum[_index(w1)]
            x2 = spectrum[_index(w2)]
            x3 = spectrum[_index(w3)]
            magnitudes = (abs(x1), abs(x2), abs(x3))
            if min(magnitudes) <= eps:
                closures[triplet_index] = 0.0
            else:
                closures[triplet_index] = (
                    (x1 / magnitudes[0])
                    * (x2 / magnitudes[1])
                    * np.conj(x3 / magnitudes[2])
                )
        # canonical_triplet_key quotients the all-negative conjugate member of
        # each unique class.  Re(q) is the equal average of q and conj(q).  The
        # frozen statistic weights unique canonical classes equally; it does
        # not recreate multiplicities from the pre-quotient template orbit.
        features[group_index] = abs(np.mean(closures.real))
    return features


# Compact public alias for callers that already know the feature family.
extract_features = extract_phase_closure_features


def phase_jitter_field(*, strength: float, seed: int) -> np.ndarray:
    """Draw an antisymmetric phase field with generic-bin SD ``strength``."""

    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("strength must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(IMAGE_SHAPE)
    neg_y = (-np.arange(IMAGE_SHAPE[0])) % IMAGE_SHAPE[0]
    neg_x = (-np.arange(IMAGE_SHAPE[1])) % IMAGE_SHAPE[1]
    # raw[k] and raw[-k] are independent at generic bins.  Division by sqrt(2)
    # therefore gives unit population variance before applying strength.
    delta = (raw - raw[np.ix_(neg_y, neg_x)]) / np.sqrt(2.0)
    return strength * delta


def phase_jitter_surrogate(
    image: np.ndarray,
    *,
    strength: float,
    seed: int,
) -> np.ndarray:
    """Return a real, Hermitian-preserving, magnitude-preserving phase jitter."""

    values = _validate_image(image)
    delta = phase_jitter_field(strength=strength, seed=seed)
    spectrum = np.fft.fft2(values)
    jittered = spectrum * np.exp(1j * delta)
    spatial = np.fft.ifft2(jittered)
    imaginary_error = float(np.max(np.abs(spatial.imag)))
    tolerance = 1e-11 * max(1.0, float(np.max(np.abs(spatial.real))))
    if imaginary_error > tolerance:
        raise RuntimeError("phase jitter did not preserve Hermitian symmetry")
    return spatial.real.astype(np.float64, copy=False)


def gaussian_frequency_response(
    sigma: float, shape: tuple[int, int] = IMAGE_SHAPE
) -> np.ndarray:
    """Strictly positive real Gaussian response on the circular FFT grid."""

    if shape != IMAGE_SHAPE:
        raise ValueError(f"frequency response is frozen to shape {IMAGE_SHAPE}")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and nonnegative")
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    response = np.exp(-2.0 * np.pi**2 * sigma**2 * (fy * fy + fx * fx))
    return np.maximum(response, np.finfo(np.float64).tiny)


def apply_positive_even_frequency_response(
    image: np.ndarray, response: np.ndarray
) -> np.ndarray:
    """Apply a validated positive real even response by circular filtering."""

    values = _validate_image(image)
    response = np.asarray(response, dtype=np.float64)
    if response.shape != IMAGE_SHAPE or not np.all(np.isfinite(response)):
        raise ValueError("response must be a finite 256 x 256 array")
    if np.any(response <= 0.0):
        raise ValueError("response must be strictly positive")
    neg_y = (-np.arange(IMAGE_SHAPE[0])) % IMAGE_SHAPE[0]
    neg_x = (-np.arange(IMAGE_SHAPE[1])) % IMAGE_SHAPE[1]
    if not np.array_equal(response, response[np.ix_(neg_y, neg_x)]):
        raise ValueError("response must be exactly even on the circular grid")
    filtered = np.fft.ifft2(np.fft.fft2(values) * response)
    if float(np.max(np.abs(filtered.imag))) > 1e-10:
        raise RuntimeError("an even real response produced a complex image")
    return filtered.real


def circular_gaussian_blur(image: np.ndarray, *, sigma: float) -> np.ndarray:
    """Apply the frozen positive Gaussian frequency response circularly."""

    return apply_positive_even_frequency_response(
        image, gaussian_frequency_response(sigma)
    )


def _validate_feature_matrix(
    features: np.ndarray, *, allow_vector: bool = False
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    valid_ndim = (1, 2) if allow_vector else (2,)
    if values.ndim not in valid_ndim or values.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(
            f"features must end in the frozen {len(FEATURE_NAMES)} coordinates"
        )
    if values.ndim == 2 and len(values) == 0:
        raise ValueError("feature matrix cannot be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("features contain non-finite values")
    return values


def fit_robust_mad_normalizer(
    real_features: np.ndarray, *, mad_floor: float = MAD_FLOOR
) -> RobustMADNormalizer:
    """Fit one frozen coordinate-wise normalizer using real features only."""

    values = _validate_feature_matrix(real_features)
    if not np.isfinite(mad_floor) or mad_floor <= 0.0:
        raise ValueError("mad_floor must be finite and positive")
    center = np.median(values, axis=0)
    mad = np.median(np.abs(values - center), axis=0)
    scale = np.maximum(MAD_GAUSSIAN_FACTOR * mad, mad_floor)
    return RobustMADNormalizer(center=center, scale=scale)


def fit_stable_groups(
    real_features: np.ndarray,
    jitter_features: np.ndarray,
    sources: Sequence[object],
    strengths: Sequence[float],
    seeds: Sequence[int],
    *,
    min_effect: float = 0.0,
) -> StableGroupSelection:
    """Keep groups with positive paired median effect in every condition.

    Conditions are source x strength x seed.  Their order and the chosen group
    order are explicitly sorted, making direction fitting row-order invariant.
    """

    real = _validate_feature_matrix(real_features)
    jitter = _validate_feature_matrix(jitter_features)
    if jitter.shape != real.shape:
        raise ValueError("real and jitter feature matrices must have equal shape")
    n = len(real)
    if not (len(sources) == len(strengths) == len(seeds) == n):
        raise ValueError("condition metadata must have one entry per feature row")
    if not np.isfinite(min_effect):
        raise ValueError("min_effect must be finite")
    source_values = np.asarray([str(value) for value in sources], dtype=object)
    strength_values = np.asarray(strengths, dtype=np.float64)
    seed_values = np.asarray(seeds, dtype=np.int64)
    if not np.all(np.isfinite(strength_values)):
        raise ValueError("strengths must be finite")
    keys = tuple(
        sorted(
            set(zip(source_values.tolist(), strength_values.tolist(), seed_values.tolist()))
        )
    )
    effects = np.empty((len(keys), len(FEATURE_NAMES)), dtype=np.float64)
    paired = real - jitter
    for index, (source, strength, seed) in enumerate(keys):
        mask = (
            (source_values == source)
            & (strength_values == strength)
            & (seed_values == seed)
        )
        effects[index] = np.median(paired[mask], axis=0)
    stable_mask = np.all(effects > min_effect, axis=0)
    indices = tuple(np.flatnonzero(stable_mask).tolist())
    return StableGroupSelection(
        indices=indices,
        names=tuple(FEATURE_NAMES[index] for index in indices),
        condition_keys=keys,
        condition_effects=effects,
        min_effect=float(min_effect),
    )


def phase_closure_deficit_score(
    features: np.ndarray,
    normalizer: RobustMADNormalizer,
    stable_groups: StableGroupSelection | Sequence[int],
) -> np.ndarray | float:
    """Equal-weight lower-closure deficit over the fitted stable groups."""

    values = _validate_feature_matrix(features, allow_vector=True)
    indices = (
        stable_groups.indices
        if isinstance(stable_groups, StableGroupSelection)
        else tuple(int(index) for index in stable_groups)
    )
    if not indices:
        raise ValueError("at least one stable phase-closure group is required")
    if tuple(sorted(set(indices))) != indices:
        raise ValueError("stable group indices must be unique and increasing")
    if indices[0] < 0 or indices[-1] >= len(FEATURE_NAMES):
        raise ValueError("stable group index is out of range")
    standardized = normalizer.transform(values)
    score = -np.mean(standardized[..., indices], axis=-1)
    return float(score) if values.ndim == 1 else score


validate_triplet_bank()
