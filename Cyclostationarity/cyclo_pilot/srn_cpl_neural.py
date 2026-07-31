"""Neural masked Student-t conditional pseudo-likelihood primitives.

This module is deliberately data agnostic.  It contains only the small neural
conditional density used by the SRN-CPL pilot, robust fit-only
standardisation, Student-t scoring, and a deterministic AdamW training helper.

The central leakage invariant is structural: for target ``j`` the value
``null[:, j]`` is gathered as the response and its input slot is overwritten
with an exact zero before either network is called.  Both networks may use the
two observed null coefficients, which is necessary for a complete conditional
density; neither can inspect the prediction target.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


RANGE_DIM = 25
NULL_DIM = 3
NUM_LEVELS = 3
NUM_TARGETS = 3
MEAN_INPUT_DIM = RANGE_DIM + NULL_DIM + NUM_TARGETS + NUM_LEVELS
SCALE_INPUT_DIM = RANGE_DIM + NULL_DIM + NUM_TARGETS + NUM_LEVELS
HIDDEN_DIM = 64
STUDENT_T_DF = 5.0
SCALE_FLOOR = 1.0e-3
MAD_TO_SIGMA = 1.482602218505602


def _require_float_matrix(value: Tensor, name: str, columns: int) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 2 or value.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype")


def _require_index_vector(value: Tensor, name: str, rows: int, upper: int) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 1 or value.shape[0] != rows:
        raise ValueError(f"{name} must have shape [N]")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must have an integer dtype")
    if rows and (torch.any(value < 0) or torch.any(value >= upper)):
        raise ValueError(f"{name} values must lie in [0, {upper - 1}]")


def _validate_observations(
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
) -> int:
    _require_float_matrix(range_context, "range_context", RANGE_DIM)
    _require_float_matrix(null, "null", NULL_DIM)
    rows = int(range_context.shape[0])
    if null.shape[0] != rows:
        raise ValueError("range_context and null must have the same number of rows")
    if range_context.device != null.device:
        raise ValueError("range_context and null must be on the same device")
    if range_context.dtype != null.dtype:
        raise ValueError("range_context and null must have the same dtype")
    _require_index_vector(level_index, "level_index", rows, NUM_LEVELS)
    if level_index.device != range_context.device:
        raise ValueError("level_index must be on the same device as the observations")
    return rows


def _normalise_target_index(target_index: int | Tensor, rows: int, device: torch.device) -> Tensor:
    if isinstance(target_index, int):
        if not 0 <= target_index < NUM_TARGETS:
            raise ValueError(f"target_index must lie in [0, {NUM_TARGETS - 1}]")
        return torch.full((rows,), target_index, dtype=torch.long, device=device)
    _require_index_vector(target_index, "target_index", rows, NUM_TARGETS)
    if target_index.device != device:
        raise ValueError("target_index must be on the same device as the observations")
    return target_index.to(dtype=torch.long)


@dataclass(frozen=True)
class MaskedTargetBatch:
    """All three masked prediction tasks for an observation batch."""

    range_context: Tensor
    null: Tensor
    level_index: Tensor
    target_index: Tensor
    target_value: Tensor


def expand_all_targets(
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
) -> MaskedTargetBatch:
    """Expand each row into the three leave-one-null-out prediction tasks.

    Rows are interleaved by observation: ``(row0,target0)``,
    ``(row0,target1)``, ``(row0,target2)``, then row 1, and so on.  The target
    response is returned separately; masking is performed inside
    :func:`build_masked_inputs` and again inside model ``forward``.
    """

    rows = _validate_observations(range_context, null, level_index)
    targets = torch.arange(NUM_TARGETS, dtype=torch.long, device=null.device).repeat(rows)
    expanded_null = null.repeat_interleave(NUM_TARGETS, dim=0)
    target_value = expanded_null.gather(1, targets[:, None]).squeeze(1)
    return MaskedTargetBatch(
        range_context=range_context.repeat_interleave(NUM_TARGETS, dim=0),
        null=expanded_null,
        level_index=level_index.repeat_interleave(NUM_TARGETS, dim=0),
        target_index=targets,
        target_value=target_value,
    )


@dataclass(frozen=True)
class MaskedNetworkInputs:
    """Auditable inputs passed to the two neural branches."""

    mean: Tensor
    scale: Tensor
    masked_null: Tensor


def build_masked_inputs(
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
    target_index: int | Tensor,
    *,
    use_range: bool,
) -> MaskedNetworkInputs:
    """Construct mean/scale inputs while enforcing the no-target invariant."""

    rows = _validate_observations(range_context, null, level_index)
    if not isinstance(use_range, bool):
        raise TypeError("use_range must be a Python bool")
    targets = _normalise_target_index(target_index, rows, null.device)

    # zeros_like is intentional: unlike multiplication by zero it also erases
    # arbitrary finite values exactly and cannot preserve signed-zero details.
    effective_range = range_context if use_range else torch.zeros_like(range_context)
    masked_null = null.clone()
    masked_null.scatter_(1, targets[:, None], 0.0)

    target_one_hot = F.one_hot(targets, num_classes=NUM_TARGETS).to(dtype=null.dtype)
    level_one_hot = F.one_hot(level_index.to(torch.long), num_classes=NUM_LEVELS).to(
        dtype=null.dtype
    )
    mean_input = torch.cat(
        (effective_range, masked_null, target_one_hot, level_one_hot), dim=1
    )
    # Both location and scale condition on the two observed null coordinates.
    # This is required for a fair p(n_j | r, n_-j) versus p(n_j | n_-j)
    # comparison; the only N/F difference is whether range is retained.
    scale_input = torch.cat(
        (effective_range, masked_null, target_one_hot, level_one_hot), dim=1
    )
    if mean_input.shape[1] != MEAN_INPUT_DIM or scale_input.shape[1] != SCALE_INPUT_DIM:
        raise RuntimeError("internal SRN-CPL input dimension invariant failed")
    return MaskedNetworkInputs(mean=mean_input, scale=scale_input, masked_null=masked_null)


def _make_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, HIDDEN_DIM),
        nn.SiLU(),
        nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        nn.SiLU(),
        nn.Linear(HIDDEN_DIM, 1),
    )


class MaskedStudentTCPL(nn.Module):
    """Masked Student-t CPL density with a target-free scale input.

    ``range_context`` and ``null`` are expected to have already been transformed
    by :class:`PerLevelRobustStandardizer`.  The same class is used for the
    range-free (N) and range-aware (F) models; ``use_range=False`` replaces all
    25 range coordinates by exact zeros before either network sees them.
    """

    df: float = STUDENT_T_DF
    scale_floor: float = SCALE_FLOOR

    def __init__(self) -> None:
        super().__init__()
        self.mean_network = _make_mlp(MEAN_INPUT_DIM)
        self.scale_network = _make_mlp(SCALE_INPUT_DIM)

    def forward(
        self,
        range_context: Tensor,
        null: Tensor,
        level_index: Tensor,
        target_index: int | Tensor,
        *,
        use_range: bool,
    ) -> tuple[Tensor, Tensor]:
        inputs = build_masked_inputs(
            range_context,
            null,
            level_index,
            target_index,
            use_range=use_range,
        )
        mu = self.mean_network(inputs.mean).squeeze(-1)
        raw_scale = self.scale_network(inputs.scale).squeeze(-1)
        scale = F.softplus(raw_scale) + self.scale_floor
        return mu, scale


def parameter_count(model: nn.Module) -> int:
    """Return the total number of trainable and frozen scalar parameters."""

    return sum(parameter.numel() for parameter in model.parameters())


def reparameterize_range_context(range_context: Tensor) -> Tensor:
    """Return central range followed by 24 row-major neighbour differences.

    The input is a flattened 5x5 range neighbourhood.  The transform is
    linear and invertible: coordinate zero is the central coefficient and
    every remaining coordinate is ``neighbour - centre``.  It exposes local
    geometry without deleting absolute-luminance information or introducing
    a learned feature choice.
    """

    _require_float_matrix(range_context, "range_context", RANGE_DIM)
    centre_index = RANGE_DIM // 2
    centre = range_context[:, centre_index : centre_index + 1]
    neighbours = torch.cat(
        (range_context[:, :centre_index], range_context[:, centre_index + 1 :]),
        dim=1,
    )
    return torch.cat((centre, neighbours - centre), dim=1)


def inverse_reparameterize_range_context(parameterized: Tensor) -> Tensor:
    """Invert :func:`reparameterize_range_context` exactly up to arithmetic."""

    _require_float_matrix(parameterized, "parameterized", RANGE_DIM)
    centre_index = RANGE_DIM // 2
    centre = parameterized[:, :1]
    neighbours = parameterized[:, 1:] + centre
    return torch.cat(
        (neighbours[:, :centre_index], centre, neighbours[:, centre_index:]),
        dim=1,
    )


def make_matched_model_pair(
    *,
    seed: int = 20260731,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[MaskedStudentTCPL, MaskedStudentTCPL]:
    """Create N/F models with identical architecture and exact initial state."""

    # Do not perturb the caller's global RNG state.  Initialisation occurs on
    # CPU, then the exact clone is moved alongside its source.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model_n = MaskedStudentTCPL()
    model_f = copy.deepcopy(model_n)
    if device is not None or dtype is not None:
        model_n = model_n.to(device=device, dtype=dtype)
        model_f = model_f.to(device=device, dtype=dtype)
    return model_n, model_f


def student_t_nll(
    target: Tensor,
    mean: Tensor,
    scale: Tensor,
    *,
    df: float = STUDENT_T_DF,
) -> Tensor:
    """Elementwise, numerically stable location-scale Student-t NLL."""

    if df <= 0.0 or not math.isfinite(df):
        raise ValueError("df must be finite and positive")
    if torch.any(scale <= 0) or not torch.all(torch.isfinite(scale)):
        raise ValueError("scale must be finite and strictly positive")
    target, mean, scale = torch.broadcast_tensors(target, mean, scale)
    nu = torch.as_tensor(df, dtype=mean.dtype, device=mean.device)
    z = (target - mean) / scale
    log_normalizer = (
        torch.lgamma(0.5 * nu)
        - torch.lgamma(0.5 * (nu + 1.0))
        + 0.5 * (torch.log(nu) + math.log(math.pi))
        + torch.log(scale)
    )
    return log_normalizer + 0.5 * (nu + 1.0) * torch.log1p(z.square() / nu)


def student_t_pit(
    target: Tensor,
    mean: Tensor,
    scale: Tensor,
    *,
    df: float = STUDENT_T_DF,
    allow_scipy_fallback: bool = True,
    eps: float | None = None,
) -> Tensor:
    """Return Student-t probability-integral-transform values.

    PyTorch 2.7 exposes ``StudentT.cdf`` but raises ``NotImplementedError``.
    When that occurs, the optional SciPy fallback runs on detached CPU values;
    PIT values are diagnostic and intentionally non-differentiable.  Set
    ``allow_scipy_fallback=False`` to require a native PyTorch CDF.
    """

    if df <= 0.0 or not math.isfinite(df):
        raise ValueError("df must be finite and positive")
    if torch.any(scale <= 0) or not torch.all(torch.isfinite(scale)):
        raise ValueError("scale must be finite and strictly positive")
    target, mean, scale = torch.broadcast_tensors(target, mean, scale)
    dist = torch.distributions.StudentT(
        df=torch.as_tensor(df, dtype=mean.dtype, device=mean.device),
        loc=mean,
        scale=scale,
    )
    try:
        pit = dist.cdf(target)
    except NotImplementedError:
        if not allow_scipy_fallback:
            raise
        try:
            from scipy import stats
        except ImportError as exc:  # pragma: no cover - EIT includes SciPy.
            raise RuntimeError(
                "Student-t CDF is unavailable in PyTorch and SciPy is not installed"
            ) from exc
        z = ((target - mean) / scale).detach().to(device="cpu", dtype=torch.float64)
        values = stats.t.cdf(z.numpy(), df=df)
        pit = torch.as_tensor(values, dtype=mean.dtype, device=mean.device)
    if eps is not None:
        if not 0.0 < eps < 0.5:
            raise ValueError("eps must lie strictly between 0 and 0.5")
        pit = pit.clamp(min=eps, max=1.0 - eps)
    return pit


@dataclass(frozen=True)
class PerLevelRobustStandardizer:
    """Fit-only per-level median/MAD standardisation for range and null."""

    range_median: Tensor
    range_scale: Tensor
    null_median: Tensor
    null_scale: Tensor
    scale_floor: float

    @classmethod
    def fit(
        cls,
        fit_range_context: Tensor,
        fit_null: Tensor,
        fit_level_index: Tensor,
        *,
        scale_floor: float = 1.0e-6,
    ) -> "PerLevelRobustStandardizer":
        """Fit statistics using only the explicitly supplied fit arrays."""

        _validate_observations(fit_range_context, fit_null, fit_level_index)
        if scale_floor <= 0.0 or not math.isfinite(scale_floor):
            raise ValueError("scale_floor must be finite and positive")

        def fit_block(values: Tensor) -> tuple[Tensor, Tensor]:
            medians: list[Tensor] = []
            scales: list[Tensor] = []
            for level in range(NUM_LEVELS):
                block = values[fit_level_index == level]
                if block.shape[0] == 0:
                    raise ValueError(f"fit arrays contain no rows for level {level}")
                median = torch.median(block, dim=0).values
                mad = torch.median(torch.abs(block - median), dim=0).values
                scale = torch.clamp(MAD_TO_SIGMA * mad, min=scale_floor)
                medians.append(median)
                scales.append(scale)
            return torch.stack(medians), torch.stack(scales)

        with torch.no_grad():
            range_median, range_scale = fit_block(fit_range_context.detach())
            null_median, null_scale = fit_block(fit_null.detach())
        # Detached clones make it impossible for later mutation of a fit array
        # to alter already-fitted statistics through tensor aliasing.
        return cls(
            range_median=range_median.detach().clone(),
            range_scale=range_scale.detach().clone(),
            null_median=null_median.detach().clone(),
            null_scale=null_scale.detach().clone(),
            scale_floor=float(scale_floor),
        )

    def transform(
        self,
        range_context: Tensor,
        null: Tensor,
        level_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply frozen fit statistics to arbitrary observation arrays."""

        _validate_observations(range_context, null, level_index)
        level = level_index.to(torch.long)
        range_median = self.range_median.to(range_context)
        range_scale = self.range_scale.to(range_context)
        null_median = self.null_median.to(null)
        null_scale = self.null_scale.to(null)
        return (
            (range_context - range_median[level]) / range_scale[level],
            (null - null_median[level]) / null_scale[level],
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a clone-only serialization dictionary."""

        return {
            "range_median": self.range_median.detach().clone(),
            "range_scale": self.range_scale.detach().clone(),
            "null_median": self.null_median.detach().clone(),
            "null_scale": self.null_scale.detach().clone(),
            "scale_floor": self.scale_floor,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "PerLevelRobustStandardizer":
        required = {
            "range_median",
            "range_scale",
            "null_median",
            "null_scale",
            "scale_floor",
        }
        if set(state) != required:
            raise ValueError(f"standardizer state keys must be exactly {sorted(required)}")
        result = cls(
            range_median=torch.as_tensor(state["range_median"]).detach().clone(),
            range_scale=torch.as_tensor(state["range_scale"]).detach().clone(),
            null_median=torch.as_tensor(state["null_median"]).detach().clone(),
            null_scale=torch.as_tensor(state["null_scale"]).detach().clone(),
            scale_floor=float(state["scale_floor"]),
        )
        if result.range_median.shape != (NUM_LEVELS, RANGE_DIM):
            raise ValueError("invalid range_median shape")
        if result.range_scale.shape != (NUM_LEVELS, RANGE_DIM):
            raise ValueError("invalid range_scale shape")
        if result.null_median.shape != (NUM_LEVELS, NULL_DIM):
            raise ValueError("invalid null_median shape")
        if result.null_scale.shape != (NUM_LEVELS, NULL_DIM):
            raise ValueError("invalid null_scale shape")
        if torch.any(result.range_scale <= 0) or torch.any(result.null_scale <= 0):
            raise ValueError("all standardizer scales must be positive")
        return result


def fit_per_level_standardizer(
    fit_range_context: Tensor,
    fit_null: Tensor,
    fit_level_index: Tensor,
    *,
    scale_floor: float = 1.0e-6,
) -> PerLevelRobustStandardizer:
    """Functional alias emphasizing that only fit arrays may be supplied."""

    return PerLevelRobustStandardizer.fit(
        fit_range_context,
        fit_null,
        fit_level_index,
        scale_floor=scale_floor,
    )


@dataclass(frozen=True)
class CPLTrainingConfig:
    """Frozen default optimization settings for quick real-only pilots."""

    epochs: int = 40
    batch_size: int = 4096
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 5.0
    seed: int = 20260731

    def validate(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class CPLTrainingResult:
    epoch_nll: tuple[float, ...]
    optimizer: str
    examples_per_epoch: int


def train_masked_student_t_model(
    model: MaskedStudentTCPL,
    standardized_range_context: Tensor,
    standardized_null: Tensor,
    level_index: Tensor,
    *,
    use_range: bool,
    config: CPLTrainingConfig = CPLTrainingConfig(),
) -> CPLTrainingResult:
    """Train one N/F model with deterministic shuffling and AdamW.

    Inputs must already be transformed by fit-only robust statistics.  The
    helper intentionally has no validation data, early stopping, scheduler, or
    model-selection surface; those belong to a separately frozen runner.
    """

    rows = _validate_observations(
        standardized_range_context, standardized_null, level_index
    )
    if rows == 0:
        raise ValueError("training arrays must be non-empty")
    if not isinstance(use_range, bool):
        raise TypeError("use_range must be a Python bool")
    config.validate()

    first_parameter = next(model.parameters())
    device, dtype = first_parameter.device, first_parameter.dtype
    range_values = standardized_range_context.detach().to(device=device, dtype=dtype)
    null_values = standardized_null.detach().to(device=device, dtype=dtype)
    levels = level_index.detach().to(device=device, dtype=torch.long)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    epoch_nll: list[float] = []
    model.train()

    for _ in range(config.epochs):
        order = torch.randperm(rows, generator=generator)
        total_loss = 0.0
        total_targets = 0
        for start in range(0, rows, config.batch_size):
            index = order[start : start + config.batch_size].to(device=device)
            expanded = expand_all_targets(
                range_values[index], null_values[index], levels[index]
            )
            optimizer.zero_grad(set_to_none=True)
            mean, scale = model(
                expanded.range_context,
                expanded.null,
                expanded.level_index,
                expanded.target_index,
                use_range=use_range,
            )
            loss = student_t_nll(expanded.target_value, mean, scale).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite Student-t training loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("non-finite SRN-CPL gradient norm")
            optimizer.step()
            target_count = int(expanded.target_value.numel())
            total_loss += float(loss.detach().cpu()) * target_count
            total_targets += target_count
        epoch_nll.append(total_loss / total_targets)

    return CPLTrainingResult(
        epoch_nll=tuple(epoch_nll),
        optimizer="AdamW",
        examples_per_epoch=rows * NUM_TARGETS,
    )


__all__ = [
    "CPLTrainingConfig",
    "CPLTrainingResult",
    "HIDDEN_DIM",
    "MAD_TO_SIGMA",
    "MaskedNetworkInputs",
    "MaskedStudentTCPL",
    "MaskedTargetBatch",
    "MEAN_INPUT_DIM",
    "NULL_DIM",
    "NUM_LEVELS",
    "NUM_TARGETS",
    "PerLevelRobustStandardizer",
    "RANGE_DIM",
    "SCALE_FLOOR",
    "SCALE_INPUT_DIM",
    "STUDENT_T_DF",
    "build_masked_inputs",
    "expand_all_targets",
    "fit_per_level_standardizer",
    "inverse_reparameterize_range_context",
    "make_matched_model_pair",
    "parameter_count",
    "reparameterize_range_context",
    "student_t_nll",
    "student_t_pit",
    "train_masked_student_t_model",
]
