"""Content-level divisive normalization for SRN conditional likelihoods.

CLDN factors a deterministic, target-free local activity from each Haar null
prediction problem.  The learned models operate on dimensionless range shape
and observed-null ratios.  In particular, changing the held-out target
``h_j`` cannot alter activity, network inputs, predicted location, or predicted
scale.  This invariant is structural rather than an empirical convention.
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
HIDDEN_DIM = 64
INPUT_DIM = RANGE_DIM + NULL_DIM + NUM_TARGETS + NUM_LEVELS
STUDENT_T_DF = 5.0
NORMALIZED_SCALE_FLOOR = 1.0e-3
EPSILON_QUANTILE = 0.01
EPSILON_FLOOR = 1.0e-6


def _require_float_matrix(value: Tensor, name: str, columns: int) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 2 or value.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype")
    if not torch.all(torch.isfinite(value)):
        raise ValueError(f"{name} must be finite")


def _require_indices(value: Tensor, name: str, rows: int, upper: int) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 1 or value.shape[0] != rows:
        raise ValueError(f"{name} must have shape [N]")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must have an integer dtype")
    result = value.to(dtype=torch.long)
    if rows and (torch.any(result < 0) or torch.any(result >= upper)):
        raise ValueError(f"{name} values must lie in [0, {upper - 1}]")
    return result


def _normalise_targets(
    target_index: int | Tensor, rows: int, device: torch.device
) -> Tensor:
    if isinstance(target_index, int):
        if not 0 <= target_index < NUM_TARGETS:
            raise ValueError("target_index is outside the three Haar nulls")
        return torch.full((rows,), target_index, dtype=torch.long, device=device)
    result = _require_indices(target_index, "target_index", rows, NUM_TARGETS)
    if result.device != device:
        raise ValueError("target_index must share the observation device")
    return result


def _validate_observations(
    range_context: Tensor, null: Tensor, level_index: Tensor
) -> tuple[int, Tensor]:
    _require_float_matrix(range_context, "range_context", RANGE_DIM)
    _require_float_matrix(null, "null", NULL_DIM)
    rows = int(range_context.shape[0])
    if null.shape[0] != rows:
        raise ValueError("range_context and null row counts differ")
    if range_context.device != null.device or range_context.dtype != null.dtype:
        raise ValueError("range_context and null must share device and dtype")
    levels = _require_indices(level_index, "level_index", rows, NUM_LEVELS)
    if levels.device != range_context.device:
        raise ValueError("level_index must share the observation device")
    return rows, levels


def _validate_epsilon(epsilon_by_level: Tensor, reference: Tensor) -> Tensor:
    epsilon = torch.as_tensor(epsilon_by_level, device=reference.device, dtype=reference.dtype)
    if epsilon.shape != (NUM_LEVELS,):
        raise ValueError(f"epsilon_by_level must have shape [{NUM_LEVELS}]")
    if torch.any(epsilon <= 0) or not torch.all(torch.isfinite(epsilon)):
        raise ValueError("epsilon_by_level must be finite and strictly positive")
    return epsilon


@dataclass(frozen=True)
class CLDNInputs:
    """Dimensionless inputs and deterministic scale for one masked task."""

    network: Tensor
    range_shape: Tensor
    observed_null_ratio: Tensor
    masked_null: Tensor
    activity: Tensor
    target_index: Tensor
    level_index: Tensor


def build_cldn_inputs(
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
    target_index: int | Tensor,
    epsilon_by_level: Tensor,
    *,
    use_range_shape: bool,
) -> CLDNInputs:
    """Build target-free divisively normalised conditional inputs.

    For target ``j`` the activity is

    ``sqrt(eps_l**2 + .5*mean((r-rbar)**2) + .5*mean_{k!=j}(h_k**2))``.

    The target slot is destroyed before either the activity or network input
    is computed.  ``scatter`` is used rather than multiplication by a mask so
    autograd has an exact zero path from ``h_j`` to every predictor output.
    """

    rows, levels = _validate_observations(range_context, null, level_index)
    targets = _normalise_targets(target_index, rows, null.device)
    epsilon = _validate_epsilon(epsilon_by_level, range_context)
    if not isinstance(use_range_shape, bool):
        raise TypeError("use_range_shape must be a Python bool")

    masked_null = null.clone()
    masked_null.scatter_(1, targets[:, None], 0.0)
    sibling_energy = masked_null.square().sum(dim=1) / float(NULL_DIM - 1)

    range_mean = range_context.mean(dim=1)
    range_variance = (range_context - range_mean[:, None]).square().mean(dim=1)
    activity = torch.sqrt(
        epsilon[levels].square() + 0.5 * range_variance + 0.5 * sibling_energy
    )

    centre_index = RANGE_DIM // 2
    centre = range_context[:, centre_index]
    neighbours = torch.cat(
        (range_context[:, :centre_index], range_context[:, centre_index + 1 :]),
        dim=1,
    )
    geometry = torch.cat(
        ((centre - range_mean)[:, None], neighbours - centre[:, None]), dim=1
    ) / activity[:, None]
    effective_geometry = geometry if use_range_shape else torch.zeros_like(geometry)
    observed_ratio = masked_null / activity[:, None]
    target_one_hot = F.one_hot(targets, num_classes=NUM_TARGETS).to(null.dtype)
    level_one_hot = F.one_hot(levels, num_classes=NUM_LEVELS).to(null.dtype)
    network = torch.cat(
        (effective_geometry, observed_ratio, target_one_hot, level_one_hot), dim=1
    )
    if network.shape != (rows, INPUT_DIM):
        raise RuntimeError("internal CLDN input dimension invariant failed")
    if not torch.all(torch.isfinite(network)) or not torch.all(torch.isfinite(activity)):
        raise FloatingPointError("non-finite CLDN input")
    return CLDNInputs(
        network=network,
        range_shape=effective_geometry,
        observed_null_ratio=observed_ratio,
        masked_null=masked_null,
        activity=activity,
        target_index=targets,
        level_index=levels,
    )


def cldn_target(null: Tensor, target_index: int | Tensor, activity: Tensor) -> Tensor:
    """Return dimensionless response ``h_j / a_j`` separately from inputs."""

    _require_float_matrix(null, "null", NULL_DIM)
    targets = _normalise_targets(target_index, len(null), null.device)
    if activity.shape != (len(null),) or torch.any(activity <= 0):
        raise ValueError("activity must be a positive vector matching null")
    return null.gather(1, targets[:, None]).squeeze(1) / activity


def unregularized_activity(
    range_context: Tensor, null: Tensor, target_index: int | Tensor
) -> Tensor:
    """Return the target-free activity before adding ``epsilon_l``."""

    dummy_level = torch.zeros(len(range_context), dtype=torch.long, device=range_context.device)
    _validate_observations(range_context, null, dummy_level)
    targets = _normalise_targets(target_index, len(null), null.device)
    masked_null = null.clone()
    masked_null.scatter_(1, targets[:, None], 0.0)
    sibling_energy = masked_null.square().sum(dim=1) / float(NULL_DIM - 1)
    range_mean = range_context.mean(dim=1, keepdim=True)
    range_variance = (range_context - range_mean).square().mean(dim=1)
    return torch.sqrt(torch.clamp(0.5 * range_variance + 0.5 * sibling_energy, min=0.0))


def fit_activity_epsilon(
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
    *,
    quantile: float = EPSILON_QUANTILE,
    floor: float = EPSILON_FLOOR,
) -> Tensor:
    """Fit one epsilon per level from model-train tokens only.

    The fitted statistic is the linear q01 of the unregularized, target-free
    activity pooled equally over the three masked tasks.  Callers are
    responsible for supplying only the frozen model-train role.
    """

    _, levels = _validate_observations(range_context, null, level_index)
    if quantile != EPSILON_QUANTILE:
        raise ValueError(f"CLDN epsilon quantile is frozen at {EPSILON_QUANTILE}")
    if floor != EPSILON_FLOOR:
        raise ValueError(f"CLDN epsilon floor is frozen at {EPSILON_FLOOR}")
    fitted = []
    with torch.no_grad():
        for level in range(NUM_LEVELS):
            mask = levels == level
            if not torch.any(mask):
                raise ValueError(f"model-train arrays contain no level {level}")
            r = range_context[mask]
            h = null[mask]
            chunks = [unregularized_activity(r, h, target) for target in range(NUM_TARGETS)]
            values = torch.cat(chunks).to(dtype=torch.float64)
            epsilon = torch.quantile(values, quantile, interpolation="linear")
            fitted.append(torch.clamp(epsilon, min=floor))
    result = torch.stack(fitted).to(dtype=range_context.dtype, device=range_context.device)
    if torch.any(result <= 0) or not torch.all(torch.isfinite(result)):
        raise FloatingPointError("invalid fitted CLDN epsilon")
    return result


def _make_mlp() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(INPUT_DIM, HIDDEN_DIM),
        nn.SiLU(),
        nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        nn.SiLU(),
        nn.Linear(HIDDEN_DIM, 1),
    )


@dataclass(frozen=True)
class CLDNPrediction:
    normalized_mean: Tensor
    normalized_scale: Tensor
    raw_mean: Tensor
    raw_scale: Tensor
    activity: Tensor
    inputs: CLDNInputs


class CLDNStudentTCPL(nn.Module):
    """Matched Student-t conditional factor operating in CLDN coordinates."""

    df: float = STUDENT_T_DF
    normalized_scale_floor: float = NORMALIZED_SCALE_FLOOR

    def __init__(self) -> None:
        super().__init__()
        self.mean_network = _make_mlp()
        self.scale_network = _make_mlp()

    def forward(
        self,
        range_context: Tensor,
        null: Tensor,
        level_index: Tensor,
        target_index: int | Tensor,
        epsilon_by_level: Tensor,
        *,
        use_range_shape: bool,
    ) -> CLDNPrediction:
        inputs = build_cldn_inputs(
            range_context,
            null,
            level_index,
            target_index,
            epsilon_by_level,
            use_range_shape=use_range_shape,
        )
        normalized_mean = self.mean_network(inputs.network).squeeze(-1)
        normalized_scale = (
            F.softplus(self.scale_network(inputs.network).squeeze(-1))
            + self.normalized_scale_floor
        )
        return CLDNPrediction(
            normalized_mean=normalized_mean,
            normalized_scale=normalized_scale,
            raw_mean=inputs.activity * normalized_mean,
            raw_scale=inputs.activity * normalized_scale,
            activity=inputs.activity,
            inputs=inputs,
        )


def student_t_nll(
    target: Tensor,
    mean: Tensor,
    scale: Tensor,
    *,
    df: float = STUDENT_T_DF,
) -> Tensor:
    """Elementwise location-scale Student-t negative log likelihood."""

    if df <= 0 or not math.isfinite(df):
        raise ValueError("df must be finite and positive")
    if torch.any(scale <= 0) or not torch.all(torch.isfinite(scale)):
        raise ValueError("scale must be finite and positive")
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


def cldn_raw_nll(target_y: Tensor, prediction: CLDNPrediction) -> Tensor:
    """Raw-coordinate NLL: ``log(a) + NLL(y; m, tau)``."""

    return torch.log(prediction.activity) + student_t_nll(
        target_y, prediction.normalized_mean, prediction.normalized_scale
    )


def make_matched_cldn_pair(
    *,
    seed: int = 20260731,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[CLDNStudentTCPL, CLDNStudentTCPL]:
    """Create activity-only A and full-shape F with identical initial state."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model_a = CLDNStudentTCPL()
    model_f = copy.deepcopy(model_a)
    if device is not None or dtype is not None:
        model_a = model_a.to(device=device, dtype=dtype)
        model_f = model_f.to(device=device, dtype=dtype)
    return model_a, model_f


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


@dataclass(frozen=True)
class CLDNTrainingConfig:
    epochs: int = 8
    batch_size: int = 4096
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 5.0
    seed: int = 20260731

    def validate(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer constants")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class CLDNTrainingResult:
    epoch_raw_nll: tuple[float, ...]
    examples_per_epoch: int
    optimizer: str = "AdamW"


def train_cldn_model(
    model: CLDNStudentTCPL,
    range_context: Tensor,
    null: Tensor,
    level_index: Tensor,
    epsilon_by_level: Tensor,
    *,
    use_range_shape: bool,
    config: CLDNTrainingConfig = CLDNTrainingConfig(),
) -> CLDNTrainingResult:
    """Train one matched factor with deterministic all-target expansion."""

    rows, levels = _validate_observations(range_context, null, level_index)
    _validate_epsilon(epsilon_by_level, range_context)
    config.validate()
    if not isinstance(use_range_shape, bool):
        raise TypeError("use_range_shape must be a Python bool")
    if rows == 0:
        raise ValueError("training arrays are empty")

    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history: list[float] = []
    for epoch in range(config.epochs):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(config.seed + epoch)
        order = torch.randperm(rows, generator=generator)
        total, count = 0.0, 0
        model.train()
        for start in range(0, rows, config.batch_size):
            selected = order[start : start + config.batch_size]
            batch_range = range_context[selected]
            batch_null = null[selected]
            batch_level = levels[selected]
            repeat = NUM_TARGETS
            expanded_range = batch_range.repeat_interleave(repeat, dim=0).to(device)
            expanded_null = batch_null.repeat_interleave(repeat, dim=0).to(device)
            expanded_level = batch_level.repeat_interleave(repeat, dim=0).to(device)
            targets = torch.arange(NUM_TARGETS).repeat(len(selected)).to(device)
            prediction = model(
                expanded_range,
                expanded_null,
                expanded_level,
                targets,
                epsilon_by_level.to(device),
                use_range_shape=use_range_shape,
            )
            target_y = cldn_target(expanded_null, targets, prediction.activity)
            loss_values = cldn_raw_nll(target_y, prediction).float()
            loss = loss_values.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite CLDN training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            total += float(loss_values.detach().sum().cpu())
            count += int(loss_values.numel())
        history.append(total / count)
    return CLDNTrainingResult(tuple(history), rows * NUM_TARGETS)


@dataclass(frozen=True)
class CLDNCheckpointMetadata:
    epsilon_by_level: Tensor

    def state_dict(self) -> dict[str, Any]:
        return {"epsilon_by_level": self.epsilon_by_level.detach().cpu().clone()}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "CLDNCheckpointMetadata":
        if set(state) != {"epsilon_by_level"}:
            raise ValueError("invalid CLDN metadata keys")
        epsilon = torch.as_tensor(state["epsilon_by_level"]).detach().clone()
        if epsilon.shape != (NUM_LEVELS,) or torch.any(epsilon <= 0):
            raise ValueError("invalid checkpoint epsilon")
        return cls(epsilon_by_level=epsilon)


__all__ = [
    "CLDNCheckpointMetadata",
    "CLDNInputs",
    "CLDNPrediction",
    "CLDNStudentTCPL",
    "CLDNTrainingConfig",
    "CLDNTrainingResult",
    "EPSILON_FLOOR",
    "EPSILON_QUANTILE",
    "HIDDEN_DIM",
    "INPUT_DIM",
    "NORMALIZED_SCALE_FLOOR",
    "NUM_LEVELS",
    "NUM_TARGETS",
    "RANGE_DIM",
    "STUDENT_T_DF",
    "build_cldn_inputs",
    "cldn_raw_nll",
    "cldn_target",
    "fit_activity_epsilon",
    "make_matched_cldn_pair",
    "parameter_count",
    "student_t_nll",
    "train_cldn_model",
    "unregularized_activity",
]
