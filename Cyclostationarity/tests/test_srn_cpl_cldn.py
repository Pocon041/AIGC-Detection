from __future__ import annotations

import torch

from cyclo_pilot.srn_cpl_cldn import (
    EPSILON_FLOOR,
    EPSILON_QUANTILE,
    build_cldn_inputs,
    cldn_raw_nll,
    cldn_target,
    fit_activity_epsilon,
    make_matched_cldn_pair,
    student_t_nll,
)


def _observations(rows: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(29)
    range_context = torch.randn(rows, 25, generator=generator)
    null = torch.randn(rows, 3, generator=generator)
    levels = torch.arange(rows) % 3
    return range_context, null, levels


def test_target_value_cannot_change_activity_inputs_or_prediction() -> None:
    range_context, null, levels = _observations()
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0])
    epsilon = torch.tensor([0.03, 0.05, 0.07])
    model_a, model_f = make_matched_cldn_pair(seed=41)

    changed = null.clone()
    changed.scatter_add_(
        1, targets[:, None], torch.linspace(10.0, 70.0, len(null))[:, None]
    )
    for model, use_range in ((model_a, False), (model_f, True)):
        before = model(
            range_context, null, levels, targets, epsilon, use_range_shape=use_range
        )
        after = model(
            range_context, changed, levels, targets, epsilon, use_range_shape=use_range
        )
        torch.testing.assert_close(before.activity, after.activity, rtol=0, atol=0)
        torch.testing.assert_close(before.inputs.network, after.inputs.network, rtol=0, atol=0)
        torch.testing.assert_close(before.raw_mean, after.raw_mean, rtol=0, atol=0)
        torch.testing.assert_close(before.raw_scale, after.raw_scale, rtol=0, atol=0)
        assert not torch.equal(
            cldn_target(null, targets, before.activity),
            cldn_target(changed, targets, after.activity),
        )


def test_target_gradient_to_activity_inputs_mu_and_scale_is_exact_zero() -> None:
    range_context, null, levels = _observations()
    range_context.requires_grad_(True)
    null.requires_grad_(True)
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0])
    epsilon = torch.tensor([0.03, 0.05, 0.07])
    _, model = make_matched_cldn_pair(seed=43)
    prediction = model(
        range_context, null, levels, targets, epsilon, use_range_shape=True
    )
    objective = (
        prediction.activity.sum()
        + prediction.inputs.network.sum()
        + prediction.raw_mean.sum()
        + prediction.raw_scale.sum()
    )
    objective.backward()
    assert null.grad is not None
    target_gradient = null.grad.gather(1, targets[:, None]).squeeze(1)
    torch.testing.assert_close(target_gradient, torch.zeros_like(target_gradient), rtol=0, atol=0)


def test_activity_only_branch_erases_shape_but_keeps_same_activity_and_siblings() -> None:
    range_context, null, levels = _observations()
    targets = torch.arange(len(null)) % 3
    epsilon = torch.tensor([0.03, 0.05, 0.07])
    activity_only = build_cldn_inputs(
        range_context,
        null,
        levels,
        targets,
        epsilon,
        use_range_shape=False,
    )
    full = build_cldn_inputs(
        range_context,
        null,
        levels,
        targets,
        epsilon,
        use_range_shape=True,
    )
    torch.testing.assert_close(activity_only.activity, full.activity, rtol=0, atol=0)
    torch.testing.assert_close(
        activity_only.observed_null_ratio, full.observed_null_ratio, rtol=0, atol=0
    )
    assert torch.count_nonzero(activity_only.range_shape) == 0
    assert torch.count_nonzero(full.range_shape) > 0


def test_raw_nll_identity_includes_log_activity_jacobian() -> None:
    range_context, null, levels = _observations()
    targets = torch.arange(len(null)) % 3
    epsilon = torch.tensor([0.03, 0.05, 0.07])
    _, model = make_matched_cldn_pair(seed=47)
    prediction = model(
        range_context, null, levels, targets, epsilon, use_range_shape=True
    )
    target_y = cldn_target(null, targets, prediction.activity)
    target_raw = null.gather(1, targets[:, None]).squeeze(1)
    direct = student_t_nll(target_raw, prediction.raw_mean, prediction.raw_scale)
    factored = cldn_raw_nll(target_y, prediction)
    torch.testing.assert_close(direct, factored, rtol=2e-6, atol=2e-6)


def test_epsilon_is_fitted_per_level_at_frozen_q01() -> None:
    range_context, null, levels = _observations(90)
    fitted = fit_activity_epsilon(
        range_context,
        null,
        levels,
        quantile=EPSILON_QUANTILE,
        floor=EPSILON_FLOOR,
    )
    assert fitted.shape == (3,)
    assert torch.all(torch.isfinite(fitted))
    assert torch.all(fitted >= EPSILON_FLOOR)


def test_matched_activity_and_full_models_have_identical_initial_state() -> None:
    model_a, model_f = make_matched_cldn_pair(seed=53)
    for (name_a, value_a), (name_f, value_f) in zip(
        model_a.state_dict().items(), model_f.state_dict().items(), strict=True
    ):
        assert name_a == name_f
        torch.testing.assert_close(value_a, value_f, rtol=0, atol=0)
