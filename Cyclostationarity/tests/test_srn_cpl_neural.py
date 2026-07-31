from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from scipy import stats

from cyclo_pilot.srn_cpl_neural import (
    MEAN_INPUT_DIM,
    SCALE_INPUT_DIM,
    CPLTrainingConfig,
    MaskedStudentTCPL,
    PerLevelRobustStandardizer,
    build_masked_inputs,
    expand_all_targets,
    make_matched_model_pair,
    parameter_count,
    inverse_reparameterize_range_context,
    reparameterize_range_context,
    student_t_nll,
    student_t_pit,
    train_masked_student_t_model,
)


def test_range_reparameterization_is_fixed_and_invertible() -> None:
    raw = torch.arange(3 * 25, dtype=torch.float64).reshape(3, 25)
    transformed = reparameterize_range_context(raw)
    torch.testing.assert_close(transformed[:, 0], raw[:, 12])
    torch.testing.assert_close(transformed[:, 1], raw[:, 0] - raw[:, 12])
    torch.testing.assert_close(
        inverse_reparameterize_range_context(transformed), raw
    )


def _batch(rows: int = 12, *, dtype: torch.dtype = torch.float64):
    generator = torch.Generator().manual_seed(91)
    range_context = torch.randn(rows, 25, generator=generator, dtype=dtype)
    null = torch.randn(rows, 3, generator=generator, dtype=dtype)
    levels = torch.arange(rows, dtype=torch.long) % 3
    targets = torch.arange(rows, dtype=torch.long) % 3
    return range_context, null, levels, targets


def test_target_value_is_absent_from_both_network_inputs_and_predictions():
    range_context, null, levels, targets = _batch()
    changed = null.clone()
    changed.scatter_add_(
        1,
        targets[:, None],
        torch.full((null.shape[0], 1), 10_000.0, dtype=null.dtype),
    )

    inputs_a = build_masked_inputs(
        range_context, null, levels, targets, use_range=True
    )
    inputs_b = build_masked_inputs(
        range_context, changed, levels, targets, use_range=True
    )
    assert inputs_a.mean.shape[1] == MEAN_INPUT_DIM == 34
    assert inputs_a.scale.shape[1] == SCALE_INPUT_DIM == 34
    assert torch.equal(inputs_a.mean, inputs_b.mean)
    assert torch.equal(inputs_a.scale, inputs_b.scale)
    assert torch.count_nonzero(inputs_a.masked_null.gather(1, targets[:, None])) == 0

    model = MaskedStudentTCPL().double().eval()
    with torch.no_grad():
        mean_a, scale_a = model(
            range_context, null, levels, targets, use_range=True
        )
        mean_b, scale_b = model(
            range_context, changed, levels, targets, use_range=True
        )
    assert torch.equal(mean_a, mean_b)
    assert torch.equal(scale_a, scale_b)


def test_all_target_expansion_separates_response_and_masks_inside_model():
    range_context, null, levels, _ = _batch(rows=5)
    expanded = expand_all_targets(range_context, null, levels)
    assert expanded.range_context.shape == (15, 25)
    assert expanded.null.shape == (15, 3)
    assert expanded.target_index.tolist() == [0, 1, 2] * 5
    expected = null.reshape(-1)
    assert torch.equal(expanded.target_value, expected)
    inputs = build_masked_inputs(
        expanded.range_context,
        expanded.null,
        expanded.level_index,
        expanded.target_index,
        use_range=True,
    )
    assert torch.count_nonzero(
        inputs.masked_null.gather(1, expanded.target_index[:, None])
    ) == 0


def test_n_f_models_are_isomorphic_and_have_identical_initialization():
    model_n, model_f = make_matched_model_pair(seed=123)
    assert type(model_n) is type(model_f)
    assert parameter_count(model_n) == parameter_count(model_f)
    assert list(model_n.state_dict()) == list(model_f.state_dict())
    for value_n, value_f in zip(model_n.state_dict().values(), model_f.state_dict().values()):
        assert torch.equal(value_n, value_f)
        assert value_n.data_ptr() != value_f.data_ptr()


def test_range_free_forward_is_strictly_invariant_to_arbitrary_range():
    range_context, null, levels, targets = _batch(dtype=torch.float32)
    model = MaskedStudentTCPL().eval()
    alternate = torch.randn_like(range_context) * 1.0e6 - 31.0
    with torch.no_grad():
        mean_a, scale_a = model(
            range_context, null, levels, targets, use_range=False
        )
        mean_b, scale_b = model(alternate, null, levels, targets, use_range=False)
    assert torch.equal(mean_a, mean_b)
    assert torch.equal(scale_a, scale_b)


def test_scale_branch_can_use_non_target_null_but_not_target_value():
    range_context, null, levels, _ = _batch(dtype=torch.float32)
    targets = torch.zeros(null.shape[0], dtype=torch.long)
    model = MaskedStudentTCPL().eval()
    # Make the path from masked-null coordinate 1 to raw scale explicit, so
    # this test proves architectural reachability rather than relying on a
    # chance difference under random initialization.
    with torch.no_grad():
        for parameter in model.scale_network.parameters():
            parameter.zero_()
        model.scale_network[0].weight[0, 25 + 1] = 1.0
        model.scale_network[2].weight[0, 0] = 1.0
        model.scale_network[4].weight[0, 0] = 1.0
    alternate_non_target = null.clone()
    alternate_non_target[:, 1] += 3.0
    alternate_target = null.clone()
    alternate_target[:, 0] += 10_000.0
    with torch.no_grad():
        _, scale_a = model(range_context, null, levels, targets, use_range=True)
        _, scale_non_target = model(
            range_context, alternate_non_target, levels, targets, use_range=True
        )
        _, scale_target = model(
            range_context, alternate_target, levels, targets, use_range=True
        )
    assert torch.any(scale_a != scale_non_target)
    assert torch.equal(scale_a, scale_target)
    assert torch.all(scale_a > 1.0e-3)


def test_student_t_nll_matches_scipy_location_scale_parameterization():
    target = torch.tensor([-7.0, -0.1, 0.0, 2.4, 20.0], dtype=torch.float64)
    mean = torch.tensor([0.3, -0.4, 0.0, 1.1, -3.0], dtype=torch.float64)
    scale = torch.tensor([0.2, 1.7, 3.0, 0.7, 8.0], dtype=torch.float64)
    actual = student_t_nll(target, mean, scale, df=5.0).numpy()
    z = ((target - mean) / scale).numpy()
    expected = -(stats.t.logpdf(z, df=5.0) - np.log(scale.numpy()))
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=2.0e-13)

    pit = student_t_pit(target, mean, scale, df=5.0)
    np.testing.assert_allclose(pit.numpy(), stats.t.cdf(z, df=5.0), rtol=2.0e-13)


def test_student_t_loss_and_network_gradients_are_finite():
    range_context, null, levels, _ = _batch(rows=15, dtype=torch.float32)
    expanded = expand_all_targets(range_context, null, levels)
    model = MaskedStudentTCPL()
    mean, scale = model(
        expanded.range_context,
        expanded.null,
        expanded.level_index,
        expanded.target_index,
        use_range=True,
    )
    loss = student_t_nll(expanded.target_value, mean, scale).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.all(torch.isfinite(parameter.grad)) for parameter in model.parameters())


def test_standardizer_is_fit_only_per_level_and_is_not_aliased():
    fit_range, fit_null, fit_levels, _ = _batch(rows=30)
    heldout_range = torch.full((9, 25), 1.0e9, dtype=torch.float64)
    heldout_null = torch.full((9, 3), -1.0e9, dtype=torch.float64)
    heldout_levels = torch.arange(9, dtype=torch.long) % 3

    standardizer = PerLevelRobustStandardizer.fit(
        fit_range, fit_null, fit_levels
    )
    frozen_state = copy.deepcopy(standardizer.state_dict())
    transformed_range, transformed_null = standardizer.transform(
        heldout_range, heldout_null, heldout_levels
    )
    assert transformed_range.shape == heldout_range.shape
    assert transformed_null.shape == heldout_null.shape
    # Neither transforming extreme held-out data nor mutating the original fit
    # tensors is allowed to change the already fitted statistics.
    fit_range.add_(5.0e8)
    fit_null.mul_(0.0)
    state_after = standardizer.state_dict()
    for key in ("range_median", "range_scale", "null_median", "null_scale"):
        assert torch.equal(frozen_state[key], state_after[key])

    contaminated = PerLevelRobustStandardizer.fit(
        torch.cat((fit_range, heldout_range)),
        torch.cat((fit_null, heldout_null)),
        torch.cat((fit_levels, heldout_levels)),
    )
    assert not torch.equal(standardizer.range_median, contaminated.range_median)


def test_fixed_training_helper_uses_adamw_and_keeps_parameters_finite():
    range_context, null, levels, _ = _batch(rows=18, dtype=torch.float32)
    model = MaskedStudentTCPL()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = train_masked_student_t_model(
        model,
        range_context,
        null,
        levels,
        use_range=True,
        config=CPLTrainingConfig(epochs=2, batch_size=7, seed=44),
    )
    assert result.optimizer == "AdamW"
    assert result.examples_per_epoch == 18 * 3
    assert len(result.epoch_nll) == 2
    assert np.all(np.isfinite(result.epoch_nll))
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert all(torch.all(torch.isfinite(value)) for value in model.state_dict().values())


def test_standardizer_requires_every_frozen_level():
    range_context, null, levels, _ = _batch(rows=6)
    levels[:] = levels % 2
    with pytest.raises(ValueError, match="no rows for level 2"):
        PerLevelRobustStandardizer.fit(range_context, null, levels)
