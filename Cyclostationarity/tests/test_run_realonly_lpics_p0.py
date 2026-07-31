import copy

import numpy as np
import pandas as pd
import pytest

import run_realonly_lpics_p0 as runner
from cyclo_pilot.lpics_features import LPICSPatchField


SOURCES = ("a", "b")


def _gate():
    return {
        "minimum_alias_auc_each_phase": 0.8,
        "minimum_alias_auc_minus_generic_lowpass": 0.2,
        "maximum_median_direct_shift_over_alias_shift": 0.5,
        "minimum_paired_win_rate_each_source_phase": 0.7,
    }


def test_mechanism_summary_distinguishes_alias_from_generic_lowpass():
    rows = []
    for source_index, source in enumerate(SOURCES):
        for index in range(12):
            baseline = 0.01 * index + 0.02 * source_index
            rows.append(
                {
                    "source": source,
                    "original": baseline,
                    "direct": baseline + 0.01,
                    "r00": baseline + 1.0,
                    "r01": baseline + 1.1,
                    "r10": baseline + 1.2,
                    "r11": baseline + 1.3,
                }
            )
    observed = runner.mechanism_summary(
        pd.DataFrame(rows),
        SOURCES,
        _gate(),
    )
    assert observed["passed"]
    assert observed["minimum_alias_auc"] == 1.0
    assert observed["minimum_paired_win_rate"] == 1.0
    assert observed["direct_over_alias_movement_ratio"] < 0.02


def test_mechanism_summary_rejects_zero_alias_movement_without_nonfinite_json():
    frame = pd.DataFrame(
        {
            "source": ["a", "a", "b", "b"],
            "original": [0.0, 1.0, 0.0, 1.0],
            "direct": [0.0, 1.0, 0.0, 1.0],
            "r00": [0.0, 1.0, 0.0, 1.0],
            "r01": [0.0, 1.0, 0.0, 1.0],
            "r10": [0.0, 1.0, 0.0, 1.0],
            "r11": [0.0, 1.0, 0.0, 1.0],
        }
    )
    observed = runner.mechanism_summary(frame, SOURCES, _gate())
    assert not observed["passed"]
    assert observed["direct_over_alias_movement_ratio"] is None


def test_field_density_layout_keeps_band_first_and_all_origins():
    shape = np.arange(4 * 2 * 3 * 5 * 2, dtype=np.float64).reshape(4, 2, 3, 5, 2)
    context = np.arange(4 * 2 * 3 * 5, dtype=np.float64).reshape(4, 2, 3, 5)
    valid = np.ones_like(context, dtype=bool)
    observed_shape, observed_context, observed_valid = runner.field_density_layout(
        LPICSPatchField(shape=shape, logtrace=context, valid=valid)
    )
    assert observed_shape.shape == (2, 60, 2)
    assert observed_context.shape == (2, 60)
    assert observed_valid.shape == (2, 60)
    np.testing.assert_array_equal(observed_shape[1, :15], shape[0, 1].reshape(-1, 2))


def test_worst_source_higher_threshold_and_heldout_fpr_are_fixed():
    protocol = {
        "data": {"sources": ["a", "b"]},
        "threshold": {"source_quantile": 0.75},
        "heldout_real_gate": {
            "source_macro_fpr_at_most": 0.25,
            "each_source_fpr_at_most": 0.5,
        },
    }
    calibration = pd.DataFrame(
        {
            "source": ["a"] * 4 + ["b"] * 4,
            "score": [0.0, 1.0, 2.0, 3.0, 0.0, 2.0, 4.0, 6.0],
        }
    )
    threshold = runner.calibrate_threshold(calibration, protocol)
    assert threshold["source_quantiles"] == {"a": 3.0, "b": 6.0}
    assert threshold["fixed_threshold"] == 6.0
    heldout = pd.DataFrame(
        {"source": ["a", "a", "b", "b"], "score": [1.0, 7.0, 5.0, 8.0]}
    )
    gate = runner.heldout_real_gate(heldout, 6.0, protocol)
    assert gate["source_fpr"] == {"a": 0.5, "b": 0.5}
    assert not gate["passed"]


def test_analytic_identity_audit_passes_fixed_operator():
    rng = np.random.default_rng(150)
    residual = rng.normal(size=(9, 72, 76))
    protocol = {
        "representation": {"central_border_crop_each_side": 8},
        "matched_multirate_control": {"required_fp64_identity_tolerance": 1e-12},
    }
    observed = runner.analytic_identity_audit(residual, protocol)
    assert observed["passed"]
    assert observed["maximum_mean_reconstruction_minus_direct"] < 1e-12
    assert observed["maximum_alias_sum"] < 1e-12
