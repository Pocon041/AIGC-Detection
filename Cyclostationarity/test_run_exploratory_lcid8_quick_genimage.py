from __future__ import annotations

import csv
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cyclo_pilot.lcid8 import RESIDUAL_SHAPE, patch_concentration
from run_exploratory_lcid8_quick_genimage import (
    SCORE_NAMES,
    auc_table,
    dense_f_fields,
    diagnostic_scores_from_dense_z,
    load_frozen_f,
    read_protocol,
    verify_frozen_inputs,
)
from run_exploratory_srn_level1_aggregation_third_block import (
    level1_residual_field,
    raw_candidate_scores,
)


PROTOCOL_PATH = Path("lcid8_quick_genimage_protocol_v1.json")
RUNNER_PATH = Path("run_exploratory_lcid8_quick_genimage.py")


def test_protocol_is_frozen_without_target_output() -> None:
    protocol = read_protocol(PROTOCOL_PATH)
    third = verify_frozen_inputs(protocol, RUNNER_PATH)
    assert protocol["evaluation"]["primary"] == "LCID8"
    assert protocol["evaluation"]["diagnostics"] == ["low_D1", "OW99"]
    assert protocol["evaluation"]["score_fit_images"] == 0
    assert protocol["evaluation"]["threshold_calibration_images"] == 0
    assert protocol["evaluation"]["LCID8_advancement"] == {
        "minimum_macro_auroc": 0.75,
        "minimum_generator_auroc": 0.60,
        "each_generator_strictly_above": 0.5,
        "go": "all three requirements must pass; this is an exploratory Go threshold and has no confidence interval",
        "no_go": "stop LCID8; do not flip its sign, change its 8x8 window, redefine its residual, or tune on this cohort",
    }
    assert third["selection"]["historical_paths_excluded"] == 1792
    assert not Path(protocol["outputs"]["directory"]).exists()


def test_majorization_fixes_higher_concentration_direction() -> None:
    uniform = np.ones((8, 8), dtype=np.float64)
    concentrated = np.zeros((8, 8), dtype=np.float64)
    concentrated[2, 5] = 1.0
    uniform_score, uniform_invalid = patch_concentration(uniform)
    concentrated_score, concentrated_invalid = patch_concentration(concentrated)
    assert not uniform_invalid and not concentrated_invalid
    assert uniform_score == pytest.approx(0.0, abs=1.0e-14)
    assert concentrated_score == pytest.approx(1.0, abs=1.0e-14)
    assert concentrated_score > uniform_score


def test_dense_subsample_diagnostics_equal_existing_stride2_formulas() -> None:
    rng = np.random.default_rng(2026073116)
    dense_z = rng.standard_t(df=5.0, size=RESIDUAL_SHAPE)
    quick = diagnostic_scores_from_dense_z(dense_z)
    old = raw_candidate_scores(dense_z[:, ::2, ::2, :])
    assert quick["low_D1"] == pytest.approx(old["low_D1"], abs=1.0e-12)
    assert quick["OW99"] == pytest.approx(old["OW99"], abs=1.0e-12)


def test_diagnostic_subsample_is_origin_row_column_target_exact() -> None:
    dense = np.arange(np.prod(RESIDUAL_SHAPE), dtype=np.float64).reshape(
        RESIDUAL_SHAPE
    )
    subsampled = dense[:, ::2, ::2, :]
    assert subsampled.shape == (4, 64, 64, 3)
    np.testing.assert_array_equal(subsampled[0, 0, 0], dense[0, 0, 0])
    np.testing.assert_array_equal(subsampled[2, 7, 11], dense[2, 14, 22])
    np.testing.assert_array_equal(subsampled[3, 63, 63], dense[3, 126, 126])


def test_auc_table_reports_primary_and_fake_informed_diagnostics() -> None:
    rows = []
    for value in (0.0, 0.1):
        rows.append(
            {
                "label": "real",
                "generator": "real",
                "LCID8": value,
                "low_D1": value,
                "OW99": value,
            }
        )
    generators = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
    for index, generator in enumerate(generators):
        for value in (1.0 + index, 2.0 + index):
            rows.append(
                {
                    "label": "fake",
                    "generator": generator,
                    "LCID8": value,
                    "low_D1": value,
                    "OW99": value,
                }
            )
    result = auc_table(rows, SCORE_NAMES)
    assert result["LCID8"]["role"] == "primary"
    assert result["low_D1"]["role"] == "fake_informed_diagnostic"
    assert result["OW99"]["role"] == "fake_informed_diagnostic"
    assert all(result[name]["macro_auroc"] == 1.0 for name in SCORE_NAMES)


def test_one_fresh_real_dense_forward_subsample_matches_old_stride2() -> None:
    """Integration guard: one dense F call must reproduce both old diagnostics."""

    protocol = read_protocol(PROTOCOL_PATH)
    manifest_path = Path(
        "outputs/realonly_srn_cpl_ecg_d0/fresh_real_manifest.csv"
    )
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(row for row in csv.DictReader(handle) if row["role"] == "score_fit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, standardizer, n1_protocol = load_frozen_f(protocol, device)

    calls = {"count": 0}
    original_forward = model.forward

    def counted_forward(self: object, *args: object, **kwargs: object):
        calls["count"] += 1
        return original_forward(*args, **kwargs)

    model.forward = types.MethodType(counted_forward, model)
    e_dense, z_dense = dense_f_fields(
        Path(row["path"]), model, standardizer, n1_protocol, device=device
    )
    assert calls["count"] == 1
    assert e_dense.shape == RESIDUAL_SHAPE
    assert z_dense.shape == RESIDUAL_SHAPE
    assert np.all(np.isfinite(e_dense)) and np.all(np.isfinite(z_dense))

    old_z = level1_residual_field(
        Path(row["path"]),
        model,
        standardizer,
        n1_protocol,
        stride=2,
        device=device,
    )
    np.testing.assert_allclose(
        z_dense[:, ::2, ::2, :], old_z, rtol=1.0e-5, atol=3.0e-6
    )
    quick = diagnostic_scores_from_dense_z(z_dense)
    old = raw_candidate_scores(old_z)
    assert quick["low_D1"] == pytest.approx(old["low_D1"], abs=1.0e-6)
    assert quick["OW99"] == pytest.approx(old["OW99"], abs=1.0e-6)
