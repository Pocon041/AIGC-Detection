from __future__ import annotations

import csv
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from run_exploratory_lowd1_mechanism_decomposition import (
    AUROC_FIELDS,
    EPSILON,
    auc_table,
    decompose_arrays,
    decompose_image,
    load_frozen_models,
    read_frozen_selection,
    read_protocol,
    safe_correlations,
    student_t_coding_gap,
    student_t_nll,
    verify_frozen_inputs,
)
from run_exploratory_srn_level1_aggregation_third_block import (
    level1_residual_field,
    raw_candidate_scores,
)


PROTOCOL_PATH = Path("lowd1_mechanism_decomposition_protocol_v1.json")
RUNNER_PATH = Path("run_exploratory_lowd1_mechanism_decomposition.py")


def test_protocol_is_frozen_without_target_output() -> None:
    protocol = read_protocol(PROTOCOL_PATH)
    verify_frozen_inputs(protocol, RUNNER_PATH)
    assert protocol["run_policy"]["formal_target_run_in_current_implementation_turn"] is False
    assert protocol["status"] == "development_fake_informed_one_shot"
    assert protocol["evaluation"]["auroc_fields"] == list(AUROC_FIELDS)
    assert protocol["directions"]["G_NLL"].startswith("higher_is_fake_like")
    assert "failed its predicted-scale" in protocol["decomposition"]["G_NLL_warning"]
    assert not Path(protocol["outputs"]["directory"]).exists()


def test_frozen_selection_metadata_only_is_exact_and_does_not_read_pixels() -> None:
    protocol = read_protocol(PROTOCOL_PATH)
    rows = read_frozen_selection(protocol, verify_content=False)
    assert len(rows) == 896
    assert sum(row["label"] == "real" for row in rows) == 128
    assert sum(row["label"] == "fake" for row in rows) == 768
    assert {row["generator"] for row in rows if row["label"] == "fake"} == {
        "vqdm",
        "sdv5",
        "wukong",
        "adm",
        "glide",
        "midjourney",
    }


def test_synthetic_decomposition_obeys_all_exact_identities() -> None:
    rng = np.random.default_rng(2026073121)
    residual_n = rng.normal(loc=0.05, scale=1.10, size=8192)
    residual_f = 0.73 * residual_n + rng.normal(scale=0.31, size=8192)
    scale_n = np.exp(rng.normal(loc=0.08, scale=0.17, size=8192))
    scale_f = np.exp(rng.normal(loc=-0.03, scale=0.21, size=8192))

    result = decompose_arrays(residual_n, scale_n, residual_f, scale_f)
    assert result["identity_low_D1_error"] == pytest.approx(0.0, abs=1.0e-14)
    assert result["identity_R_FN_error"] == pytest.approx(0.0, abs=1.0e-14)
    assert result["identity_G_NLL_error"] == pytest.approx(0.0, abs=2.0e-14)

    d_f = float(np.mean(student_t_coding_gap(residual_f / scale_f)))
    direct_nll_gain = float(
        np.mean(student_t_nll(residual_n, scale_n) - student_t_nll(residual_f, scale_f))
    )
    assert result["low_D1"] == pytest.approx(-d_f, abs=1.0e-14)
    assert result["G_NLL"] == pytest.approx(direct_nll_gain, abs=1.0e-14)
    assert result["R_FN"] == pytest.approx(
        np.log(
            (np.mean(np.square(residual_n)) + EPSILON)
            / (np.mean(np.square(residual_f)) + EPSILON)
        ),
        abs=1.0e-14,
    )


def test_auc_table_uses_predeclared_higher_is_fake_like_directions() -> None:
    rows: list[dict[str, object]] = []
    for value in (0.0, 0.1):
        rows.append(
            {
                "label": "real",
                "generator": "real",
                **{field: value for field in AUROC_FIELDS},
            }
        )
    for generator_index, generator in enumerate(
        ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")
    ):
        for value in (1.0 + generator_index, 2.0 + generator_index):
            rows.append(
                {
                    "label": "fake",
                    "generator": generator,
                    **{field: value for field in AUROC_FIELDS},
                }
            )
    result = auc_table(rows, AUROC_FIELDS)
    assert set(result) == set(AUROC_FIELDS)
    assert all(item["direction"] == "higher_is_fake_like" for item in result.values())
    assert all(item["macro_auroc"] == pytest.approx(1.0) for item in result.values())
    assert result["low_D1"]["role"] == "replicated_baseline"
    assert result["G_NLL"]["role"] == "scale_sensitive_conditional_nll_gain"


def test_safe_correlations_reports_perfect_monotonic_association() -> None:
    x = np.arange(10, dtype=np.float64)
    positive = safe_correlations(x, 3.0 * x + 7.0)
    negative = safe_correlations(x, -2.0 * x)
    assert positive == pytest.approx({"pearson": 1.0, "spearman": 1.0})
    assert negative == pytest.approx({"pearson": -1.0, "spearman": -1.0})
    assert safe_correlations(np.ones(5), np.arange(5.0)) == {
        "pearson": None,
        "spearman": None,
    }


def test_one_fresh_real_uses_one_f_and_one_n_forward_and_replicates_low_d1() -> None:
    """Integration guard on non-target real data only."""

    protocol = read_protocol(PROTOCOL_PATH)
    manifest_path = Path("outputs/realonly_srn_cpl_ecg_d0/fresh_real_manifest.csv")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(row for row in csv.DictReader(handle) if row["role"] == "score_fit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_n, model_f, standardizer, n1_protocol = load_frozen_models(protocol, device)

    calls = {"N": 0, "F": 0}
    original_n_forward = model_n.forward
    original_f_forward = model_f.forward

    def counted_n_forward(self: object, *args: object, **kwargs: object):
        calls["N"] += 1
        return original_n_forward(*args, **kwargs)

    def counted_f_forward(self: object, *args: object, **kwargs: object):
        calls["F"] += 1
        return original_f_forward(*args, **kwargs)

    model_n.forward = types.MethodType(counted_n_forward, model_n)
    model_f.forward = types.MethodType(counted_f_forward, model_f)
    components = decompose_image(
        Path(row["path"]),
        model_n,
        model_f,
        standardizer,
        n1_protocol,
        device=device,
    )
    assert calls == {"N": 1, "F": 1}
    assert all(np.isfinite(value) for value in components.values())
    assert abs(components["identity_low_D1_error"]) < 1.0e-12
    assert abs(components["identity_R_FN_error"]) < 1.0e-12
    assert abs(components["identity_G_NLL_error"]) < 1.0e-12

    old_z = level1_residual_field(
        Path(row["path"]),
        model_f,
        standardizer,
        n1_protocol,
        stride=2,
        device=device,
    )
    old = raw_candidate_scores(old_z)
    assert components["low_D1"] == pytest.approx(old["low_D1"], abs=1.0e-6)
