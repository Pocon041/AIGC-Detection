import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_realonly_lpics_p0b as runner
from cyclo_pilot.lpics_nodc import (
    fit_descriptor_whitener,
    fit_nuisance_orthogonal_contrast,
)


SOURCES = ("a", "b", "c", "d", "e")


def _p0_representation():
    return {
        "frozen_residual_center": [0.0] * 9,
        "frozen_residual_mad_scale": [1.0] * 9,
        "central_border_crop_each_side": 32,
        "partition_origins_yx": [[0, 0], [0, 1], [1, 0], [1, 1]],
        "partition_boundary": "wrap_after_common_central_crop",
        "range_null_basis": "orthonormal 2D Haar",
        "local_covariance_window": [3, 3],
        "local_covariance_boundary": "wrap",
        "local_covariance_unbiased_denominator": 8,
        "trace_preserving_shrinkage_rho": 0.1,
        "trace_valid_minimum": 1e-8,
        "shape_coordinate": [
            "log(lambda_max/lambda_min)",
            "log(lambda_mid/lambda_min)",
        ],
    }


def _protocol(parent_path: Path):
    if not parent_path.exists():
        parent_path.write_text("{}", encoding="utf-8")
    return {
        "parents": {
            "lpics_p0_protocol": {
                "path": str(parent_path),
                "sha256": runner.sha256_file(parent_path),
            }
        },
        "data": {"sources": list(SOURCES)},
        "descriptor": {
            "dimension": 90,
            "primary_bank": "shape_only",
            "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
            "quantile_method": "numpy_linear",
            "layout": "subband-major, then shape-coordinate-major, then quantile-major",
            "energy_or_logtrace_features_in_primary_score": False,
        },
        "descriptor_cache": {
            "version": "lpics-p0b-descriptor-v1",
            "root": "outputs/realonly_lpics_p0b/cache_descriptors",
        },
        "real_whitener": {
            "trace_preserving_shrinkage_rho": 0.2,
            "covariance_trace_minimum": 1e-12,
        },
        "nuisance_span": {
            "effect_norm_tolerance": 1e-12,
            "maximum_absolute_projector_orthogonality_error": 1e-10,
        },
        "alias_direction": {
            "minimum_retention_each_of_20_source_phase_cells": 0.25,
        },
        "direction_stability_gate": {
            "minimum_leave_one_cell_out_cosine_each_cell": 0.2,
        },
        "loso_gate": {
            "minimum_held_source_phase_cosine": 0.2,
            "minimum_held_source_phase_paired_win_rate": 0.7,
        },
        "independent_mechanism_gate": {
            "minimum_alias_auc_each_phase": 0.8,
            "minimum_alias_auc_minus_generic_lowpass": 0.2,
            "maximum_movement_ratio": 0.5,
            "minimum_paired_win_rate_each_source_phase": 0.7,
        },
    }


@pytest.fixture
def identity_inputs(tmp_path):
    parent = tmp_path / "p0.json"
    parent.write_text("{}", encoding="utf-8")
    protocol = _protocol(parent)
    p0_protocol = {
        "representation": _p0_representation(),
        "matched_multirate_control": {
            "analysis_kernel_1d": [0.0625, 0.25, 0.375, 0.25, 0.0625],
            "synthesis_kernel_1d": [0.0625, 0.25, 0.375, 0.25, 0.0625],
            "boundary": "scipy_ndimage_reflect",
        },
        "registered_diagnostics": {
            "descriptor_quantiles": [0.1, 0.25, 0.5, 0.75, 0.9]
        },
    }
    row = {"content_sha256": "ab" * 32}
    hashes = {
        "run_realonly_lpics_p0b.py": "11" * 32,
        "cyclo_pilot/lpics_features.py": "22" * 32,
    }
    return row, protocol, p0_protocol, hashes


def test_runner_has_no_dataset_or_external_evaluation_argument_surface():
    parser = runner.build_argument_parser()
    destinations = {action.dest for action in parser._actions}
    assert destinations == {"help", "protocol", "output"}


def test_implementation_hashes_include_the_runner_that_computes_cache_payloads():
    hashes = runner.implementation_hashes()
    assert "run_realonly_lpics_p0b.py" in hashes
    assert hashes["run_realonly_lpics_p0b.py"] == runner.sha256_file(
        Path(runner.__file__)
    )


def test_cache_identity_locks_kind_stride_parent_representation_and_code(identity_inputs):
    row, protocol, p0_protocol, hashes = identity_inputs
    baseline = runner.descriptor_cache_identity(
        row,
        kind="original",
        stride=4,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
    )
    assert baseline["representation"]["descriptor_kind"] == "raw_shape_alr_quantiles"
    assert baseline["representation"]["raw_descriptor_coordinate_standardization"] is False

    identities = []
    changed_stride = copy.deepcopy(baseline)
    changed_stride["stride"] = 1
    identities.append(changed_stride)
    changed_kind = copy.deepcopy(baseline)
    changed_kind["kind"] = "analytic"
    identities.append(changed_kind)
    changed_representation = copy.deepcopy(baseline)
    changed_representation["representation"]["trace_valid_minimum"] = 2e-8
    identities.append(changed_representation)
    changed_code = copy.deepcopy(baseline)
    changed_code["implementation_sha256"]["run_realonly_lpics_p0b.py"] = "33" * 32
    identities.append(changed_code)
    assert len(
        {
            runner.canonical_json_sha256(value)
            for value in [baseline] + identities
        }
    ) == 5


@pytest.mark.parametrize(
    ("kind", "descriptor_shape", "audit_shape"),
    [("original", (90,), (9,)), ("analytic", (6, 90), (6, 9))],
)
def test_descriptor_cache_atomic_roundtrip_and_payload_fingerprint(
    tmp_path,
    identity_inputs,
    kind,
    descriptor_shape,
    audit_shape,
):
    row, protocol, p0_protocol, hashes = identity_inputs
    identity = runner.descriptor_cache_identity(
        row,
        kind=kind,
        stride=1,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
    )
    path = runner.descriptor_cache_path(tmp_path, identity)
    descriptors = np.arange(np.prod(descriptor_shape), dtype=np.float64).reshape(
        descriptor_shape
    )
    invalid = np.zeros(audit_shape, dtype=np.int64)
    total = np.full(audit_shape, 64, dtype=np.int64)
    runner.save_descriptor_artifact_atomic(path, identity, descriptors, invalid, total)
    assert path.exists()
    assert not list(path.parent.glob("*.tmp.npz"))
    loaded = runner.load_descriptor_artifact(path, identity)
    np.testing.assert_array_equal(loaded["descriptors"], descriptors)
    np.testing.assert_array_equal(loaded["invalid_by_band"], invalid)

    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    corrupted = descriptors.copy()
    corrupted.reshape(-1)[0] += 1.0
    np.savez_compressed(path, **{**payload, "descriptors": corrupted})
    with pytest.raises(RuntimeError, match="payload fingerprint"):
        runner.load_descriptor_artifact(path, identity)


def test_invalid_cache_is_recomputed_and_atomically_replaced(
    tmp_path,
    identity_inputs,
    monkeypatch,
):
    row, protocol, p0_protocol, hashes = identity_inputs
    identity = runner.descriptor_cache_identity(
        row,
        kind="original",
        stride=1,
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
    )
    path = runner.descriptor_cache_path(tmp_path, identity)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"interrupted")
    expected = {
        "descriptors": np.linspace(-1.0, 1.0, 90),
        "invalid_by_band": np.zeros(9, dtype=np.int64),
        "total_by_band": np.full(9, 100, dtype=np.int64),
    }
    calls = []

    def compute(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(runner, "_compute_descriptor_artifact", compute)
    observed, cache_hit = runner.get_descriptor_artifact(
        row,
        kind="original",
        stride=1,
        descriptor_cache_root=tmp_path,
        cits_cache_root=tmp_path / "unused",
        p0_protocol=p0_protocol,
        protocol=protocol,
        hashes=hashes,
    )
    assert not cache_hit
    assert len(calls) == 1
    np.testing.assert_array_equal(observed["descriptors"], expected["descriptors"])
    loaded = runner.load_descriptor_artifact(path, identity)
    np.testing.assert_array_equal(loaded["descriptors"], expected["descriptors"])


def _fitted_model_90d():
    rng = np.random.default_rng(1901)
    source_labels = np.repeat(np.asarray(SOURCES), 24)
    original = rng.normal(size=(source_labels.size, 90))
    source_index = np.searchsorted(np.asarray(SOURCES), source_labels)
    direct = original.copy()
    direct[np.arange(len(direct)), source_index] += 0.75
    alias = np.zeros(90)
    alias[12] = 1.25
    reconstruction = np.broadcast_to(
        direct[:, None, :] + alias[None, None, :],
        (len(direct), 4, 90),
    ).copy()
    whitener = fit_descriptor_whitener(
        original,
        covariance_shrinkage=0.2,
        covariance_trace_minimum=1e-12,
    )
    model = fit_nuisance_orthogonal_contrast(
        whitener,
        original,
        direct,
        reconstruction,
        source_labels,
        expected_source_count=5,
        effect_norm_tolerance=1e-12,
    )
    return model


def test_model_audit_maps_every_cell_using_model_source_order():
    model = _fitted_model_90d()
    audit = runner.model_audit(model)
    cells = audit["source_phase_cells"]
    assert len(cells) == 20
    assert [(row["source"], row["phase"]) for row in cells[:4]] == [
        (str(model.source_order[0]), phase) for phase in runner.PHASE_NAMES
    ]
    assert audit["descriptor_kind"] == "raw_shape_alr_quantiles"
    assert audit["coordinate_standardization"] is False


def test_direction_gate_uses_retention_loo_and_orthogonality_without_sign_repair(
    tmp_path,
):
    protocol = _protocol(tmp_path / "unused")
    audit = {
        "minimum_retention": 0.25,
        "minimum_leave_one_cell_out_cosine": 0.2,
        "maximum_nuisance_orthogonality_error": 1e-12,
        "all_raw_effects_valid": True,
        "all_projected_effects_valid": True,
        "all_leave_one_cell_out_valid": True,
    }
    assert runner.direction_gate(audit, protocol)["passed"]
    failed = dict(audit, minimum_leave_one_cell_out_cosine=-0.2)
    observed = runner.direction_gate(failed, protocol)
    assert not observed["passed"]
    assert observed["minimum_leave_one_cell_out_cosine"] == -0.2


def test_independent_mechanism_uses_exact_frozen_p0b_threshold_names(tmp_path):
    model = _fitted_model_90d()
    rng = np.random.default_rng(44)
    rows = []
    descriptors = []
    labels = []
    for source_index, source in enumerate(SOURCES):
        for image_index in range(8):
            base = rng.normal(scale=0.01, size=90)
            direct = base.copy()
            direct[source_index] += 0.001
            views = [base, direct]
            for phase_index in range(4):
                reconstructed = direct.copy()
                reconstructed[12] += 1.0 + 0.1 * phase_index
                views.append(reconstructed)
            scores = model.score(np.stack(views))
            rows.append(
                {
                    "source": source,
                    **{
                        name: float(value)
                        for name, value in zip(runner.VIEW_NAMES, scores)
                    },
                }
            )
            descriptors.append(np.stack(views))
            labels.append(source)
    protocol = _protocol(tmp_path / "unused")
    observed = runner.mechanism_gate(
        pd.DataFrame(rows),
        np.stack(descriptors),
        np.asarray(labels),
        model,
        {"data": {"sources": list(SOURCES)}},
        protocol,
    )
    assert observed["passed"]
    assert observed["score_mechanism"]["minimum_alias_auc"] == pytest.approx(1.0)
    assert observed["independent_effect_alignment"]["gate_role"] == "diagnostic_only"


def test_loso_uses_held_direction_for_cosine_and_held_intervention_for_win(
    tmp_path,
    monkeypatch,
):
    # Direction audit effects lie on e0.  Intervention effects lie on e1 and
    # only e1 is score-positive.  Thus this passes only if the runner uses the
    # two disjoint held-source roles exactly as preregistered.
    labels = np.repeat(np.asarray(SOURCES), 3)
    scale = np.zeros((len(labels), 90), dtype=np.float64)
    for source_index in range(5):
        scale[labels == SOURCES[source_index], 89] = source_index
    direction = np.zeros((len(labels), 6, 90), dtype=np.float64)
    direction[:, 2:, 0] = 1.0
    gate = np.zeros((len(labels), 6, 90), dtype=np.float64)
    gate[:, 2:, 1] = 1.0

    class IdentityWhitener:
        @staticmethod
        def transform(values):
            return np.asarray(values, dtype=np.float64)

    class FoldModel:
        whitener = IdentityWhitener()
        common_direction = np.eye(90)[0]
        effect_norm_tolerance = 1e-12
        nuisance_rank = 0

        @staticmethod
        def score(values):
            return np.asarray(values)[..., 1]

        @staticmethod
        def project_whitened(values):
            return np.asarray(values, dtype=np.float64)

    observed_scale_source_sets = []
    observed_direction_source_sets = []

    def fit_whitener(values, protocol):
        observed_scale_source_sets.append(set(np.asarray(values)[:, 89].astype(int)))
        return IdentityWhitener()

    def fit_model(whitener, values, source_labels, protocol, *, expected_source_count):
        observed_direction_source_sets.append(set(map(str, source_labels)))
        assert expected_source_count == 4
        return FoldModel()

    monkeypatch.setattr(runner, "fit_whitener_from_scale", fit_whitener)
    monkeypatch.setattr(runner, "fit_nodc", fit_model)
    protocol = _protocol(tmp_path / "unused")
    frame, summary = runner.fit_and_evaluate_loso(
        scale,
        labels,
        direction,
        labels,
        gate,
        labels,
        protocol,
    )
    assert summary["passed"]
    assert frame["cosine"].eq(1.0).all()
    assert frame["paired_win_rate"].eq(1.0).all()
    assert len(observed_scale_source_sets) == len(observed_direction_source_sets) == 5
    for held_index, held_source in enumerate(SOURCES):
        assert held_index not in observed_scale_source_sets[held_index]
        assert held_source not in observed_direction_source_sets[held_index]


def test_threshold_and_heldout_use_fixed_higher_worst_source_rule():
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
    heldout = pd.DataFrame(
        {"source": ["a", "a", "b", "b"], "score": [1.0, 7.0, 5.0, 8.0]}
    )
    gate = runner.heldout_real_gate(heldout, threshold["fixed_threshold"], protocol)
    assert gate["source_fpr"] == {"a": 0.5, "b": 0.5}
    assert not gate["passed"]
