import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_lpics_p0b_genimage_v1 as runner


def _protocol():
    return {
        "locked": True,
        "short_name": "lpics_p0b_genimage_v1",
        "access_boundary": {
            "chameleon": "forbidden",
            "dda_coco": "disabled",
            "genimage_fit_or_calibration_allowed": False,
        },
        "views": {
            "primary": "native",
            "diagnostic": "q75",
            "diagnostic_participates_in_go_no_go": False,
            "native": {"name": "native_center_crop_256"},
            "q75": {"name": "common_jpeg", "quality": 75, "subsampling": 2},
        },
        "score": {
            "orientation": "fixed_signed_higher_is_fake",
            "sign_flip_allowed": False,
            "absolute_value_allowed": False,
            "positive_comparison": "score > threshold",
            "fixed_threshold": 2.1560594764083407,
        },
        "success_rule": {
            "macro_auc_strictly_greater_than": 0.7527,
            "minimum_generator_auc_at_least": 0.60,
            "all_required": True,
        },
        "cohort": {
            "rows": 896,
            "columns": list(runner.EXPECTED_COLUMNS),
            "fake_generator_order": list(runner.FAKE_GENERATORS),
            "manifest_semantic_sha256": "11" * 32,
            "ordered_content_fingerprint": "22" * 32,
            "allowed_image_root": "D:/Genimage-Tiny",
        },
        "operator": {
            "descriptor_stride": 1,
            "input_resolution": 256,
            "predictor_internal_protocol_sha256": "33" * 32,
        },
        "parents": {
            "p0b_evaluation_freeze": {"sha256": "44" * 32},
            "predictor_checkpoint": {"sha256": "55" * 32},
            "p0_protocol": {"sha256": "66" * 32},
            "p0b_model": {"sha256": "77" * 32},
        },
    }


def _evaluation_frame():
    rows = []
    for index in range(128):
        rows.append({"label": "real", "generator": "real", "path": f"r{index}"})
    for generator in runner.FAKE_GENERATORS:
        for index in range(128):
            rows.append(
                {"label": "fake", "generator": generator, "path": f"{generator}{index}"}
            )
    return pd.DataFrame(rows)


def test_argument_surface_has_no_dataset_or_chameleon_path():
    destinations = {action.dest for action in runner.build_argument_parser()._actions}
    assert destinations == {"help", "protocol", "output", "device"}


def test_protocol_freezes_native_as_only_decision_view():
    protocol = _protocol()
    runner._validate_protocol_structure(protocol)
    changed = copy.deepcopy(protocol)
    changed["views"]["diagnostic_participates_in_go_no_go"] = True
    with pytest.raises(RuntimeError, match="cannot select"):
        runner._validate_protocol_structure(changed)


def test_frozen_nodc_score_matches_registered_row_coordinate_formula():
    rng = np.random.default_rng(7)
    center = rng.normal(size=90)
    whitening = rng.normal(size=(90, 90))
    raw_basis = rng.normal(size=(5, 90))
    basis = np.linalg.qr(raw_basis.T)[0].T
    raw_direction = rng.normal(size=90)
    raw_direction -= (raw_direction @ basis.T) @ basis
    direction = raw_direction / np.linalg.norm(raw_direction)
    model = runner.FrozenNODC(center, whitening, basis, direction)
    descriptors = rng.normal(size=(4, 90))
    white = (descriptors - center) @ whitening
    expected = (white - (white @ basis.T) @ basis) @ direction
    assert np.array_equal(model.score(descriptors), expected)
    assert np.array_equal(model.score(descriptors), -runner.FrozenNODC(
        center, whitening, basis, -direction
    ).score(descriptors))


def test_evaluate_view_uses_fixed_signed_auc_and_strict_threshold():
    frame = _evaluation_frame()
    scores = np.concatenate(
        [np.zeros(128), *[np.ones(128) for _ in runner.FAKE_GENERATORS]]
    )
    result = runner.evaluate_view(frame, scores, threshold=1.0)
    assert result["macro_auc"] == 1.0
    assert result["minimum_generator_auc"] == 1.0
    assert result["real_fpr"] == 0.0
    # score == threshold is negative because the frozen comparison is strict.
    assert result["fake_tpr_overall"] == 0.0


def test_success_rule_is_strict_for_macro_and_nonstrict_for_minimum():
    protocol = _protocol()
    boundary = {"macro_auc": 0.7527, "minimum_generator_auc": 0.60}
    assert runner.success_decision(boundary, protocol)["passed"] is False
    above = {"macro_auc": np.nextafter(0.7527, np.inf), "minimum_generator_auc": 0.60}
    assert runner.success_decision(above, protocol)["passed"] is True


def test_descriptor_cache_identity_separates_native_and_q75():
    protocol = _protocol()
    row = {"content_sha256": "aa" * 32, "file_size_bytes": 123}
    common = dict(
        row=row,
        protocol=protocol,
        protocol_sha256="88" * 32,
        runner_sha256="aa" * 32,
        implementation_sha256={"x.py": "99" * 32},
        runtime={"torch": "test", "device": "cpu"},
    )
    native = runner.descriptor_cache_identity(view="native", **common)
    q75 = runner.descriptor_cache_identity(view="q75", **common)
    assert runner.canonical_json_sha256(native) != runner.canonical_json_sha256(q75)


def test_descriptor_cache_roundtrip_and_content_validation(tmp_path):
    protocol = _protocol()
    identity = runner.descriptor_cache_identity(
        {"content_sha256": "aa" * 32, "file_size_bytes": 123},
        view="native",
        protocol=protocol,
        protocol_sha256="88" * 32,
        runner_sha256="aa" * 32,
        implementation_sha256={"x.py": "99" * 32},
        runtime={"torch": "test", "device": "cpu"},
    )
    path = runner.descriptor_cache_path(tmp_path, identity)
    descriptor = np.arange(90, dtype=np.float64)
    invalid = np.arange(9, dtype=np.int64)
    total = np.full(9, 100, dtype=np.int64)
    runner.save_descriptor_cache_atomic(path, identity, descriptor, invalid, total)
    observed = runner.load_descriptor_cache(path, identity)
    assert np.array_equal(observed[0], descriptor)
    assert np.array_equal(observed[1], invalid)
    changed = copy.deepcopy(identity)
    changed["operator"]["descriptor_stride"] = 2
    with pytest.raises(RuntimeError, match="identity mismatch"):
        runner.load_descriptor_cache(path, changed)


def test_ordered_content_fingerprint_is_order_sensitive():
    frame = pd.DataFrame(
        [
            {"path": "D:/A.png", "label": "real", "generator": "real", "content_sha256": "a"},
            {"path": "D:/B.png", "label": "fake", "generator": "adm", "content_sha256": "b"},
        ]
    )
    forward = runner.ordered_content_fingerprint(frame)
    reverse = runner.ordered_content_fingerprint(frame.iloc[::-1].reset_index(drop=True))
    assert forward != reverse


def test_descriptor_cache_identity_locks_current_runner():
    protocol = _protocol()
    common = dict(
        row={"content_sha256": "aa" * 32, "file_size_bytes": 123},
        view="native",
        protocol=protocol,
        protocol_sha256="88" * 32,
        implementation_sha256={"x.py": "99" * 32},
        runtime={"torch": "test", "device": "cpu"},
    )
    first = runner.descriptor_cache_identity(runner_sha256="aa" * 32, **common)
    second = runner.descriptor_cache_identity(runner_sha256="bb" * 32, **common)
    assert runner.canonical_json_sha256(first) != runner.canonical_json_sha256(second)


def test_one_shot_lock_refuses_concurrent_process(tmp_path):
    first = runner.acquire_one_shot_lock(
        tmp_path, protocol_sha256="11" * 32, runner_sha256="22" * 32
    )
    try:
        with pytest.raises(RuntimeError, match="lock already exists"):
            runner.acquire_one_shot_lock(
                tmp_path, protocol_sha256="11" * 32, runner_sha256="22" * 32
            )
    finally:
        first.unlink()
