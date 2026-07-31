from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from run_exploratory_srn_ecg_genimage_screen import image_level_gaps
from run_exploratory_srn_level1_aggregation_third_block import (
    EXPECTED_LEVEL1_SHAPE,
    SCORE_NAMES,
    apply_one_sided_scores,
    auc_table,
    circular_forward_mean,
    fit_one_sided_score_models,
    level1_residual_field,
    load_frozen_f_model,
    normalized_path,
    raw_candidate_scores,
    raw_level1_tokens,
    read_protocol,
    restore_level1_residual_field,
    select_group,
    selection_digest,
    selection_key,
    tail_fraction_mean,
    verify_frozen_inputs,
)
from run_realonly_srn_cpl_n1_dev import raw_token_levels


PROTOCOL_PATH = Path("srn_level1_aggregation_third_block_protocol_v1.json")


def _save_image(path: Path, width: int = 256, height: int = 256, value: int = 127) -> None:
    Image.new("RGB", (width, height), color=(value, value, value)).save(path)


def test_protocol_and_implementation_are_frozen() -> None:
    protocol = read_protocol(PROTOCOL_PATH)
    verify_frozen_inputs(protocol, Path("run_exploratory_srn_level1_aggregation_third_block.py"))
    assert protocol["evaluation"]["primary"] == "OW99"
    assert tuple(protocol["evaluation"]["reported_scores"]) == SCORE_NAMES
    assert protocol["selection"]["historical_paths_excluded"] == 1792
    assert protocol["selection"]["biggan_fake_images"] == 0


def test_restore_level1_residual_field_preserves_origin_row_column_target_order() -> None:
    tokens = int(np.prod(EXPECTED_LEVEL1_SHAPE[:-1]))
    matrix = np.arange(tokens * 3, dtype=np.float64).reshape(tokens, 3)
    field = restore_level1_residual_field(matrix)
    assert field.shape == EXPECTED_LEVEL1_SHAPE
    np.testing.assert_array_equal(field[0, 0, 0], matrix[0])
    np.testing.assert_array_equal(field[1, 0, 0], matrix[64 * 64])
    np.testing.assert_array_equal(field[3, 63, 63], matrix[-1])
    with pytest.raises(ValueError):
        restore_level1_residual_field(matrix[:-1])


def test_level1_only_extraction_matches_frozen_full_extractor(tmp_path: Path) -> None:
    rng = np.random.default_rng(20260731)
    image = (rng.random((256, 256, 3)) * 255.0).astype(np.uint8)
    path = tmp_path / "random.png"
    Image.fromarray(image, mode="RGB").save(path)
    n1_protocol = json.loads(Path("srn_cpl_n1_dev_protocol_v1.json").read_text())
    fast_range, fast_null = raw_level1_tokens(path, n1_protocol, stride=2)
    full_range, full_null = raw_token_levels(path, n1_protocol, stride=2)[0]
    torch.testing.assert_close(fast_range, full_range, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fast_null, full_null, rtol=0.0, atol=0.0)
    assert tuple(fast_null.shape) == (4 * 64 * 64, 3)


def test_circular_forward_mean_is_explicit_forward_window() -> None:
    values = np.arange(2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5)
    actual = circular_forward_mean(values, 3)
    expected = np.empty_like(actual)
    for origin in range(2):
        for y in range(4):
            for x in range(5):
                expected[origin, y, x] = np.mean(
                    [
                        values[origin, (y + dy) % 4, (x + dx) % 5]
                        for dy in range(3)
                        for dx in range(3)
                    ]
                )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


def test_tail_fraction_mean_uses_ceil_count_and_requested_tail() -> None:
    values = np.arange(11, dtype=np.float64)
    # ceil(0.1 * 11) = 2
    assert tail_fraction_mean(values, 0.10, largest=False) == pytest.approx(0.5)
    assert tail_fraction_mean(values, 0.10, largest=True) == pytest.approx(9.5)


def test_candidate_definitions_and_ow99_clipping() -> None:
    zeros = np.zeros(EXPECTED_LEVEL1_SHAPE, dtype=np.float64)
    zero_scores = raw_candidate_scores(zeros)
    assert tuple(zero_scores) == SCORE_NAMES
    assert zero_scores["PCC8_10"] == pytest.approx(1.0)
    assert zero_scores["PMED8"] == pytest.approx(zero_scores["low_D1"])
    assert zero_scores["PCVAR8_10"] == pytest.approx(zero_scores["low_D1"])

    huge = np.full(EXPECTED_LEVEL1_SHAPE, 1.0e6, dtype=np.float64)
    capped = np.full(
        EXPECTED_LEVEL1_SHAPE,
        4.032142983557536,
        dtype=np.float64,
    )
    huge_scores = raw_candidate_scores(huge)
    capped_scores = raw_candidate_scores(capped)
    assert huge_scores["OW99"] == pytest.approx(capped_scores["OW99"], abs=1e-10)
    assert huge_scores["PCC8_10"] == pytest.approx(0.0)
    assert huge_scores["low_D1"] < capped_scores["low_D1"]


def test_one_sided_median_mad_fit_never_takes_absolute_value() -> None:
    rows = []
    for value in (0.0, 1.0, 2.0, 100.0):
        rows.append({f"raw_{name}": value for name in SCORE_NAMES})
    fit = fit_one_sided_score_models(rows, floor=1.0e-6)
    normalized = apply_one_sided_scores(
        {name: -1.0 for name in SCORE_NAMES}, fit
    )
    assert all(value < 0.0 for value in normalized.values())
    assert all(model["center"] == pytest.approx(1.5) for model in fit.values())


def test_selection_is_eligible_excluded_and_hash_deterministic(tmp_path: Path) -> None:
    paths = []
    for index in range(7):
        path = tmp_path / f"image_{index}.png"
        _save_image(path, value=10 + index)
        paths.append(path)
    _save_image(tmp_path / "too_small.png", width=255, height=256)
    excluded = {normalized_path(paths[0])}
    selected = select_group(
        tmp_path,
        "test",
        excluded=excluded,
        seed="fixed-seed",
        count=4,
        minimum_size=256,
    )
    expected = sorted(
        paths[1:],
        key=lambda path: (selection_key("fixed-seed", "test", path), normalized_path(path)),
    )[:4]
    assert [normalized_path(row["path"]) for row in selected] == [
        normalized_path(path) for path in expected
    ]
    assert all(row["width"] == 256 and row["height"] == 256 for row in selected)


def test_selection_digest_binds_order_and_content() -> None:
    rows = [
        {
            "label": "real",
            "generator": "real",
            "path": r"D:\\a.png",
            "selection_key": "a",
            "width": 256,
            "height": 256,
            "content_sha256": "0" * 64,
        },
        {
            "label": "fake",
            "generator": "vqdm",
            "path": r"D:\\b.png",
            "selection_key": "b",
            "width": 256,
            "height": 256,
            "content_sha256": "1" * 64,
        },
    ]
    assert selection_digest(rows) == selection_digest([dict(row) for row in rows])
    assert selection_digest(rows) != selection_digest(list(reversed(rows)))


def test_auc_table_reports_generator_macro_and_minimum() -> None:
    rows = []
    for value in (0.0, 0.1):
        rows.append({"label": "real", "generator": "real", "OW99": value})
    for index, generator in enumerate(("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")):
        for value in (1.0 + index, 2.0 + index):
            rows.append({"label": "fake", "generator": generator, "OW99": value})
    result = auc_table(rows, ("OW99",))["OW99"]
    assert result["macro_auroc"] == 1.0
    assert result["minimum_generator_auroc"] == 1.0
    assert result["pooled_auroc"] == 1.0
    assert result["role"] == "primary"


def test_new_low_d1_matches_frozen_image_level_gap_on_fresh_real() -> None:
    """Guard the new spatial path against silently changing the old low_D1."""

    protocol = read_protocol(PROTOCOL_PATH)
    manifest = Path(protocol["parents"]["fresh_real_manifest"]["path"])
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(row for row in csv.DictReader(handle) if row["role"] == "score_fit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, standardizer, n1_protocol = load_frozen_f_model(protocol, device)
    field = level1_residual_field(
        Path(row["path"]),
        model,
        standardizer,
        n1_protocol,
        stride=2,
        device=device,
    )
    new_low_d1 = raw_candidate_scores(field)["low_D1"]
    old_low_d1 = -image_level_gaps(
        Path(row["path"]),
        model,
        standardizer,
        n1_protocol,
        stride=2,
        batch_size=4096,
        device=device,
    )["D1"]
    assert new_low_d1 == pytest.approx(old_low_d1, abs=1.0e-6, rel=1.0e-6)
