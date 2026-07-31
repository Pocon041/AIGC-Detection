from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch

import run_exploratory_srn_cpl_ecg_screen as runner


def test_student_t_coding_gap_matches_frozen_df5_formula() -> None:
    z = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    half_df_plus_one = torch.tensor(3.0, dtype=z.dtype, device=z.device)
    half_df = torch.tensor(2.5, dtype=z.dtype, device=z.device)
    expected = 3.0 * (
        torch.log1p(z.square() / 5.0)
        - (torch.digamma(half_df_plus_one) - torch.digamma(half_df))
    )
    torch.testing.assert_close(runner.student_t_coding_gap(z), expected)


def test_student_t_coding_gap_has_zero_monte_carlo_expectation() -> None:
    generator = torch.Generator().manual_seed(17)
    # StudentT.sample has no generator argument, so construct from a forked RNG.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        z = torch.distributions.StudentT(df=5.0).sample((200_000,))
    assert abs(float(runner.student_t_coding_gap(z).mean())) < 0.02


def test_robust_univariate_is_two_sided_and_mad_scaled() -> None:
    fit = runner.fit_robust_univariate(np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0]))
    assert fit["center"] == 0.0
    assert fit["scale"] == runner.ROBUST_SCALE_FACTOR
    np.testing.assert_allclose(
        runner.robust_abs_z(np.asarray([-3.0, 3.0]), fit),
        [3.0 / runner.ROBUST_SCALE_FACTOR] * 2,
    )


def test_robust_2d_distance_and_source_envelope() -> None:
    rng = np.random.default_rng(5)
    left = rng.normal(loc=(-3.0, 0.0), scale=0.3, size=(64, 2))
    right = rng.normal(loc=(3.0, 0.0), scale=0.3, size=(64, 2))
    left_model = runner.fit_robust_2d(left)
    right_model = runner.fit_robust_2d(right)
    probes = np.asarray([[-3.0, 0.0], [3.0, 0.0], [0.0, 5.0]])
    envelope = np.minimum(
        runner.robust_2d_distance(probes, left_model),
        runner.robust_2d_distance(probes, right_model),
    )
    assert envelope[0] < envelope[2]
    assert envelope[1] < envelope[2]


def test_binary_auroc_handles_ties() -> None:
    labels = np.asarray([0, 0, 1, 1])
    assert runner.binary_auroc(labels, np.asarray([0.0, 1.0, 2.0, 3.0])) == 1.0
    assert runner.binary_auroc(labels, np.ones(4)) == 0.5


def test_frozen_manifests_have_exact_screen_counts_without_image_decode() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_ecg_exploratory_screen_v1.json"))
    fresh = Path(protocol["parents"]["fresh_real_manifest"]["path"])
    target = Path(protocol["parents"]["genimage_metadata"]["path"])
    score_fit = runner.read_score_fit_rows(fresh, protocol)
    genimage = runner.read_genimage_rows(target, protocol)
    assert len(score_fit) == 320
    assert sum(row["label"] == "real" for row in genimage) == 128
    assert sum(row["label"] == "fake" for row in genimage) == 6 * 128


def test_runner_has_no_training_or_forbidden_dataset_surface() -> None:
    source = inspect.getsource(runner).lower()
    assert "torch.optim" not in source
    assert ".backward(" not in source
    assert 'add_argument("--dataset' not in source
    assert 'add_argument("--manifest' not in source
    assert 'usecols=allowed_columns' in source
    assert 'historical_score_columns_loaded": []' in source
    assert '"chameleon_images": 0' in source
    assert '"dda_coco_images": 0' in source


def test_protocol_marks_every_result_non_unlocking_and_stride_two() -> None:
    protocol = runner.read_protocol(Path("srn_cpl_ecg_exploratory_screen_v1.json"))
    assert protocol["status"] == "exploratory_non_unlocking"
    assert protocol["feature"]["token_stride"] == 2
    assert protocol["parents"]["genimage_metadata"]["historical_score_columns_loaded"] == []
