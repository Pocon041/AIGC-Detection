from __future__ import annotations

import numpy as np
import torch

from run_exploratory_srn_ecg_genimage_screen import (
    auc_table,
    entropy_centered_student_t,
    fit_scores,
    robust_2d_distance,
)


def test_entropy_centered_student_t_is_finite_and_even() -> None:
    z = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    values = entropy_centered_student_t(z)
    assert torch.all(torch.isfinite(values))
    assert torch.allclose(values, torch.flip(values, dims=(0,)))


def test_entropy_centered_student_t_has_near_zero_monte_carlo_mean() -> None:
    generator = torch.Generator().manual_seed(7)
    distribution = torch.distributions.StudentT(df=5.0)
    # torch distributions do not accept a generator; seed the global stream locally.
    torch.manual_seed(7)
    z = distribution.sample((200_000,))
    assert abs(float(entropy_centered_student_t(z).mean())) < 0.02
    del generator


def test_fit_scores_and_distances_are_finite() -> None:
    rows = []
    for source_index, source in enumerate(("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")):
        for index in range(8):
            g12 = 0.1 * source_index + 0.01 * index
            g23 = -0.05 * source_index + 0.02 * index
            rows.append({"source": source, "G12": g12, "G1C": g12 + 0.5 * g23, "G23": g23})
    fit = fit_scores(rows)
    value = robust_2d_distance(0.2, -0.1, fit["global_2d"])
    assert np.isfinite(value) and value >= 0.0


def test_auc_table_reports_per_generator_macro_and_minimum() -> None:
    rows = []
    for index in range(4):
        rows.append({"label": "real", "generator": "real", "s": float(index)})
    for generator in ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney"):
        for index in range(4):
            rows.append({"label": "fake", "generator": generator, "s": float(index + 10)})
    table = auc_table(rows, ("s",))
    assert table["s"]["macro_auroc"] == 1.0
    assert table["s"]["minimum_generator_auroc"] == 1.0
