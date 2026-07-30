import numpy as np
import pandas as pd

from cyclo_pilot.phase_a import (
    ARCHITECTURE_SEPARATIONS,
    RANDOM_SEPARATION_STRATA,
    cycle_feature_names,
    fixed_jitter_banks,
    generate_matched_random_bank,
    hierarchical_bootstrap,
)


def test_frozen_architecture_bank_has_sixteen_features():
    names = cycle_feature_names(ARCHITECTURE_SEPARATIONS)
    assert len(names) == 16
    assert len(set(names)) == 16


def test_random_bank_is_unique_and_inside_frozen_strata():
    rng = np.random.default_rng(20260728)
    for _ in range(100):
        bank = generate_matched_random_bank(rng)
        assert len(bank) == 4
        assert len(set(bank)) == 4
        assert all(
            separation in RANDOM_SEPARATION_STRATA[architecture]
            for architecture, separation in zip(
                ARCHITECTURE_SEPARATIONS,
                bank,
            )
        )
        assert not set(bank).intersection(ARCHITECTURE_SEPARATIONS)


def test_jitter_policy_records_nyquist_alias():
    banks = fixed_jitter_banks()
    assert banks["jitter_inward"] == (2, 6, 14, 30)
    assert banks["jitter_outward"] == (6, 10, 18, 30)


def test_hierarchical_bootstrap_is_paired_and_deterministic():
    rows = []
    for index, score in enumerate((0.1, 0.2, 0.3, 0.4)):
        rows.append(
            {
                "label": "real",
                "generator": "real",
                "score_a": score,
                "score_b": score + 0.05,
            }
        )
    for generator, offset in (("g1", 0.3), ("g2", 0.5)):
        for index, score in enumerate((0.2, 0.3, 0.4, 0.5)):
            rows.append(
                {
                    "label": "fake",
                    "generator": generator,
                    "score_a": score + offset,
                    "score_b": score + offset / 2,
                }
            )
    frame = pd.DataFrame(rows)
    first = hierarchical_bootstrap(
        frame,
        ["score_a", "score_b"],
        n_bootstrap=20,
        seed=17,
    )
    second = hierarchical_bootstrap(
        frame,
        ["score_a", "score_b"],
        n_bootstrap=20,
        seed=17,
    )
    for column in ("score_a", "score_b"):
        for metric in ("pooled", "macro", "worst"):
            np.testing.assert_array_equal(
                first[column][metric],
                second[column][metric],
            )
            assert first[column][metric].shape == (20,)
