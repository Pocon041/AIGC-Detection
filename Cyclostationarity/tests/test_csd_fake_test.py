from __future__ import annotations

from run_csd_d0_fake_test import conformal_pvalue


def test_conformal_pvalue_uses_greater_equal_tail() -> None:
    reference = [1.0, 2.0, 2.0, 4.0]
    assert conformal_pvalue(2.0, reference) == 4 / 5
    assert conformal_pvalue(5.0, reference) == 1 / 5
    assert conformal_pvalue(0.0, reference) == 1.0

