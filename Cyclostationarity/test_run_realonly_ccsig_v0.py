from __future__ import annotations

import hashlib
import unittest

import numpy as np
import pandas as pd

import run_realonly_ccsig_v0 as ccsig


class TestCCSIGCore(unittest.TestCase):
    def test_regularized_cca_detects_shared_channels(self) -> None:
        rng = np.random.default_rng(7)
        left = rng.normal(size=(3, 32, 32))
        coupled = 0.8 * left + 0.2 * rng.normal(size=left.shape)
        independent = rng.normal(size=left.shape)
        coupled_mi, coupled_q = ccsig.regularized_cca_gaussian_mi(left, coupled)
        independent_mi, _ = ccsig.regularized_cca_gaussian_mi(left, independent)
        self.assertGreater(coupled_mi, independent_mi)
        self.assertTrue(np.all(coupled_q <= 0.999))

    def test_primary_score_is_common_translation_invariant(self) -> None:
        rng = np.random.default_rng(11)
        conditional = rng.normal(size=(9, 24, 24))
        unconditional = rng.normal(size=(9, 24, 24))
        original = ccsig.score_residual_maps(conditional, unconditional)[ccsig.SCORE]
        translated = ccsig.score_residual_maps(
            np.roll(conditional, (5, 7), axis=(-2, -1)),
            np.roll(unconditional, (5, 7), axis=(-2, -1)),
        )[ccsig.SCORE]
        self.assertLessEqual(abs(original - translated), 1e-12)

    def test_shift_control_preserves_within_scale_covariance(self) -> None:
        rng = np.random.default_rng(17)
        block = rng.normal(size=(3, 20, 20))
        shifted = np.roll(block, (3, 4), axis=(-2, -1))
        before = np.cov(block.reshape(3, -1), ddof=1)
        after = np.cov(shifted.reshape(3, -1), ddof=1)
        np.testing.assert_allclose(before, after, rtol=0.0, atol=1e-14)

    def test_repartition_is_consecutive_and_preserves_parent_role(self) -> None:
        roles = (
            "predictor_fit",
            "predictor_validation",
            "surrogate_validation",
            "threshold_calibration",
            "heldout_gate",
        )
        rows = []
        for index in range(10):
            rows.append(
                {
                    "path": f"D:\\real\\image_{index:02d}.png",
                    "source": "source_a",
                    "role": roles[index % len(roles)],
                    "label": "real",
                    "content_sha256": hashlib.sha256(f"content-{index}".encode()).hexdigest(),
                }
            )
        for index in range(3):
            rows.append(
                {
                    "path": f"D:\\external\\image_{index:02d}.png",
                    "source": "external",
                    "role": "external_heldout_gate",
                    "label": "real",
                    "content_sha256": hashlib.sha256(f"external-{index}".encode()).hexdigest(),
                }
            )
        protocol = {
            "real_reference": {
                "sources": ["source_a"],
                "candidate_roles": list(roles),
                "per_source_limit": 2,
                "operator_fit_role": "CCSIG_operator_fit_repartition",
                "threshold_role": "CCSIG_threshold_repartition",
                "heldout_role": "CCSIG_heldout_repartition",
                "external_real_role": "external_heldout_gate",
            }
        }
        parent_hash = rows[0]["content_sha256"]
        selected, audit = ccsig.build_real_repartition(
            pd.DataFrame(rows), protocol, {parent_hash}
        )
        internal = selected.loc[selected["source"].eq("source_a")]
        self.assertEqual(len(internal), 6)
        self.assertEqual(
            internal.groupby("role").size().to_dict(),
            {
                "CCSIG_heldout_repartition": 2,
                "CCSIG_operator_fit_repartition": 2,
                "CCSIG_threshold_repartition": 2,
            },
        )
        self.assertIn("parent_role", selected)
        self.assertNotIn(parent_hash, set(selected["content_sha256"]))
        self.assertEqual(audit["parent_content_overlap_after_selection"], 0)

    def test_higher_quantile_and_fpr_use_strict_greater_than(self) -> None:
        values = [0.0] * 18 + [1.0, 2.0]
        threshold = ccsig.higher_quantile(values, 0.95)
        self.assertEqual(threshold, 2.0)
        frame = pd.DataFrame(
            {
                "source": ["a", "a", "b", "b"],
                ccsig.SCORE: [2.0, 2.1, 1.0, 2.0],
            }
        )
        gate = ccsig.heldout_fpr_gate(frame, 2.0, 0.25, 0.5)
        self.assertEqual(gate["overall_fpr"], 0.25)
        self.assertTrue(gate["passed"])


if __name__ == "__main__":
    unittest.main()
