import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from run_realonly_conditional_tail_scan import (
    false_positive_rates,
    fit_exact_global_mad,
    freeze_threshold,
    heldout_gate,
    higher_quantile,
    offset_stability_gate,
    source_stratified_bootstrap,
    artifact_path,
    write_artifact,
)


class RealOnlyCITSRunnerTests(unittest.TestCase):
    def test_exact_global_mad_uses_every_cached_residual(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index, value in enumerate((-1.0, 3.0)):
                row = {
                    "path": f"image-{index}",
                    "content_sha256": f"hash-{index}",
                    "source": f"source-{index}",
                    "role": "density_reference",
                }
                rows.append(row)
                write_artifact(
                    artifact_path(root / "cache", row),
                    row,
                    {
                        "residual": np.full((9, 192, 192), value, np.float32),
                        "context": np.zeros((9, 192, 192), np.float32),
                        "conditional_mse": np.zeros(9),
                        "unconditional_mse": np.ones(9),
                    },
                )
            normalizer = fit_exact_global_mad(
                pd.DataFrame(rows), root / "cache", root / "work", 1e-8
            )
            np.testing.assert_allclose(normalizer.center, 1.0)
            np.testing.assert_allclose(normalizer.scale, 1.4826 * 2.0)

    def test_higher_quantile_is_observed_order_statistic(self):
        self.assertEqual(higher_quantile([0.0, 1.0, 2.0, 3.0], 0.75), 3.0)

    def test_source_stratified_bootstrap_equal_weights_sources(self):
        values = np.array([0.0, 2.0, 10.0])
        point, interval = source_stratified_bootstrap(
            values, ["a", "b"], ["a", "a", "b"], 100, 3
        )
        self.assertEqual(point, 5.5)
        self.assertEqual(len(interval), 2)

    def test_offset_gate_uses_three_anchor_pairs_per_source(self):
        rows = []
        for source in ("a", "b"):
            base = np.arange(56.0)
            for index, value in enumerate(base):
                rows.append({
                    "path": f"{source}-{index}",
                    "source": source,
                    "role": "threshold_calibration",
                    "CITS_y0_x0": value,
                    "CITS_y0_x4": value + 0.01,
                    "CITS_y4_x0": value + 0.02,
                    "CITS_y4_x4": value + 0.03,
                    "CITS": value + 0.015,
                })
        result = offset_stability_gate(pd.DataFrame(rows), ["a", "b"])
        self.assertEqual(len(result["comparisons"]), 6)
        self.assertTrue(result["passed"])

    def test_threshold_and_loso_gate(self):
        threshold_rows = pd.DataFrame({
            "source": ["a"] * 20 + ["b"] * 20,
            "CITS": np.r_[np.arange(20.0), np.arange(20.0) + 1.0],
        })
        threshold, by_source = freeze_threshold(threshold_rows, ["a", "b"])
        self.assertEqual(threshold, 20.0)
        heldout = pd.DataFrame({
            "source": ["a"] * 20 + ["b"] * 20,
            "CITS": np.zeros(40),
        })
        rates = false_positive_rates(heldout, threshold, ["a", "b"])
        self.assertEqual(rates["source_balanced_overall"], 0.0)
        self.assertTrue(heldout_gate(
            heldout, threshold, by_source, ["a", "b"]
        )["passed"])


if __name__ == "__main__":
    unittest.main()
