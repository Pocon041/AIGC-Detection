from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import run_realonly_cdas as runner


def synthetic_frame(count_per_source: int = 128) -> pd.DataFrame:
    rows = []
    for source in ("imagenet", "coco_train", "lsun"):
        for index in range(count_per_source):
            rows.append(
                {
                    "path": f"D:/synthetic/{source}/{index:04d}.png",
                    "source": source,
                    "role": "threshold_calibration",
                    "label": "real",
                    "generator": "real",
                    "content_id": f"{source}-{index}",
                    **{name: 0.0 for name in runner.FEATURES},
                }
            )
    return pd.DataFrame(rows)


class RunRealonlyCdasTests(unittest.TestCase):
    def test_hash_split_is_exact_deterministic_and_disjoint(self):
        frame = synthetic_frame()
        first_gate, first_threshold, first_audit = runner.split_threshold_calibration(
            frame
        )
        second_gate, second_threshold, second_audit = runner.split_threshold_calibration(
            frame.sample(frac=1.0, random_state=17).reset_index(drop=True)
        )
        self.assertEqual(first_audit, second_audit)
        self.assertEqual(len(first_gate), 192)
        self.assertEqual(len(first_threshold), 192)
        self.assertEqual(
            set(first_gate.path.map(runner.canonical_path)),
            set(second_gate.path.map(runner.canonical_path)),
        )
        self.assertFalse(
            set(first_gate.path.map(runner.canonical_path))
            & set(first_threshold.path.map(runner.canonical_path))
        )

    def test_primary_lambda_blocks_but_sensitivity_lambda_does_not(self):
        original = synthetic_frame(count_per_source=8)
        projection = {
            "center": np.zeros(len(runner.FEATURES)),
            "scale": np.ones(len(runner.FEATURES)),
            "weight": np.r_[1.0, np.zeros(len(runner.FEATURES) - 1)],
        }
        mild = original.copy()
        mild[runner.FEATURES[0]] = -1.0
        primary = original.copy()
        primary[runner.FEATURES[0]] = 1.0
        protocol = {
            "surrogate_gate": {
                "primary_blocking_lambda": 1.0,
                "sensitivity_reporting_lambda": 0.5,
                "selected_coordinates_at_least": 3,
                "each_source_lambda_paired_win_fraction_at_least": 0.6,
                "each_lambda_pooled_auroc_at_least": 0.75,
            }
        }
        result = runner.independent_surrogate_gate(
            original,
            {0.5: mild, 1.0: primary},
            projection,
            0.0,
            1.0,
            3,
            protocol,
        )
        self.assertTrue(result["passed"])
        self.assertLess(
            result["pooled_original_vs_surrogate_auroc_by_lambda"]["0.5"],
            0.5,
        )

    def test_matched_flat_bootstrap_is_deterministic(self):
        original = synthetic_frame(count_per_source=12)
        projection = {
            "center": np.zeros(len(runner.FEATURES)),
            "scale": np.ones(len(runner.FEATURES)),
            "weight": np.r_[1.0, np.zeros(len(runner.FEATURES) - 1)],
        }
        shaped = original.copy()
        shaped[runner.FEATURES[0]] = 1.0
        flat = original.copy()
        flat[runner.FEATURES[0]] = 0.25
        protocol = {
            "matched_flat_control": {
                "primary_blocking_lambda": 1.0,
                "bootstrap_seed": 19,
                "bootstrap_replicates": 100,
            }
        }
        first = runner.matched_flat_control_gate(
            original,
            {1.0: shaped},
            {1.0: flat},
            projection,
            0.0,
            1.0,
            protocol,
        )
        second = runner.matched_flat_control_gate(
            original,
            {1.0: shaped},
            {1.0: flat},
            projection,
            0.0,
            1.0,
            protocol,
        )
        self.assertTrue(first["passed"])
        self.assertEqual(first, second)

    def test_unlock_fails_before_any_deferred_access_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            deferred_loader = mock.Mock()
            with mock.patch.object(
                runner, "_read_downstream_frame", deferred_loader
            ):
                with self.assertRaises(runner.RealOnlyGateFailure):
                    runner.run_unlocked_downstream(
                        Path(directory) / "protocol.json",
                        {},
                        output,
                    )
            deferred_loader.assert_not_called()

    def test_locked_protocol_contains_no_fit_fake_or_chameleon(self):
        protocol = json.loads(
            (Path(__file__).parent / "realonly_cdas_protocol.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue(protocol["locked"])
        self.assertEqual(
            protocol["boundaries"]["fake_images_used_for_fit_or_calibration"],
            0,
        )
        self.assertEqual(
            protocol["boundaries"]["chameleon_images_used_for_fit_or_calibration"],
            0,
        )
        self.assertTrue(
            protocol["downstream"]["manual_unlock_required_after_pass"]
        )


if __name__ == "__main__":
    unittest.main()
