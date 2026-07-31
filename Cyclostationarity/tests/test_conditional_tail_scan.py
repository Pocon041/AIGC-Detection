import math
import unittest
from pathlib import Path

import numpy as np

from cyclo_pilot.conditional_tail_scan import (
    ConditionalTailScanner,
    FixedRealMAD,
    PatchFeatureSet,
    ResidualMapSample,
    TailScanConfig,
    berk_jones_scan,
    empirical_upper_tail_pvalues,
    extract_patch_features,
    fit_fixed_real_mad,
    load_full_map_predictor_checkpoint,
)


class ConditionalTailScanTests(unittest.TestCase):
    def test_patch_energy_uses_border_clip_and_16_pixel_patches(self):
        residual = np.full((9, 256, 256), 10.0, dtype=np.float32)
        context = np.repeat(
            np.indices((256, 256), dtype=np.float32)[0][None], 9, axis=0
        )
        sample = ResidualMapSample(residual, context)
        normalizer = FixedRealMAD(np.zeros(9), np.ones(9))
        features = extract_patch_features(sample, normalizer)
        self.assertEqual(features.energy.shape, (12 * 12, 9))
        np.testing.assert_allclose(
            features.energy, math.log(16.0 + 1e-8), rtol=0.0, atol=1e-12
        )
        self.assertEqual(features.context.shape, (12 * 12,))

    def test_fixed_mad_preserves_signed_residuals(self):
        values = np.empty((9, 32, 32), dtype=np.float64)
        for subband in range(9):
            values[subband] = np.tile(
                np.array([-2.0, -1.0, 1.0, 2.0])[:, None], (8, 32)
            ) + subband
        sample = ResidualMapSample(
            values, np.zeros((9, 32, 32)), already_cropped=True
        )
        config = TailScanConfig(border=0, mad_max_pixels_per_subband=None)
        normalizer = fit_fixed_real_mad([sample], config)
        transformed = normalizer.transform(values)
        self.assertLess(float(transformed[0, 0, 0]), 0.0)
        self.assertGreater(float(transformed[0, -1, 0]), 0.0)
        np.testing.assert_allclose(normalizer.center, np.arange(9), atol=1e-12)
        np.testing.assert_allclose(normalizer.scale, 1.4826 * 1.5, atol=1e-12)
        np.testing.assert_allclose(
            transformed,
            (values - normalizer.center[:, None, None])
            / normalizer.scale[:, None, None],
        )

    def test_empirical_tail_is_add_one_smoothed_and_tie_inclusive(self):
        calibration = np.array([1.0, 2.0, 2.0, 4.0])
        query = np.array([0.0, 2.0, 5.0])
        np.testing.assert_allclose(
            empirical_upper_tail_pvalues(query, calibration),
            np.array([1.0, 4.0 / 5.0, 1.0 / 5.0]),
        )

    def test_berk_jones_detects_excess_small_tail_probabilities(self):
        null_like = berk_jones_scan(np.array([0.25, 0.5, 0.75, 1.0]))
        anomalous = berk_jones_scan(np.array([0.001, 0.002, 0.7, 0.9]))
        self.assertEqual(null_like, 0.0)
        self.assertGreater(anomalous, 5.0)

    def test_berk_jones_scans_only_ordered_pvalues_at_most_point_one(self):
        # These would produce a positive scan if the old i <= n/2 rule remained.
        self.assertEqual(
            berk_jones_scan(np.array([0.11, 0.12, 0.9, 1.0])), 0.0
        )
        self.assertGreater(
            berk_jones_scan(np.array([0.01, 0.11, 0.9, 1.0])), 0.0
        )

    def test_offsets_trim_tails_and_context_is_unique_level_gradient_energy(self):
        residual = np.ones((9, 256, 256), dtype=np.float64)
        y, x = np.indices((256, 256), dtype=np.float64)
        context = np.zeros_like(residual)
        context[0] = x
        context[3] = 2.0 * y
        context[6] = 0.0
        sample = ResidualMapSample(residual, context)
        normalizer = FixedRealMAD(np.zeros(9), np.ones(9))
        expected_counts = {
            (0, 0): 12 * 12,
            (0, 4): 12 * 11,
            (4, 0): 11 * 12,
            (4, 4): 11 * 11,
        }
        expected_context = math.log(1e-8 + 5.0 / 6.0)
        for offset, count in expected_counts.items():
            with self.subTest(offset=offset):
                features = extract_patch_features(
                    sample, normalizer, offset=offset
                )
                self.assertEqual(features.energy.shape, (count, 9))
                np.testing.assert_allclose(
                    features.context, expected_context, atol=1e-12
                )

    def test_scanner_returns_minimum_registered_source_score(self):
        rng = np.random.default_rng(7)

        def batch(center, count, context_shift=0.0):
            energy = rng.normal(center, 0.15, size=(count, 9))
            context = np.linspace(-1.0, 1.0, count) + context_shift
            return [PatchFeatureSet(energy, context)]

        scanner = ConditionalTailScanner(
            TailScanConfig(
                border=0,
                context_bins=2,
                min_fit_patches_per_bin=10,
                min_calibration_patches_per_bin=10,
            )
        ).fit_features(
            {
                "camera_a": batch(0.0, 80),
                "camera_b": batch(3.0, 80, context_shift=100.0),
            },
            {
                "camera_a": batch(0.0, 80),
                "camera_b": batch(3.0, 80, context_shift=100.0),
            },
        )
        query = PatchFeatureSet(
            rng.normal(3.0, 0.15, size=(40, 9)),
            np.linspace(99.1, 100.9, 40),
        )
        result = scanner.score_features(query)
        self.assertEqual(result.best_matching_source, "camera_b")
        self.assertEqual(result.score, min(result.source_scores.values()))
        self.assertLess(result.source_scores["camera_b"], result.source_scores["camera_a"])
        self.assertFalse(np.array_equal(
            scanner.references["camera_a"].context_edges,
            scanner.references["camera_b"].context_edges,
        ))
        for pvalues in result.source_patch_pvalues.values():
            self.assertTrue(np.all((pvalues > 0.0) & (pvalues <= 1.0)))

    def test_bin_location_is_coordinate_median(self):
        fit_energy = np.vstack((np.zeros((20, 9)), np.full((1, 9), 100.0)))
        calibration_energy = np.zeros((20, 9))
        scanner = ConditionalTailScanner(
            TailScanConfig(border=0, context_bins=1)
        ).fit_features(
            {"camera": [PatchFeatureSet(fit_energy, np.arange(21.0))]},
            {"camera": [PatchFeatureSet(calibration_energy, np.arange(20.0))]},
        )
        reference = scanner.references["camera"].bins[0]
        np.testing.assert_array_equal(reference.location, np.zeros(9))
        self.assertTrue(np.all(np.isfinite(reference.precision)))

    def test_offset_recalibration_changes_only_empirical_distance_pools(self):
        rng = np.random.default_rng(19)
        fit = PatchFeatureSet(
            rng.normal(size=(80, 9)), np.linspace(-2.0, 2.0, 80)
        )
        base_calibration = PatchFeatureSet(
            rng.normal(size=(80, 9)), np.linspace(-2.0, 2.0, 80)
        )
        shifted_calibration = PatchFeatureSet(
            rng.normal(2.0, 1.0, size=(80, 9)),
            np.linspace(-2.0, 2.0, 80),
        )
        base = ConditionalTailScanner(
            TailScanConfig(
                border=0,
                context_bins=4,
                min_fit_patches_per_bin=10,
                min_calibration_patches_per_bin=10,
            )
        ).fit_features(
            {"camera": [fit]}, {"camera": [base_calibration]}
        )
        shifted = base.recalibrate_offset(
            {"camera": [shifted_calibration]}
        )
        left = base.references["camera"]
        right = shifted.references["camera"]
        np.testing.assert_array_equal(left.context_edges, right.context_edges)
        changed = []
        for left_bin, right_bin in zip(left.bins, right.bins, strict=True):
            np.testing.assert_array_equal(left_bin.location, right_bin.location)
            np.testing.assert_array_equal(left_bin.precision, right_bin.precision)
            changed.append(not np.array_equal(
                left_bin.sorted_calibration_distances,
                right_bin.sorted_calibration_distances,
            ))
        self.assertTrue(all(changed))

    def test_v4_checkpoint_contract_without_opening_images(self):
        project = Path(r"D:\OOD\Cyclostationarity")
        checkpoint = project / "outputs/csd_full_v4_imagenet_1k/full_map_predictor_checkpoint.pt"
        if not checkpoint.exists():
            self.skipTest("local V4 checkpoint is unavailable")
        loaded = load_full_map_predictor_checkpoint(checkpoint, project)
        self.assertEqual(loaded.subband_names, (
            "j1_D", "j1_H", "j1_V",
            "j2_D", "j2_H", "j2_V",
            "j3_D", "j3_H", "j3_V",
        ))
        self.assertEqual(loaded.source_start, 18)
        self.assertEqual(loaded.evaluation_border, 32)
        self.assertEqual(loaded.model.receptive_radius, 14)


if __name__ == "__main__":
    unittest.main()
