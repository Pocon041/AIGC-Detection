from __future__ import annotations

import unittest

import numpy as np

from conditional_dct_attenuation import (
    FREQUENCY_CUTOFF,
    attenuation_mask,
    conditional_spectral_attenuation_controls,
    conditional_spectral_attenuation_variants,
    matched_flat_attenuated_coefficients,
    normalized_dct_frequency,
)
from cyclo_pilot.conditional_spectral import conditional_spectral_tokens


class ConditionalDctAttenuationTests(unittest.TestCase):
    def test_response_changes_only_high_band_and_has_frozen_order(self):
        frequency = normalized_dct_frequency()
        mild = attenuation_mask(0.5)
        primary = attenuation_mask(1.0)
        self.assertTrue(np.all(mild[frequency < FREQUENCY_CUTOFF] == 1.0))
        self.assertTrue(np.all(primary[frequency < FREQUENCY_CUTOFF] == 1.0))
        self.assertTrue(np.all(primary > 0.0))
        self.assertTrue(np.all(primary <= mild))
        self.assertTrue(np.all(mild <= 1.0))

    def test_lambda_zero_reproduces_original_target_and_context(self):
        rng = np.random.default_rng(3)
        luma = rng.uniform(0.0, 1.0, size=(256, 256))
        context, target, grid = conditional_spectral_tokens(luma)
        variants = conditional_spectral_attenuation_variants(luma, (0.0,))
        new_context, new_target, new_grid = variants[0.0]
        self.assertEqual(grid, new_grid)
        self.assertTrue(np.array_equal(context, new_context))
        self.assertLess(float(np.max(np.abs(target - new_target))), 1e-12)

    def test_all_controls_reuse_context_exactly(self):
        rng = np.random.default_rng(5)
        luma = rng.normal(size=(128, 128))
        context, _, _ = conditional_spectral_tokens(luma)
        controls, audit = conditional_spectral_attenuation_controls(
            luma, (0.5, 1.0)
        )
        for kind in ("original", "shaped", "flat"):
            for token in controls[kind].values():
                self.assertTrue(np.array_equal(token[0], context))
                self.assertTrue(np.all(np.isfinite(token[1])))
        self.assertEqual(set(audit), {0.5, 1.0})

    def test_flat_control_matches_each_patch_high_energy(self):
        rng = np.random.default_rng(7)
        coefficients = rng.normal(size=(23, 16, 16))
        coefficients[0] = 0.0
        flat, gain, degenerate = matched_flat_attenuated_coefficients(
            coefficients, 1.0
        )
        frequency = normalized_dct_frequency()
        high = frequency >= FREQUENCY_CUTOFF
        low = ~high
        shaped = coefficients * attenuation_mask(1.0)[None, :, :]
        shaped_energy = np.sum(shaped[:, high] ** 2, axis=1)
        flat_energy = np.sum(flat[:, high] ** 2, axis=1)
        valid = ~degenerate
        relative = np.abs(flat_energy[valid] - shaped_energy[valid]) / shaped_energy[valid]
        self.assertLess(float(np.max(relative)), 1e-12)
        self.assertTrue(np.array_equal(flat[:, low], coefficients[:, low]))
        self.assertTrue(degenerate[0])
        self.assertEqual(float(gain[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
