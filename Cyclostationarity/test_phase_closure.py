import unittest

import numpy as np

from phase_closure import (
    D4_TRANSFORMS,
    FEATURE_NAMES,
    GROUPS,
    GROUP_SPECS,
    IMAGE_SHAPE,
    SCORE_NAME,
    apply_positive_even_frequency_response,
    canonical_triplet_key,
    circular_gaussian_blur,
    extract_phase_closure_features,
    fit_robust_mad_normalizer,
    fit_stable_groups,
    frequency_reuse_audit,
    gaussian_frequency_response,
    phase_closure_deficit_score,
    phase_jitter_field,
    phase_jitter_surrogate,
    _primitive_pairs,
    validate_triplet_bank,
)


class PhaseClosureTests(unittest.TestCase):
    @staticmethod
    def image(seed=123):
        rng = np.random.default_rng(seed)
        y, x = np.indices(IMAGE_SHAPE, dtype=np.float64)
        return (
            rng.standard_normal(IMAGE_SHAPE)
            + 0.4 * np.cos(2.0 * np.pi * (7.0 * x + 3.0 * y) / 256.0)
            + 0.3 * np.sin(2.0 * np.pi * (11.0 * x - 5.0 * y) / 256.0)
        )

    def test_integer_circular_shifts_are_analytically_invariant(self):
        image = self.image()
        reference = extract_phase_closure_features(image)
        maximum_error = 0.0
        for shift in ((1, 0), (0, -17), (37, 91), (-128, 127)):
            shifted = np.roll(image, shift=shift, axis=(0, 1))
            error = np.max(
                np.abs(extract_phase_closure_features(shifted) - reference)
            )
            maximum_error = max(maximum_error, float(error))
        self.assertLess(maximum_error, 1e-10)

    def test_d4_orbit_is_rotation_and_reflection_invariant(self):
        image = self.image(321)
        reference = extract_phase_closure_features(image)
        transforms = (np.rot90(image), np.fliplr(image), np.flipud(image).T)
        for transformed in transforms:
            error = np.max(
                np.abs(extract_phase_closure_features(transformed) - reference)
            )
            self.assertLess(float(error), 1e-10)

    def test_arbitrary_positive_real_even_response_is_invariant(self):
        image = self.image(9)
        rng = np.random.default_rng(88)
        raw = rng.uniform(-1.0, 1.0, size=IMAGE_SHAPE)
        neg = (-np.arange(256)) % 256
        even_log_response = 0.5 * (raw + raw[np.ix_(neg, neg)])
        response = np.exp(even_log_response)
        self.assertTrue(np.array_equal(response, response[np.ix_(neg, neg)]))
        filtered = apply_positive_even_frequency_response(image, response)
        error = np.max(
            np.abs(
                extract_phase_closure_features(filtered)
                - extract_phase_closure_features(image)
            )
        )
        self.assertLess(float(error), 1e-10)

        # The provided Gaussian response obeys the same invariant contract.
        gaussian = gaussian_frequency_response(2.0)
        self.assertGreater(float(np.min(gaussian)), 0.0)
        blurred = circular_gaussian_blur(image, sigma=2.0)
        gaussian_error = np.max(
            np.abs(
                extract_phase_closure_features(blurred)
                - extract_phase_closure_features(image)
            )
        )
        self.assertLess(float(gaussian_error), 1e-10)

    def test_phase_jitter_preserves_magnitude_and_returns_real_output(self):
        image = self.image(22)
        surrogate = phase_jitter_surrogate(image, strength=0.8, seed=1729)
        self.assertFalse(np.iscomplexobj(surrogate))
        self.assertEqual(surrogate.dtype, np.float64)
        original_magnitude = np.abs(np.fft.fft2(image))
        surrogate_magnitude = np.abs(np.fft.fft2(surrogate))
        self.assertLess(
            float(np.max(np.abs(original_magnitude - surrogate_magnitude))),
            1e-10,
        )
        # Self-conjugate DC/Nyquist bins remain real and unchanged.
        original_fft = np.fft.fft2(image)
        surrogate_fft = np.fft.fft2(surrogate)
        for index in ((0, 0), (0, 128), (128, 0), (128, 128)):
            self.assertLess(abs(surrogate_fft[index].imag), 1e-10)
            self.assertLess(abs(surrogate_fft[index] - original_fft[index]), 1e-10)

        field = phase_jitter_field(strength=0.5, seed=1729)
        generic = np.ones(IMAGE_SHAPE, dtype=bool)
        generic[np.ix_([0, 128], [0, 128])] = False
        self.assertAlmostEqual(float(np.std(field[generic])), 0.5, delta=0.01)
        neg = (-np.arange(256)) % 256
        np.testing.assert_allclose(field, -field[np.ix_(neg, neg)], atol=0.0)

        small = phase_jitter_surrogate(image, strength=0.25, seed=2718)
        phase_increment = np.angle(np.fft.fft2(small) / original_fft)
        self.assertAlmostEqual(
            float(np.std(phase_increment[generic])), 0.25, delta=0.01
        )

    def test_triplets_and_frozen_group_order_are_valid(self):
        validate_triplet_bank()
        expected_names = tuple(
            f"pcd_{family}_{relation}"
            for family, _, _, relation in GROUP_SPECS
        )
        self.assertEqual(FEATURE_NAMES, expected_names)
        self.assertEqual(len(GROUPS), 10)
        self.assertEqual(len(D4_TRANSFORMS), 8)
        self.assertEqual(SCORE_NAME, "S_phase_closure_deficit")
        all_canonical = []
        for group in GROUPS:
            canonical = [canonical_triplet_key(value) for value in group.triplets]
            self.assertEqual(len(canonical), len(set(canonical)))
            all_canonical.extend(canonical)
            # Full zero-sum permutation/conjugacy quotient plus deterministic
            # cross-group ownership retains at least one complete D4 class.
            self.assertGreaterEqual(len(group.triplets), 4)
            for w1, w2, w3 in group.triplets:
                self.assertEqual(w3, (w1[0] + w2[0], w1[1] + w2[1]))
                for frequency in (w1, w2, w3):
                    self.assertNotEqual(frequency, (0, 0))
                    self.assertNotIn(-128, frequency)
                    self.assertTrue(all(-127 <= value <= 127 for value in frequency))
        self.assertEqual(len(all_canonical), len(set(all_canonical)))
        audit = frequency_reuse_audit()
        self.assertGreater(audit["unique_frequency_count"], 0)
        self.assertGreaterEqual(audit["max_frequency_reuse"], 1)
        self.assertEqual(audit, frequency_reuse_audit())

    def test_named_angular_templates_are_exact_and_non_degenerate(self):
        expected_cosines = {
            "collinear_0": 1.0,
            "acute_45": np.sqrt(0.5),
            "orthogonal_90": 0.0,
            "obtuse_135": -np.sqrt(0.5),
        }
        for relation, expected in expected_cosines.items():
            for left, right in _primitive_pairs(relation):
                left = np.asarray(left, dtype=np.float64)
                right = np.asarray(right, dtype=np.float64)
                cosine = float(
                    np.dot(left, right)
                    / (np.linalg.norm(left) * np.linalg.norm(right))
                )
                self.assertAlmostEqual(cosine, float(expected), places=14)
        for group in GROUPS:
            for w1, w2, w3 in group.triplets:
                self.assertEqual(len({w1, w2, (-w3[0], -w3[1])}), 3)

    def test_stable_direction_selection_is_deterministic_and_strict(self):
        rng = np.random.default_rng(41)
        rows = 2 * 2 * 2 * 5
        jitter = rng.normal(0.3, 0.02, size=(rows, len(FEATURE_NAMES)))
        delta = np.full_like(jitter, -0.1)
        delta[:, 0] = 0.3
        delta[:, 1] = 0.2
        # Coordinate 1 fails exactly one condition and must be rejected.
        sources = np.repeat(["camera_a", "camera_b"], rows // 2)
        strengths = np.tile(np.repeat([0.5, 1.0], 10), 2)
        seeds = np.tile(np.repeat([1729, 2718], 5), 4)
        fail = (sources == "camera_b") & (strengths == 1.0) & (seeds == 2718)
        delta[fail, 1] = 0.0
        real = jitter + delta

        selection = fit_stable_groups(
            real, jitter, sources, strengths, seeds, min_effect=0.0
        )
        permutation = rng.permutation(rows)
        permuted = fit_stable_groups(
            real[permutation],
            jitter[permutation],
            sources[permutation],
            strengths[permutation],
            seeds[permutation],
            min_effect=0.0,
        )
        self.assertEqual(selection.indices, (0,))
        self.assertEqual(selection.indices, permuted.indices)
        self.assertEqual(selection.names, permuted.names)
        np.testing.assert_allclose(selection.condition_effects, permuted.condition_effects)

        normalizer = fit_robust_mad_normalizer(jitter)
        scores = phase_closure_deficit_score(real[:3], normalizer, selection)
        expected = -(real[:3, 0] - normalizer.center[0]) / normalizer.scale[0]
        np.testing.assert_allclose(scores, expected)


if __name__ == "__main__":
    unittest.main()
