from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import audit_realonly_cdas_mechanism_basis as audit


class MechanismBasisAuditTests(unittest.TestCase):
    def test_effective_rank_distinguishes_collinear_and_orthogonal_rays(self):
        collinear = audit.spectral_rank(
            np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        )
        orthogonal = audit.spectral_rank(
            np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        )
        self.assertEqual(collinear["numerical_rank"], 1)
        self.assertAlmostEqual(collinear["entropy_effective_rank"], 1.0)
        self.assertEqual(orthogonal["numerical_rank"], 2)
        self.assertAlmostEqual(orthogonal["entropy_effective_rank"], 2.0)

    def test_source_nuisance_basis_is_rank_at_most_two(self):
        rows = []
        centers = {
            "coco_train": np.asarray([1.0, 0.0, 0.0]),
            "imagenet": np.asarray([0.0, 1.0, 0.0]),
            "lsun": np.asarray([-1.0, -1.0, 0.0]),
        }
        features = ["a", "b", "c"]
        for source, center in centers.items():
            for _ in range(8):
                rows.append({"source": source, **dict(zip(features, center))})
        frame = pd.DataFrame(rows)
        basis, result = audit.nuisance_basis(
            frame, features, np.zeros(3), np.ones(3)
        )
        self.assertEqual(result["basis_rank"], 2)
        self.assertEqual(basis.shape, (3, 2))
        self.assertLess(
            result["source_contrast_reconstruction_relative_error"], 1e-12
        )

    def test_heldout_values_cannot_change_fitted_threshold(self):
        rng = np.random.default_rng(9)
        features = ["a", "b"]
        rows = []
        for source in audit.SOURCE_ORDER:
            for index in range(20):
                rows.append(
                    {"source": source, "a": rng.normal(), "b": rng.normal()}
                )
        reference = pd.DataFrame(rows)
        threshold = pd.DataFrame(rows).copy()
        heldout = pd.DataFrame(rows).copy()
        directions = {
            "loss": np.asarray([1.0, 0.0]),
            "shape": np.asarray([0.0, 1.0]),
        }
        first = audit.fit_and_apply_scores(
            reference,
            threshold,
            heldout,
            features,
            np.zeros(2),
            np.ones(2),
            directions,
        )
        heldout.loc[:, features] += 1000.0
        second = audit.fit_and_apply_scores(
            reference,
            threshold,
            heldout,
            features,
            np.zeros(2),
            np.ones(2),
            directions,
        )
        for score in ("S_loss", "S_shape", "S_cone"):
            self.assertEqual(
                first["scores"][score]["fixed_threshold"],
                second["scores"][score]["fixed_threshold"],
            )

    def test_input_allowlist_is_real_only(self):
        self.assertEqual(
            set(audit.REAL_ONLY_INPUTS),
            {
                "projection",
                "real_metrics",
                "reference",
                "threshold",
                "heldout",
                "shaped_primary",
                "flat_primary",
            },
        )
        for path in audit.REAL_ONLY_INPUTS.values():
            self.assertNotIn("genimage", path.casefold())
            self.assertNotIn("chameleon", path.casefold())


if __name__ == "__main__":
    unittest.main()
