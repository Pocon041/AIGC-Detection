from __future__ import annotations

import numpy as np

from export_csd_d0_examples import reconstruct_patch_map


def test_reconstruct_patch_map_preserves_non_overlapping_patches() -> None:
    vectors = np.asarray(
        [
            np.arange(16),
            np.arange(16) + 20,
        ],
        dtype=np.float64,
    )
    positions = np.asarray([[0, 0], [4, 4]])
    output = reconstruct_patch_map(vectors, positions, 8, 4)
    assert np.allclose(output[:4, :4], vectors[0].reshape(4, 4))
    assert np.allclose(output[4:, 4:], vectors[1].reshape(4, 4))
    assert np.isnan(output[:4, 4:]).all()
