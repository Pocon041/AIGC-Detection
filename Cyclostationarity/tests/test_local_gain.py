import numpy as np

from cyclo_pilot.local_gain import _patch_means, local_feature_names


def test_patch_means_preserve_band_and_tile_order() -> None:
    values = np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4)
    result = _patch_means(values, 2)
    assert result.shape == (2, 2, 2)
    assert np.isclose(result[0, 0, 0], np.mean(values[0, :2, :2]))
    assert np.isclose(result[1, 1, 1], np.mean(values[1, 2:, 2:]))


def test_local_feature_names_cover_all_statistics() -> None:
    names = local_feature_names(("j1_D", "j1_H"), (16, 32))
    assert len(names) == 2 * 4 * 2
    assert names[0] == "p16_q10_j1_D"
    assert names[-1] == "p32_iqr_j1_H"
