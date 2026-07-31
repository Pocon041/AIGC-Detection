from __future__ import annotations

import numpy as np
import pytest

from cyclo_pilot.srn_range_null import (
    PARTITION_ORIGINS,
    all_origin_range_null_vectors,
    multiscale_all_path_range_null_vectors,
    range_null_context_field,
    split_range_and_null,
)


def _lexicographic_rows(values: np.ndarray) -> np.ndarray:
    return values[np.lexsort(values.T[::-1])]


def test_constant_image_has_constant_range_and_zero_null() -> None:
    field = range_null_context_field(np.full((8, 10), 0.25, dtype=np.float64))
    np.testing.assert_allclose(field[..., :9], 0.5, atol=0.0)
    np.testing.assert_allclose(field[..., 9:], 0.0, atol=0.0)


def test_field_layout_and_split_are_explicit() -> None:
    image = np.arange(80, dtype=np.float64).reshape(8, 10)
    field = range_null_context_field(image, origin=(1, 1))
    assert field.shape == (4, 5, 12)
    vectors = all_origin_range_null_vectors(image, stride=2, origins=((1, 1),))
    assert vectors.shape == (2 * 3, 12)
    range_context, null = split_range_and_null(vectors)
    np.testing.assert_array_equal(range_context, vectors[:, :9])
    np.testing.assert_array_equal(null, vectors[:, 9:])


def test_five_by_five_context_has_explicit_dynamic_layout() -> None:
    image = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    vectors = all_origin_range_null_vectors(
        image,
        stride=2,
        origins=((0, 0),),
        context_size=5,
    )
    assert vectors.shape == (4 * 4, 28)
    range_context, null = split_range_and_null(vectors, context_size=5)
    assert range_context.shape == (16, 25)
    assert null.shape == (16, 3)


@pytest.mark.parametrize("shift", [(1, 0), (0, 1), (1, 1), (3, 2)])
def test_all_origin_dense_tokens_are_translation_invariant_as_a_multiset(
    shift: tuple[int, int],
) -> None:
    rng = np.random.default_rng(20260731)
    image = rng.normal(size=(10, 12))
    original = all_origin_range_null_vectors(image, stride=1)
    shifted = all_origin_range_null_vectors(
        np.roll(image, shift=shift, axis=(0, 1)),
        stride=1,
    )
    np.testing.assert_allclose(
        _lexicographic_rows(original),
        _lexicographic_rows(shifted),
        rtol=0.0,
        atol=0.0,
    )


def test_stride_and_origin_counts_are_deterministic() -> None:
    image = np.zeros((16, 20), dtype=np.float64)
    vectors = all_origin_range_null_vectors(image, stride=4)
    expected_per_origin = 2 * 3
    assert vectors.shape == (len(PARTITION_ORIGINS) * expected_per_origin, 12)


def test_multiscale_phase_paths_have_equal_dense_counts() -> None:
    image = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    levels = multiscale_all_path_range_null_vectors(image, levels=3, stride=1)
    assert [values.shape for values in levels] == [(256, 12)] * 3


@pytest.mark.parametrize("shift", [(1, 0), (0, 1), (3, 2)])
def test_multiscale_dense_phase_paths_are_translation_invariant(
    shift: tuple[int, int],
) -> None:
    rng = np.random.default_rng(31)
    image = rng.normal(size=(16, 16))
    original = multiscale_all_path_range_null_vectors(image, levels=3)
    shifted = multiscale_all_path_range_null_vectors(
        np.roll(image, shift=shift, axis=(0, 1)),
        levels=3,
    )
    for original_level, shifted_level in zip(original, shifted, strict=True):
        np.testing.assert_allclose(
            _lexicographic_rows(original_level),
            _lexicographic_rows(shifted_level),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("levels", [0, -1, 1.5, True])
def test_invalid_level_count_is_rejected(levels: object) -> None:
    with pytest.raises(ValueError):
        multiscale_all_path_range_null_vectors(
            np.zeros((8, 8)), levels=levels  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad_image",
    [np.zeros((2, 2, 1)), np.asarray([[np.nan, 0.0], [0.0, 0.0]])],
)
def test_invalid_images_are_rejected(bad_image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        all_origin_range_null_vectors(bad_image)


@pytest.mark.parametrize("stride", [0, -1, 1.5, True])
def test_invalid_stride_is_rejected(stride: object) -> None:
    with pytest.raises(ValueError):
        all_origin_range_null_vectors(np.zeros((4, 4)), stride=stride)  # type: ignore[arg-type]


@pytest.mark.parametrize("context_size", [0, 2, -1, 2.5, True])
def test_invalid_context_size_is_rejected(context_size: object) -> None:
    with pytest.raises(ValueError):
        all_origin_range_null_vectors(
            np.zeros((8, 8)), context_size=context_size  # type: ignore[arg-type]
        )
