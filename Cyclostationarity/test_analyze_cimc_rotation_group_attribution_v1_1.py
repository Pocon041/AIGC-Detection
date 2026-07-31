"""Image-free tests for the cache-only CIMC rotation group attribution."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import analyze_cimc_rotation_group_attribution_v1_1 as attribution
import run_realonly_cimc_d0_v1_1 as full
from cyclo_pilot import conditional_innovation_cone as cone


def test_frozen_groups_exactly_partition_feature_names() -> None:
    attribution._assert_group_definition(cone.FEATURE_NAMES)
    assert attribution.GROUP_INDICES == {
        "R": tuple(range(0, 9)),
        "U": tuple(range(9, 12)),
        "C": tuple(range(12, 15)),
        "K": tuple(range(15, 17)),
        "H": tuple(range(17, 19)),
    }
    with pytest.raises(full.ProtocolViolation):
        attribution._assert_group_definition(tuple(reversed(cone.FEATURE_NAMES)))


def test_cache_surface_excludes_predictor_fine_and_external_stages() -> None:
    assert tuple(stage.key for stage in attribution.REQUIRED_STAGES) == (
        "scale_original",
        "reference_original",
        "reference_jpeg95",
        "reference_resize0875",
        "direction_original",
        "direction_rotation_fit",
        "intervention_original",
        "intervention_rotation_gate",
    )
    assert all(stage.role != "predictor_gate" for stage in attribution.REQUIRED_STAGES)
    assert all("fine" not in stage.key for stage in attribution.REQUIRED_STAGES)


def test_pullback_uses_full_whitener_projector_not_direction_indices() -> None:
    theta = 0.37
    rotation = np.eye(19, dtype=np.float64)
    rotation[:2, :2] = [
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ]
    scales = np.diag(np.linspace(0.6, 2.4, 19))
    whitener = rotation @ scales @ rotation.T
    nuisance_vector = np.zeros(19, dtype=np.float64)
    nuisance_vector[1] = 1.0
    geometry = SimpleNamespace(
        whitener=whitener,
        nuisance_basis=nuisance_vector[:, None],
    )
    direction = np.zeros(19, dtype=np.float64)
    direction[0] = 1.0
    direction[9] = 0.5
    direction /= np.linalg.norm(direction)
    result = attribution.raw_pullback_group_attribution(geometry, direction)

    projector = np.eye(19) - nuisance_vector[:, None] @ nuisance_vector[None, :]
    expected = whitener @ projector @ direction
    np.testing.assert_allclose(result["raw_standardized_pullback"], expected)
    expected_r = float(np.sum(expected[:9] ** 2) / np.sum(expected**2))
    assert result["groups"]["R"]["squared_pullback_norm_share"] == pytest.approx(
        expected_r
    )
    assert result["share_sum"] == pytest.approx(1.0)
    assert result["direct_whitened_index_masking_used"] is False


def test_projected_group_energy_reconstructs_full_map_and_keeps_cross_terms() -> None:
    generator = np.random.default_rng(13)
    delta = generator.normal(size=(20, 19))
    labels = np.repeat(np.asarray(["a", "b"], dtype=object), 10)
    mixing = generator.normal(size=(19, 19))
    whitener = mixing @ mixing.T + np.eye(19)
    nuisance, _ = np.linalg.qr(generator.normal(size=(19, 3)))
    geometry = SimpleNamespace(whitener=whitener, nuisance_basis=nuisance)
    result = attribution.group_energy_comparison(delta, labels, geometry)
    raw = result["raw_standardized_19d"]
    projected = result["full_whitener_nuisance_projected_19d"]

    assert raw["additive_fraction_sum"] == pytest.approx(1.0, abs=1e-12)
    assert projected["maximum_absolute_reconstruction_error"] < 1e-10
    assert projected["diagonal_plus_cross"] == pytest.approx(
        projected["total_source_balanced_mean_squared_norm"], rel=1e-12, abs=1e-9
    )
    assert projected["cross_terms_make_group_shares_nonadditive"] is True
    assert len(projected["pairwise_cross_terms_2_inner_product"]) == 10


def test_group_fit_slices_raw_columns_before_independent_geometry() -> None:
    rows = 10
    base = np.arange(rows * 19, dtype=np.float64).reshape(rows, 19)
    matrices = {
        "reference_original": base,
        "reference_jpeg95": base + 1.0,
        "reference_resize0875": base + 2.0,
        "direction_original": base + 3.0,
        "direction_rotation_fit": base + 4.0,
        "intervention_original": base + 5.0,
        "intervention_rotation_gate": base + 6.0,
    }
    labels = ["a"] * 5 + ["b"] * 5
    source_labels = {key: labels for key in matrices}
    seen_dimensions: list[int] = []

    class FakeGeometry:
        source_nuisance_rank = 0
        benign_nuisance_rank = 0
        nuisance_rank = 0

        @classmethod
        def fit(cls, reference, sources, *, benign_variants):
            seen_dimensions.append(reference.shape[1])
            assert reference.shape[1] in (9, 3, 2)
            assert all(value.shape == reference.shape for value in benign_variants.values())
            return cls()

        def transform(self, values):
            return np.asarray(values, dtype=np.float64)

    def fake_ray(original, intervened, sources, geometry):
        dimension = original.shape[1]
        assert intervened.shape == original.shape
        return SimpleNamespace(
            direction=np.ones(dimension, dtype=np.float64) / np.sqrt(dimension),
            retained_norm_fraction=1.0,
            minimum_pairwise_source_cosine=1.0,
            pairwise_source_cosines={"a__b": 1.0},
            squared_benign_nuisance_projection=0.0,
        )

    module = SimpleNamespace(
        ReferenceGeometry=FakeGeometry,
        fit_source_balanced_ray=fake_ray,
    )
    result = attribution.fit_group_operators(matrices, source_labels, module)
    assert all(record["fit_succeeded"] for record in result.values())
    assert seen_dimensions == [9, 3, 3, 2, 2]
    assert all(
        record["fit_order"].startswith("raw_columns_then_independent")
        for record in result.values()
    )


def test_run_wrapper_uses_only_strict_cache_rebuilder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps({"locked": True, "parents": {"predictor_sha256": "a" * 64}}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text("opaque\n", encoding="utf-8")
    opaque_manifest = pd.DataFrame(
        [
            {
                "path": r"Z:\must-not-open\real.png",
                "source": "opaque",
                "role": "opaque",
                "content_sha256": "b" * 64,
            }
        ]
    )
    forbidden = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("forbidden image, predictor, or forward surface reached")
    )
    for name in (
        "load_predictor",
        "decode_path",
        "decode_luma",
        "infer_raw_batch",
        "ensure_variant_artifacts",
        "sha256_file",
    ):
        monkeypatch.setattr(full, name, forbidden)
    monkeypatch.setattr(full, "validate_locked_protocol", lambda value: None)
    monkeypatch.setattr(full, "canonical_protocol_sha256", lambda value: "c" * 64)
    monkeypatch.setattr(attribution.pd, "read_csv", lambda path: opaque_manifest.copy())
    monkeypatch.setattr(
        attribution.cache_replay,
        "_validate_manifest_for_cache_replay",
        lambda frame: frame,
    )
    rebuilt = {}

    def cache_builder(manifest, **kwargs):
        rebuilt["stages"] = tuple(stage.key for stage in kwargs["stages"])
        return (
            {key: pd.DataFrame() for key in attribution.REQUIRED_STAGE_KEYS},
            {
                "cache_only": True,
                "strict_artifact_load_count": 0,
                "source_images_opened_or_hashed": 0,
                "predictor_loads": 0,
                "model_forward_passes": 0,
            },
        )

    monkeypatch.setattr(
        attribution.cache_replay, "rebuild_cache_indices", cache_builder
    )
    monkeypatch.setattr(
        attribution,
        "analyze_indices",
        lambda indices, protocol: {"status": "synthetic-cache-only"},
    )
    result = attribution.run_attribution(
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        cache_root=tmp_path / "cache",
    )
    assert rebuilt["stages"] == attribution.REQUIRED_STAGE_KEYS
    assert result["analysis"]["status"] == "synthetic-cache-only"
    assert result["safety_boundary"]["model_forward_passes"] == 0
    assert result["safety_boundary"]["fake_genimage_chameleon_accesses"] == 0


@pytest.mark.parametrize(
    "argument",
    ("--fake", "--genimage", "--chameleon", "--source-image", "--predictor"),
)
def test_cli_has_no_external_or_forward_surface(argument: str) -> None:
    with pytest.raises(SystemExit):
        attribution.parse_args([argument, r"Z:\tripwire"])
