from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from PIL import Image

import run_realonly_srn_cpl_n0 as runner


def test_stratified_bootstrap_uses_equal_source_macro_mean() -> None:
    rows = [
        {"source": "a", "gain": 1.0},
        {"source": "a", "gain": 3.0},
        {"source": "b", "gain": 10.0},
        {"source": "b", "gain": 10.0},
    ]
    result = runner.stratified_macro_bootstrap(
        rows, "gain", replicates=200, seed=7
    )
    assert result["point"] == 6.0
    assert result["ci95_low"] <= result["point"] <= result["ci95_high"]


def test_native_multiscale_joint_has_frozen_range_then_null_layout(
    tmp_path: Path,
) -> None:
    y, x = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rgb = np.stack(((x + y) % 256, x, y), axis=-1).astype(np.uint8)
    image_path = tmp_path / "image.png"
    Image.fromarray(rgb, mode="RGB").save(image_path)
    protocol = runner.read_protocol(Path("srn_cpl_n0_protocol_v1.json"))
    levels = runner.native_joint_levels(image_path, protocol, stride=8)
    assert len(levels) == 3
    assert [values.shape for values in levels] == [(1024, 4)] * 3
    assert all(np.all(np.isfinite(values)) for values in levels)


def test_runner_surface_has_no_target_dataset_argument_or_import() -> None:
    source = inspect.getsource(runner)
    assert "add_argument(\"--dataset" not in source
    assert "add_argument(\"--manifest" not in source
    # The deny audit may name forbidden datasets as zero counts; path-loading
    # logic must still be anchored solely to the frozen real crosswalk.
    assert "real_crosswalk" in source
    assert "fake_manifest" not in source
    assert "chameleon_manifest" not in source.lower()


def test_stable_seed_is_reproducible_and_part_sensitive() -> None:
    assert runner.stable_seed(1, "a", 2) == runner.stable_seed(1, "a", 2)
    assert runner.stable_seed(1, "a", 2) != runner.stable_seed(1, "b", 2)
