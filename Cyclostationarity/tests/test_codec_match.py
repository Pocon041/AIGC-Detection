from pathlib import Path

import numpy as np
from PIL import Image

from cyclo_pilot.codec_match import (
    common_jpeg_rgb,
    common_jpeg_luma,
    jpeg_history,
    matched_history_jpeg_luma,
)


def test_common_and_history_matched_loaders(tmp_path: Path):
    y, x = np.mgrid[:280, :300]
    rgb = np.stack(
        (
            (x % 256).astype(np.uint8),
            (y % 256).astype(np.uint8),
            ((x + y) % 256).astype(np.uint8),
        ),
        axis=-1,
    )
    jpeg_path = tmp_path / "real.jpeg"
    png_path = tmp_path / "fake.png"
    image = Image.fromarray(rgb, mode="RGB")
    image.save(jpeg_path, quality=91, subsampling=2)
    image.save(png_path)
    history = jpeg_history(jpeg_path, 256)
    controlled_rgb = common_jpeg_rgb(jpeg_path, 256, 75, 2)
    common = common_jpeg_luma(jpeg_path, 256, 75, 2)
    matched = matched_history_jpeg_luma(
        png_path, 256, history, 75, 2
    )
    assert controlled_rgb.mode == "RGB"
    assert controlled_rgb.size == (256, 256)
    assert common.shape == (256, 256)
    assert matched.shape == (256, 256)
    assert common.dtype == np.float32
    assert matched.dtype == np.float32
    assert np.all(np.isfinite(common))
    assert np.all(np.isfinite(matched))
    assert len(history.digest) == 64
