from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin


@dataclass(frozen=True)
class JPEGHistory:
    qtables: tuple[tuple[int, ...], ...]
    subsampling: int
    crop_phase_y: int
    crop_phase_x: int

    @property
    def digest(self) -> str:
        serialized = json.dumps(
            {
                "qtables": self.qtables,
                "subsampling": self.subsampling,
                "crop_phase_y": self.crop_phase_y,
                "crop_phase_x": self.crop_phase_x,
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def center_crop_rgb(
    path: Path, resolution: int
) -> tuple[Image.Image, int, int]:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if width < resolution or height < resolution:
            raise ValueError(
                f"{path} is {width}x{height}, below "
                f"{resolution}x{resolution}"
            )
        left = (width - resolution) // 2
        top = (height - resolution) // 2
        crop = image.crop(
            (left, top, left + resolution, top + resolution)
        )
    return crop, top % 8, left % 8


def jpeg_history(path: Path, resolution: int) -> JPEGHistory:
    with Image.open(path) as source:
        width, height = source.size
        if width < resolution or height < resolution:
            raise ValueError("JPEG is below the requested resolution")
        if source.format != "JPEG" or not source.quantization:
            raise ValueError("Matched history requires a JPEG source")
        # Some ImageNet JPEGs store the non-standard value 0 for "unspecified";
        # Pillow leaves these unchanged, so it is equivalent to orientation 1.
        if int(source.getexif().get(274, 1)) not in (0, 1):
            raise ValueError(f"Rotated EXIF JPEG history is unsupported: {path}")
        qtables = tuple(
            tuple(int(value) for value in source.quantization[key])
            for key in sorted(source.quantization)
        )
        subsampling = int(JpegImagePlugin.get_sampling(source))
        # Pillow reports -1 for single-component grayscale JPEGs because
        # chroma subsampling is undefined.  After RGB conversion, 4:4:4 is the
        # faithful no-chroma-decimation control for replaying that history.
        if subsampling == -1 and len(getattr(source, "layer", ())) == 1:
            subsampling = 0
        left = (width - resolution) // 2
        top = (height - resolution) // 2
    if subsampling not in (0, 1, 2):
        raise ValueError(
            f"Unsupported JPEG subsampling {subsampling} for {path}"
        )
    return JPEGHistory(
        qtables=qtables,
        subsampling=subsampling,
        crop_phase_y=top % 8,
        crop_phase_x=left % 8,
    )


def _jpeg_roundtrip(
    image: Image.Image,
    *,
    quality: int | None = None,
    qtables: tuple[tuple[int, ...], ...] | None = None,
    subsampling: int = 2,
) -> Image.Image:
    buffer = io.BytesIO()
    arguments: dict[str, object] = {
        "format": "JPEG",
        "subsampling": int(subsampling),
        "optimize": False,
        "progressive": False,
    }
    if qtables is not None:
        arguments["qtables"] = [list(table) for table in qtables]
    elif quality is not None:
        arguments["quality"] = int(quality)
    else:
        raise ValueError("JPEG roundtrip needs quality or qtables")
    image.save(buffer, **arguments)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def _simulate_first_history(
    crop: Image.Image, history: JPEGHistory
) -> Image.Image:
    phase_y = history.crop_phase_y
    phase_x = history.crop_phase_x
    array = np.asarray(crop)
    padded = np.pad(
        array,
        (
            (phase_y, 0),
            (phase_x, 0),
            (0, 0),
        ),
        mode="reflect",
    )
    canvas = Image.fromarray(padded, mode="RGB")
    decoded = _jpeg_roundtrip(
        canvas,
        qtables=history.qtables,
        subsampling=history.subsampling,
    )
    return decoded.crop(
        (
            phase_x,
            phase_y,
            phase_x + crop.width,
            phase_y + crop.height,
        )
    )


def rgb_to_luma(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    return (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ).astype(np.float32, copy=False)


def common_jpeg_luma(
    path: Path,
    resolution: int,
    final_quality: int,
    final_subsampling: int,
) -> np.ndarray:
    crop, _, _ = center_crop_rgb(path, resolution)
    decoded = _jpeg_roundtrip(
        crop,
        quality=final_quality,
        subsampling=final_subsampling,
    )
    return rgb_to_luma(decoded)


def common_jpeg_rgb(
    path: Path,
    resolution: int,
    final_quality: int,
    final_subsampling: int,
) -> Image.Image:
    """Return a codec-controlled RGB crop for visual backbones."""
    crop, _, _ = center_crop_rgb(path, resolution)
    return _jpeg_roundtrip(
        crop,
        quality=final_quality,
        subsampling=final_subsampling,
    )


def matched_history_jpeg_luma(
    path: Path,
    resolution: int,
    history: JPEGHistory | None,
    final_quality: int,
    final_subsampling: int,
) -> np.ndarray:
    crop, _, _ = center_crop_rgb(path, resolution)
    if history is not None:
        crop = _simulate_first_history(crop, history)
    decoded = _jpeg_roundtrip(
        crop,
        quality=final_quality,
        subsampling=final_subsampling,
    )
    return rgb_to_luma(decoded)


def matched_history_jpeg_rgb(
    path: Path,
    resolution: int,
    history: JPEGHistory | None,
    final_quality: int,
    final_subsampling: int,
) -> Image.Image:
    """Return an RGB crop with an optional simulated historical JPEG pass.

    This is an experimental codec-history control.  ``history`` describes the
    quantization tables, subsampling, and crop-grid phase to apply before the
    final common JPEG pass.  Passing ``None`` applies only the final pass.
    """
    crop, _, _ = center_crop_rgb(path, resolution)
    if history is not None:
        crop = _simulate_first_history(crop, history)
    return _jpeg_roundtrip(
        crop,
        quality=final_quality,
        subsampling=final_subsampling,
    )
