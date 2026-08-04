from __future__ import annotations

import io
from PIL import Image


TARGET_NAMES = (
    "tail_minus_mid", "ultratail_minus_mid", "high_fraction_logit",
    "high_entropy", "top10_concentration",
)
RESIDUAL_STATISTICS = (
    "mean", "median", "mean_absolute", "rms", "absolute_q90",
    "standard_deviation",
)


def conditional_residual_feature_names() -> tuple[str, ...]:
    names = [
        f"conditional_{target}_{statistic}"
        for target in TARGET_NAMES for statistic in RESIDUAL_STATISTICS
    ]
    names.extend(
        f"conditional_{target}_neighbor_autocorrelation"
        for target in TARGET_NAMES
    )
    names.extend(
        f"conditional_correlation_{TARGET_NAMES[first]}__{TARGET_NAMES[second]}"
        for first in range(len(TARGET_NAMES))
        for second in range(first + 1, len(TARGET_NAMES))
    )
    return tuple(names)


FEATURES = list(conditional_residual_feature_names())


def jpeg_roundtrip(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75, subsampling=2,
               optimize=False, progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()
