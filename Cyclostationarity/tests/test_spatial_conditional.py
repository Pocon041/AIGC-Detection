from __future__ import annotations

import torch

from cyclo_pilot.spatial_conditional import SpatialConditionalPredictor


def test_spatial_predictor_preserves_grid_and_has_no_resampling() -> None:
    model = SpatialConditionalPredictor()
    values = torch.randn(2, 19, 16, 16)
    output = model(values)
    assert output.shape == (2, 5, 16, 16)
    assert not any(
        isinstance(
            module,
            (
                torch.nn.ConvTranspose2d,
                torch.nn.Upsample,
                torch.nn.MaxPool2d,
                torch.nn.AvgPool2d,
            ),
        )
        for module in model.modules()
    )
