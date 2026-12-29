"""Predict two future frames directly and inspect the error at each lead."""

import numpy as np

from metarnn import ConvLstmRegressor
from metarnn.forecasting import forecast, windows


def run():
    """Train on a moving point without losing the spatial axes."""
    # Each of 40 frames contains one channel and an 8 by 8 grid. A point
    # moves to the right and wraps around at the edge of the grid.
    frames = np.zeros((40, 1, 8, 8), dtype=np.float32)
    time = np.arange(len(frames))
    frames[time, 0, 3, time % 8] = 1.0

    # Reserve the final two frames before constructing training windows.
    # Each example contains four past frames. Targets stack the two leads
    # on the channel axis and keep height and width in their original order.
    observed, future = frames[:-2], frames[-2:]
    x, y = windows(observed, lookback=4, horizon=2)
    assert x.shape == (33, 4, 1, 8, 8)
    assert y.shape == (33, 2, 8, 8)

    # A shared linear readout at each pixel maps the last hidden map to both
    # leads. A pooled readout would discard the output image coordinates.
    model = ConvLstmRegressor(
        spatial_output=True,
        hidden_size=4,
        architecture_options={"kernel_size": 3, "peepholes": True},
        epochs=3,
        batch_size=8,
        device="cpu",
        random_state=9,
    ).fit(x, y)

    # Forecast restores (lead, channel, height, width). The held-out future
    # enters only the error calculation. Average squared errors over pixels
    # and channels first, then take one square root per lead.
    predicted = forecast(model, observed, lookback=4, horizon=2)
    assert predicted.shape == future.shape
    print("Pixel RMSE by lead", np.sqrt(((predicted - future) ** 2).mean(axis=(1, 2, 3))))


if __name__ == "__main__":
    run()
