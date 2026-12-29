"""Tune a spatial ConvLSTM readout with PSO and forecast a future frame."""

import numpy as np

from metarnn import MetaConvLstmRegressor
from metarnn.forecasting import forecast, windows


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # One bright pixel moves diagonally across a small periodic image. Keep the
    # last frame apart before generating any training inputs or future targets.
    frames = np.zeros((36, 1, 5, 5), dtype=np.float32)
    t = np.arange(len(frames))
    frames[t, 0, t % 5, t % 5] = 1
    past = frames[:-1]
    X, y = windows(past, lookback=4)
    # A width-three head uses three coefficients and one bias shared by all
    # pixels. Spatial output keeps the height and width in both prediction and loss.
    model = MetaConvLstmRegressor(
        hidden_size=3,
        spatial_output=True,
        optimizer={"name": "OriginalPSO", "epoch": 3, "pop_size": 8},
        optimization_strategy="partial_weights",
        selector="head",
        objective="MSE",
        random_state=3,
        device="cpu",
    ).fit(X, y)
    assert model.best_solution_.size == 4
    pred = forecast(model, past, 4)
    print("Frame shape", pred.shape, "test pixel RMSE", np.sqrt(((pred - frames[-1:]) ** 2).mean()))


if __name__ == "__main__":
    main()
