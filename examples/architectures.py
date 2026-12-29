"""Fit each encoder once, including spatial inputs and mixed s/m memory."""

import numpy as np

from metarnn import RecurrentRegressor
from metarnn.architectures import ALIASES


def run():
    """Check the input rank, task and readout for every built-in encoder."""
    # Use the same independent windows for all ordinary cells. Spatial data
    # have an extra height and width, even for a single input channel.
    rng = np.random.default_rng(0)
    data = rng.normal(size=(20, 6, 2))
    movies = rng.normal(size=(20, 6, 1, 5, 5))
    for cell in ALIASES:
        # ConvLSTM receives a complete movie. Only the target is averaged over
        # the last frame, leaving the spatial structure of the input intact.
        x = movies if cell == "convlstm" else data
        y = x[:, -1].reshape(len(x), -1).mean(1)
        kwargs = {}
        if cell == "xlstm":
            # First use scalar memory, then matrix memory. A residual path
            # projects the input to the layer width when the dimensions differ.
            kwargs = dict(num_layers=2, architecture_options={"blocks": ["s", "m"]}, residual=True)
        if cell == "esn":
            # The reservoir stays fixed. Drop the first two states when
            # pooling, then solve a ridge regression for the readout.
            kwargs = dict(
                readout="ridge", pooling="mean", architecture_options={"washout": 2, "leak": 0.8}
            )
        # Each model starts from a fresh seed. Two epochs keep this example
        # short. The ridge readout uses a single solve, independent of epochs.
        model = RecurrentRegressor(
            architecture=cell, hidden_size=4, epochs=2, device="cpu", random_state=12, **kwargs
        )
        model.fit(x[:15], y[:15])
        # The five held-out windows check that prediction and evaluation run.
        # This sample size is too small to establish an architecture ranking.
        print(cell, model.evaluate(x[15:], y[15:], metrics=["RMSE"]))


if __name__ == "__main__":
    run()
