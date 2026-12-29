"""Rolling-origin validation and a recursive multivariate forecast."""

import numpy as np
from sklearn.pipeline import make_pipeline

from metarnn import GruRegressor
from metarnn.forecasting import backtest, forecast, windows
from metarnn.preprocessing import SequenceScaler


def run():
    """Compare a multi-output backtest with a future recursive rollout."""
    # Rows are successive times. Each origin has two observed variables.
    t = np.arange(60)
    data = np.column_stack([np.sin(t / 3), np.cos(t / 3)])
    # Cloning this pipeline at each origin fits scaling on past inputs only.
    # The targets stay in the original units of the sine and cosine series.
    predictor = make_pipeline(
        SequenceScaler(), GruRegressor(hidden_size=6, epochs=3, device="cpu", random_state=2)
    )
    # A six-row lookback predicts all three leads together. The first origin
    # uses rows 0 through 47 and evaluates rows 48 through 50. Advancing by
    # three yields four non-overlapping test intervals in this 60-row series.
    results = backtest(predictor, data, lookback=6, horizon=3, initial=48, step=3)
    # The result axes are forecast origin, lead and variable. Average over
    # origins and variables separately for each lead to see the error by horizon.
    errors = results["predicted"] - results["true"]
    print("Origins", results["origins"], "RMSE by lead", np.sqrt((errors**2).mean(axis=(0, 2))))
    # After backtesting, refit on all observed history for deployment. This
    # second model learns just one lead. Each prediction becomes the newest
    # observation for the following recursive step, without seeing future truth.
    predictor.fit(*windows(data, 6))
    print(forecast(predictor, data, 6, 3, strategy="recursive"))


if __name__ == "__main__":
    run()
