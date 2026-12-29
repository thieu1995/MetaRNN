"""Tune a reservoir and its ridge penalty on a one-step forecasting task."""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from metarnn import EsnRegressor
from metarnn.forecasting import windows
from metarnn.model_selection import MetaheuristicSearchCV


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    series = np.sin(np.arange(128) / 5) + np.random.default_rng(1).normal(0, 0.04, 128)
    X, y = windows(series, lookback=12, horizon=1)
    # Reserve the last 16 origins for evaluation. Each prediction uses real
    # observations preceding its own origin, as in rolling one-step forecasting.
    # The outer optimizer searches reservoir settings, while ridge regression
    # solves only the linear readout within each fold.
    search = MetaheuristicSearchCV(
        EsnRegressor(readout="ridge", pooling="mean", random_state=10, device="cpu"),
        {
            "hidden_size": [8, 16],
            "architecture_options": [
                {"spectral_radius": r, "leak": a, "washout": 2}
                for r in (0.6, 0.9)
                for a in (0.3, 0.8)
            ],
            "ridge_alpha": {"type": "float", "low": 0.0001, "high": 0.1, "log": True},
        },
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_squared_error",
        optimizer={"name": "OriginalPSO", "epoch": 2, "pop_size": 6},
        random_state=10,
    ).fit(X[:-16], y[:-16])
    print("Best reservoir", search.best_params_)
    print("Rolling test RMSE", np.sqrt(np.mean((search.predict(X[-16:]) - y[-16:]) ** 2)))


if __name__ == "__main__":
    main()
