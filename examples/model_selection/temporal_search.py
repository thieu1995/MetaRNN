"""Choose lookback, sampling stride and input channels on a chronological grid."""

import numpy as np

from metarnn import GruRegressor
from metarnn.model_selection import TemporalSearch


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    t = np.arange(100)
    series = np.column_stack(
        [np.sin(t / 4), np.cos(t / 4), np.random.default_rng(3).normal(size=len(t))]
    )
    # Predict only the first channel. Exclude the last two rows from all model
    # selection and preprocessing. Pass raw rows in chronological order.
    history = series[:-2]
    search = TemporalSearch(
        GruRegressor(epochs=3, random_state=3, device="cpu"),
        {"lookback": [4, 6, 8], "stride": [1, 2], "hidden_size": [3, 5]},
        horizon=2,
        feature_selection=True,
        min_features=1,
        cv=3,
        scoring="neg_mean_absolute_error",
        optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 6},
        random_state=3,
    ).fit(history, history[:, 0])
    # Candidates share validation origins even when their windows have different
    # lengths. The first prediction at deployment starts immediately after history.
    prediction = search.predict(history).reshape(2)
    print("Window", search.best_params_, "input channels", search.selected_features_)
    print("Forecast", prediction, "observed", series[-2:, 0])
    print("MAE over both leads", np.abs(prediction - series[-2:, 0]).mean())


if __name__ == "__main__":
    main()
