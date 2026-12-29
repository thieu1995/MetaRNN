"""Penalize large errors and weight magnitude with a custom objective."""

import numpy as np

from metarnn import MetaRnnRegressor


def tail_error(actual, predicted, quantile=0.9):
    """Measure an upper quantile of absolute errors in the target units."""
    return float(np.quantile(np.abs(actual - predicted), quantile))


def penalty(weights):
    """Charge a small cost for the mean squared weight magnitude."""
    return 0.001 * float(np.mean(weights**2))


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(11).normal(size=(100, 5, 1))
    y = X[:, -1, 0] + 0.15 * X[:, 0, 0]
    # A callable receives NumPy arrays. Its direction must be explicit. For
    # minimization the regularization term is added to the scalar training cost.
    model = MetaRnnRegressor(
        hidden_size=4,
        architecture_options={"activation": "tanh"},
        optimizer={"name": "OriginalDE", "epoch": 5, "pop_size": 8},
        objective=tail_error,
        objective_direction="min",
        optimization_strategy="full_weights",
        search_options={"metric_params": {"quantile": 0.9}, "regularizer": penalty},
        device="cpu",
        random_state=11,
    ).fit(X[:80], y[:80])
    # Report the prediction error separately from the regularized training cost.
    print("Penalized training cost", model.best_fitness_)
    print("Test errors", model.evaluate(X[80:], y[80:], [tail_error, "MAE"]))


if __name__ == "__main__":
    main()
