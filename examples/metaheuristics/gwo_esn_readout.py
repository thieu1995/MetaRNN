"""Compare ridge regression and Grey Wolf Optimization on the same fixed ESN."""

import numpy as np

from metarnn import EsnRegressor, MetaEsnRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(18).normal(size=(96, 12, 2))
    y = X[:, -1, 0] - 0.5 * X[:, -2, 1]
    # Match the seed, input scale, sparsity and leak. The reservoir is a fixed
    # buffer for both methods. A washout removes the first states from pooling.
    config = dict(
        hidden_size=12,
        pooling="mean",
        device="cpu",
        random_state=31,
        architecture_options={"spectral_radius": 0.8, "leak": 0.7, "sparsity": 0.65, "washout": 3},
    )
    ridge = EsnRegressor(**config, readout="ridge", ridge_alpha=0.01)
    wolves = MetaEsnRegressor(
        **config,
        optimization_strategy="partial_weights",
        selector="head",
        objective="MAE",
        bounds=(-4, 4),
        optimizer={"name": "OriginalGWO", "epoch": 5, "pop_size": 8},
    )
    # Ridge minimizes penalized squared error. GWO searches bounded coefficients
    # for absolute error. Evaluate both on the same untouched observations.
    for name, model in [("Ridge", ridge), ("GWO", wolves)]:
        model.fit(X[:72], y[:72])
        print(name, model.evaluate(X[72:], y[72:], ["MAE", "RMSE"]))
    assert wolves.best_solution_.size == 13
    print("GWO calls", wolves.n_function_evaluations_)


if __name__ == "__main__":
    main()
