"""Search a low-dimensional subspace of a heterogeneous recurrent network."""

import numpy as np

from metarnn import MetaRecurrentRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(0).normal(size=(72, 10, 3))
    y = np.column_stack([X[:, -1, 0], X[:, :, 1].mean(axis=1)])
    # A GRU feeds a smaller minGRU. Each subspace coordinate moves a seeded
    # group of weights by signed offsets from initialization. This is a distinct
    # optimization strategy with a smaller population vector than full_weights.
    model = MetaRecurrentRegressor(
        architecture=["gru", "mingru"],
        hidden_size=[10, 6],
        pooling="mean",
        optimizer={"name": "OriginalPSO", "epoch": 4, "pop_size": 8},
        optimization_strategy="subspace",
        objective="RMSE",
        search_options={
            "parameterization": "subspace",
            "rank": 8,
            "fitness_samples": 32,
            "fitness_batch_size": 8,
            "solver": {"max_dimensions": 8, "max_evaluations": 40},
        },
        device="cpu",
        random_state=6,
    ).fit(X[:56], y[:56])
    # Only 32 fixed training windows contribute to fitness. Recompute the final
    # metrics on all test windows. Each prediction still has two output columns.
    print("Network size", model.n_parameters_, "search size", model.best_solution_.size)
    print("Test shape", model.predict(X[56:]).shape)
    print("Test error", model.evaluate(X[56:], y[56:], "RMSE"))


if __name__ == "__main__":
    main()
