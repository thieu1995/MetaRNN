"""Rank short gradient-trained copies and restore the exact validation winner."""

import numpy as np

from metarnn import HybridRnnRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(18).normal(size=(72, 5, 3))
    y = X[:, -1, 1] + 0.2 * X[:, 0, 2]
    # Keep the final 12 samples untouched. For each PSO proposal, train a
    # separate copy for two epochs on 48 samples and score 12 validation samples.
    model = HybridRnnRegressor(
        hidden_size=4,
        dropout=0.1,
        optimization_strategy="local_refinement",
        selector="head",
        meta_optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 6},
        gradient_optimizer="AdamW",
        learning_rate=0.01,
        batch_size=16,
        objective="MAE",
        search_options={"local_epochs": 2, "solver": {"max_evaluations": 12}},
        device="cpu",
        random_state=8,
    ).fit(X[:48], y[:48], validation_data=(X[48:60], y[48:60]))
    # best_solution_ stores the initial coordinates, while model_ stores the
    # trained copy. Evaluate that copy to reproduce the winning score.
    val = model.evaluate(X[48:60], y[48:60], "MAE")["MAE"]
    np.testing.assert_allclose(val, model.best_fitness_, rtol=1e-6)
    print("Winning validation MAE", val, "total trial updates", model.n_gradient_updates_)
    print("Test MAE", model.evaluate(X[60:], y[60:], "MAE"))


if __name__ == "__main__":
    main()
