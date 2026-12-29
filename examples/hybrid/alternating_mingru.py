"""Alternate gradient updates and PSO on a minGRU readout."""

import numpy as np

from metarnn import HybridMinGruRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(29).normal(size=(64, 8, 3))
    y = X[:, :, 1].mean(axis=1)
    # Three cycles each train the entire network for two epochs, then optimize
    # the head. Each gradient stage creates a fresh Adam optimizer.
    m = HybridMinGruRegressor(
        hidden_size=5,
        pooling="mean",
        epochs=2,
        gradient_optimizer="Adam",
        optimization_strategy="alternating",
        selector="head",
        objective="MAE",
        meta_optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 6},
        search_options={"cycles": 3, "solver": {"max_evaluations": 39}},
        random_state=29,
        device="cpu",
    ).fit(X[:48], y[:48])
    # Search stages share one global budget. Each completed stage can spend
    # one call on the incumbent and twelve on the swarm.
    for row in m.history_:
        if "evaluations" in row:
            print(row["stage"], "calls", row["evaluations"], "MAE", row["best_fitness"])
    print("Total calls", m.n_function_evaluations_, "test MAE", m.evaluate(X[48:], y[48:], "MAE"))


if __name__ == "__main__":
    main()
