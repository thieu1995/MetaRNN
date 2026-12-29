"""Refine a pretrained GRU and compare the search against its starting weights."""

import numpy as np

from metarnn import HybridGruRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(9).normal(size=(80, 5, 1))
    y = X[:, -1, 0] - X[:, -2, 0]
    # Optimize smooth training loss during pretraining. Switch to absolute
    # error for the bounded search. Wide bounds include the pretrained vector.
    m = HybridGruRegressor(
        hidden_size=3,
        epochs=5,
        learning_rate=0.01,
        loss="mse",
        optimization_strategy="refinement",
        objective="MAE",
        meta_optimizer={"name": "OriginalGWO", "epoch": 3, "pop_size": 8},
        bounds=(-3, 3),
        search_options={"solver": {"max_evaluations": 33}},
        random_state=9,
        device="cpu",
    ).fit(X[:64], y[:64])
    # Compare like with like. Both values below are training MAE, measured
    # before and after search. Test performance can move in either direction.
    print("Training MAE before search", m.optimization_history_[0]["fitness"])
    print("Training MAE after search", m.best_fitness_)
    print("Held-out MAE", m.evaluate(X[64:], y[64:], "MAE"))


if __name__ == "__main__":
    main()
