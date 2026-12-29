"""Choose an LSTM initialization with PSO, then fine-tune using AdamW."""

import numpy as np
from mealpy import PSO

from metarnn import HybridLstmRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(12).normal(size=(72, 6, 2))
    y = X[:, -1, 1] - 0.4 * X[:, 0, 0]
    # PSO searches a mean and a scale for one fixed Gaussian draw. Only the
    # forget projections receive these initial values. The search dimension
    # stays at two as the number of hidden units grows.
    model = HybridLstmRegressor(
        hidden_size=5,
        optimization_strategy="initialization",
        selector="gate:f",
        meta_optimizer=PSO.OriginalPSO(epoch=2, pop_size=6),
        search_options={"parameterization": "normal", "local_epochs": 0},
        objective="MSE",
        gradient_optimizer="AdamW",
        learning_rate=0.02,
        epochs=5,
        batch_size=16,
        random_state=12,
        device="cpu",
    )
    # local_epochs=0 ranks candidates by their initial training loss. The
    # following five gradient epochs can update every trainable coordinate.
    model.fit(X[:48], y[:48], validation_data=(X[48:60], y[48:60]))
    print("Selected mean and scale", model.best_solution_)
    print("Initial MSE", model.best_fitness_, "gradient updates", model.n_gradient_updates_)
    print("Held-out MSE", model.evaluate(X[60:], y[60:], "MSE"))


if __name__ == "__main__":
    main()
