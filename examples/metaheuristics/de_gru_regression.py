"""Fit every GRU weight with Differential Evolution and inspect the evaluation budget."""

import numpy as np
from mealpy import DE

from metarnn import MetaGruRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # Each window has eight observations and two sensors. Predict the sum of
    # signals from different times. Reserve 16 independent examples for testing.
    X = np.random.default_rng(10).normal(size=(80, 8, 2))
    y = X[:, -1, 0] + 0.3 * X[:, 0, 1]
    model = MetaGruRegressor(
        hidden_size=3,
        optimizer=DE.OriginalDE(epoch=4, pop_size=8),
        optimization_strategy="full_weights",
        objective="RMSE",
        bounds={"head.*": (-2, 2), "*": (-1, 1)},
        # Initialization costs eight calls. Four generations cost another 32.
        search_options={"solver": {"max_evaluations": 40, "max_dimensions": 200}},
        random_state=10,
        device="cpu",
    )
    model.fit(X[:64], y[:64])
    # The network has 3 * 3 * (2 + 3 + 2) recurrent and four head parameters.
    # All 67 enter the solution vector. No optimizer.step() is involved.
    assert model.best_solution_.size == model.n_parameters_ == 67
    assert model.n_gradient_updates_ == 0
    print("DE calls", model.n_function_evaluations_, "training RMSE", model.best_fitness_)
    print("Held-out metrics", model.evaluate(X[64:], y[64:], ["RMSE", "MAE"]))


if __name__ == "__main__":
    main()
