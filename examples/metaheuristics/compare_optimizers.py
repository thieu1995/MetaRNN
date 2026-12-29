"""Compare three MEALPY optimizers with the same readout and fitness budget."""

import numpy as np
from mealpy import DE, PSO
from sklearn.base import clone

from metarnn import MetaEsnClassifier
from metarnn.optimization import optimizers


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # The same fixed reservoir, training samples and classification objective
    # are used for every solver. The factory creates a fresh PSO each time.
    X = np.random.default_rng(7).normal(size=(80, 6, 2))
    y = (X[:, -1, 1] > 0).astype(int)
    solvers = {
        "DE": DE.OriginalDE(epoch=3, pop_size=8),
        "PSO": lambda: PSO.OriginalPSO(epoch=3, pop_size=8),
        "GWO": {"name": "OriginalGWO", "epoch": 3, "pop_size": 8},
    }
    print("Available MEALPY classes", len(optimizers()))
    base = MetaEsnClassifier(
        hidden_size=6,
        optimization_strategy="partial_weights",
        objective="log_loss",
        search_options={"solver": {"max_evaluations": 32}},
        device="cpu",
        random_state=4,
    )
    # Rank solvers on validation data only. Use clones so the final training run
    # never inherits weights, a fitted population or a validation history.
    scores = {}
    for name, solver in solvers.items():
        m = clone(base).set_params(optimizer=solver).fit(X[:48], y[:48])
        scores[name] = m.evaluate(X[48:64], y[48:64], "log_loss")["log_loss"]
        print(name, "calls", m.n_function_evaluations_, "validation log loss", scores[name])
    winner = min(scores, key=scores.get)
    final = clone(base).set_params(optimizer=solvers[winner]).fit(X[:64], y[:64])
    print(
        "Selected solver",
        winner,
        "test metrics",
        final.evaluate(X[64:], y[64:], ["accuracy", "log_loss"]),
    )


if __name__ == "__main__":
    main()
