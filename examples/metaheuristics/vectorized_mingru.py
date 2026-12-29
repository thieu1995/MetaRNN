"""Compare scalar and vectorized DE fitness for a minGRU."""

import numpy as np
from mealpy import DE

from metarnn import MetaMinGruRegressor


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(14).normal(size=(48, 6, 1))
    y = X[:, -1, 0] + X[:, -2, 0]
    traces = []
    # Use synchronous swarm updates and the same seed in both runs. Changing the
    # update rule as well would change how DE constructs later candidates.
    for vectorized in (False, True):
        model = MetaMinGruRegressor(
            hidden_size=3,
            optimizer=DE.OriginalDE(epoch=2, pop_size=6),
            optimization_strategy="full_weights",
            loss="mse",
            search_options={
                "vectorized": vectorized,
                "fitness_batch_size": 12,
                "solver": {"mode": "swarm"},
            },
            device="cpu",
            random_state=42,
        ).fit(X[:36], y[:36])
        # Batched scoring uses a torch loss. PerMetrics still computes test RMSE
        # after fitting. Fused recurrent kernels may lack vmap support.
        traces.append([row["fitness"] for row in model.optimization_history_])
        print("Vectorized", vectorized, model.evaluate(X[36:], y[36:], "RMSE"))
    np.testing.assert_allclose(*traces, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    main()
