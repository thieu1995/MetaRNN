"""Exercise S01 through S09 on bounded, offline problems."""

import numpy as np
from mealpy import DE, PSO

from metarnn import GruRegressor, HybridLstmRegressor, LstmRegressor, MetaGruRegressor
from metarnn.model_selection import FeatureSearch, MetaheuristicSearchCV, TemporalSearch
from metarnn.optimization import MultiObjectiveSearch


def run():
    """Use a small validation budget to demonstrate search contracts."""
    # Windows are independent, so two-fold CV is appropriate. The response
    # uses the final observation of feature 1. Keep eight samples for testing.
    rng = np.random.default_rng(4)
    x = rng.normal(size=(40, 4, 3))
    y = x[:, -1, 1]
    test_x, test_y = x[32:], y[32:]
    x, y = x[:32], y[:32]
    base = dict(hidden_size=3, epochs=2, device="cpu", random_state=42)
    # MEALPY counts generations separately from initialization. These tiny
    # budgets illustrate the interface and are not performance recommendations.
    de = DE.OriginalDE(epoch=1, pop_size=6)
    pso = PSO.OriginalPSO(epoch=1, pop_size=5)
    search = dict(optimizer=de, cv=2, random_state=42)
    # S01. Decode integer widths and depths, continuous dropout, and log-scale
    # learning rates. A fresh estimator trains inside every validation fold.
    space = {
        "hidden_size": [2, 4],
        "num_layers": {"type": "integer", "low": 1, "high": 2},
        "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
        "dropout": {"type": "float", "low": 0.0, "high": 0.25},
    }
    tune = MetaheuristicSearchCV(
        LstmRegressor(**base), space, scoring="neg_mean_squared_error", **search
    ).fit(x, y)
    # The winner is refit on all 32 development samples. Use the held-out
    # samples only for the final report, never to choose search bounds.
    print("Test MAE", tune.best_estimator_.evaluate(test_x, test_y, "MAE"))
    print(tune.best_params_, tune.best_estimator_.n_parameters_)
    # S02. A string means a homogeneous encoder. A list means a mixed stack.
    # The parameter cap rejects infeasible candidates before training.
    nas = MetaheuristicSearchCV(
        GruRegressor(**base),
        {"architecture": ["gru", ["rnn", "lstm"]], "pooling": ["last", "mean"]},
        constraints={"n_parameters": 500},
        **search,
    ).fit(x, y)
    print(nas.best_params_)
    # S03 and S06. Initialization selects the weights before training. Head
    # and refinement search after pretraining, with different parameter masks.
    # Alternating and blockwise use repeated stages. Local refinement scores
    # independent trained copies and restores the exact winning state.
    for stage in (
        "initialization",
        "head",
        "alternating",
        "refinement",
        "blockwise",
        "local_refinement",
    ):
        hybrid = HybridLstmRegressor(
            meta_optimizer=pso, gradient_optimizer="AdamW", optimization_strategy=stage, **base
        ).fit(x, y)
        print(stage, hybrid.n_gradient_updates_)
    # S04 and S05. Partial search changes only the readout by default. Full
    # search changes every eligible coordinate. Neither runs backpropagation.
    for stage in ("partial_weights", "full_weights"):
        pure = MetaGruRegressor(
            optimizer=de, optimization_strategy=stage, objective="MSE", bounds=(-1.0, 1.0), **base
        ).fit(x, y)
        print(stage, pure.best_fitness_, "evaluations", pure.n_function_evaluations_)
    # S07. Select the same feature columns at every time step. The penalty
    # charges for the fraction retained. Call predict on the search object so
    # that the learned mask is applied automatically.
    features = FeatureSearch(
        GruRegressor(**base), {"hidden_size": [2, 3]}, sparsity_penalty=0.02, **search
    ).fit(x, y)
    print(features.selected_features_, features.predict(test_x).shape)
    # S08. Start again from a raw time series. Search only over past lags,
    # with the same two future leads and validation origins for all candidates.
    series = rng.normal(size=(60, 2)).cumsum(0)
    temporal = TemporalSearch(
        GruRegressor(**base), {"lookback": [3, 6], "stride": [1, 2]}, horizon=2, **search
    ).fit(series)
    print(temporal.predict(series))
    # S09. Scale the objectives to comparable magnitudes before combining them.
    # Each run minimizes a scalar cost. The external archive keeps observed
    # configurations for which no other trial improves every trade-off.
    # Latency depends on hardware and load even when random seeds are fixed.
    multi = MultiObjectiveSearch(
        GruRegressor(**base),
        objectives={"RMSE": "min", "n_parameters": "min", "inference_latency": "min"},
        search_space={"hidden_size": [2, 4], "num_layers": [1, 2]},
        method="scalarization",
        scales=[1, 100, 0.001],
        **search,
    ).fit(x, y)
    print(multi.pareto_front_)


if __name__ == "__main__":
    run()
