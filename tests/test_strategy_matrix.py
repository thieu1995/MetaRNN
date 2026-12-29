"""Exercise each encoder at task and search boundaries, including raw forecasting."""

import numpy as np
import pytest

from metarnn import HybridRecurrentRegressor, MetaRecurrentRegressor, RecurrentRegressor
from metarnn.architectures import ALIASES
from metarnn.forecasting import forecast, windows
from metarnn.model_selection import FeatureSearch, MultiObjectiveSearch, TemporalSearch

pytestmark = pytest.mark.slow
cfg = dict(epochs=1, hidden_size=2, device="cpu", random_state=12)
budget = {"max_evaluations": 3}
cv = dict(
    cv=2,
    solver=budget,
    random_state=9,
    optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 5},
)
series = np.random.default_rng(5).normal(size=(24, 2))


@pytest.mark.parametrize("cell", ALIASES)
def test_joint_search(cell):
    x, y = windows(series, 3)
    if cell == "convlstm":
        x = x[..., None, None]
    base = RecurrentRegressor(architecture=cell, **cfg)
    space = {"learning_rate": [0.02, 0.01], "hidden_size": [2, 3], "pooling": ["mean", "last"]}
    s = FeatureSearch(base, space, **cv).fit(x, y)
    assert s.predict(x).shape == y.shape
    assert s.selected_features_.size > 0 and s.best_params_["pooling"] in {"mean", "last"}
    multi = MultiObjectiveSearch(
        base,
        space,
        objectives={"MAE": "min", "n_parameters": "min"},
        weights=[[0.2, 0.8], [0.9, 0.1]],
        **cv,
    ).fit(x, y)
    assert multi.pareto_front_
    assert multi.best_estimator_.n_parameters_ == multi.best_score_[1]


@pytest.mark.parametrize("cell", [k for k in ALIASES if k != "convlstm"])
def test_forecast(cell):
    base = RecurrentRegressor(architecture=cell, **cfg)
    s = TemporalSearch(base, {"lookback": [3, 4]}, horizon=2, **cv).fit(series)
    assert s.origins_[0] == 4
    np.testing.assert_allclose(
        s.predict(series).reshape(2, 2),
        forecast(s.best_estimator_, series, s.best_params_["lookback"], horizon=2),
    )


@pytest.mark.parametrize("cell", ALIASES)
def test_readout_and_blocks(cell):
    x, y = windows(series, 3)
    if cell == "convlstm":
        x = x[..., None, None]
    m = MetaRecurrentRegressor(
        architecture=cell,
        optimization_strategy="partial_weights",
        search_options={"solver": budget},
        **cfg,
    ).fit(x, y)
    assert m.best_solution_.size == sum(p.numel() for p in m.model_.head.parameters())
    h = HybridRecurrentRegressor(
        architecture=cell,
        optimization_strategy="blockwise",
        search_options={"solver": budget},
        **cfg,
    ).fit(x, y)
    assert h.n_gradient_updates_ == 1 and h.n_function_evaluations_ == 3
