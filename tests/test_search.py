import json

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

from metarnn import GruClassifier, GruRegressor
from metarnn.model_selection import FeatureSearch, MetaheuristicSearchCV, TemporalSearch
from metarnn.optimization import MultiObjectiveSearch, dominates, pareto_front, scalarize
from metarnn.preprocessing import SequenceScaler

X = np.random.default_rng(1).normal(size=(24, 4, 3))
y = X[:, -1, 0]
cfg = dict(
    optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 5},
    cv=2,
    random_state=3,
    solver={"max_evaluations": 4},
)
reg = GruRegressor(hidden_size=2, epochs=1, device="cpu")


def test_config():
    space = dict(
        architecture=["rnn", ["gru", "lstm"]],
        hidden_size=[2, 3],
        bidirectional={"type": "binary"},
        learning_rate={"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
    )
    s = MetaheuristicSearchCV(
        reg,
        space,
        **cfg,
        trial_epochs=1,
        promote=1,
        scoring="neg_mean_squared_error",
        constraints={"n_parameters": 1000},
    ).fit(X, y)
    assert s.n_function_evaluations_ == 5
    assert s.score(X, y) < 0
    assert not hasattr(reg, "model_")
    assert s.best_score_ == s.cv_results_[-1]["values"][0]
    with pytest.raises(ValueError, match="feasible"):
        clone(s).set_params(constraints={"model_size": 1}).fit(X, y)


def test_features():
    est = make_pipeline(SequenceScaler(), GruClassifier(epochs=1, device="cpu"))
    s = FeatureSearch(
        est,
        {"gruclassifier__hidden_size": [2, 3]},
        groups=[[0, 1], [2]],
        sparsity_penalty=0.01,
        min_features=2,
        **cfg,
    ).fit(X, y > 0)
    assert s.feature_mask_[0] == s.feature_mask_[1] and s.feature_mask_.sum() >= 2
    assert s.predict_proba(X).shape == (24, 2)
    np.testing.assert_array_equal(s.predict(X), s.best_estimator_.predict(X[:, :, s.feature_mask_]))
    assert np.isfinite(s.decision_function(X)).all()


def test_temporal():
    a = np.arange(60).reshape(30, 2)
    s = TemporalSearch(
        reg, {"lookback": [2, 4], "stride": [1, 2]}, **cfg, horizon=2, feature_selection=True
    ).fit(a)
    assert s.origins_[0] == 7 and s.origins_[-1] == 28
    assert s.predict(a).shape == (1, 4)
    assert np.isfinite(s.score(a, a))
    with pytest.raises(ValueError, match="Raw"):
        clone(s).fit(X)
    with pytest.raises(ValueError, match="overlap"):
        clone(s).set_params(cv=KFold(2)).fit(a)


def test_pareto():
    d = ["min", "max"]
    assert dominates([1, 2], [2, 1], d)
    rows = [dict(values=v) for v in [[2, 2], [2, 1], [1, 1], [1, 1], [3, 1]]]
    assert pareto_front(rows, d) == [rows[0], rows[2]]
    assert scalarize([2, 2], d, [1, 1], "weighted_sum") == 0
    assert scalarize([2, 2], d, [1, 1], "tchebycheff", reference=[0, 3]) == 1
    assert scalarize([2, 2], d, [1, 1], "epsilon", epsilon=[3]) > 1


@pytest.mark.parametrize("method", ["scalarization", "tchebycheff", "epsilon"])
def test_multi(method, tmp_path):
    s = MultiObjectiveSearch(
        reg,
        {"hidden_size": [2, 3]},
        objectives={"RMSE": "min", "n_parameters": "min"},
        method=method,
        reference=[0, 0],
        epsilon=[500],
        cache=True,
        **cfg,
    ).fit(X, y)
    assert s.pareto_front_ and len(s.optimization_history_) == 12
    s.export(tmp_path / "results")
    assert json.loads((tmp_path / "results").read_text())["pareto"] == s.pareto_front_
