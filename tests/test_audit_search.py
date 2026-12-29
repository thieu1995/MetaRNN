"""Leakage, scope and resource accounting checks for nested validation."""

import json

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

from metarnn import ConvLstmRegressor, GruRegressor
from metarnn.forecasting import backtest, forecast, windows
from metarnn.model_selection import TemporalSearch
from metarnn.optimization import MultiObjectiveSearch, SearchSpace, scalarize
from metarnn.preprocessing import FeatureSelector, SequenceScaler

base = GruRegressor(device="cpu", epochs=1, hidden_size=2, random_state=4)
options = dict(cv=2, random_state=5, solver={"max_evaluations": 2})
raw = np.arange(60, dtype=float)


def test_purge_inner_holdout():
    pipeline = make_pipeline(SequenceScaler(), clone(base).set_params(validation_fraction=0.25))
    s = TemporalSearch(pipeline, {"lookback": [3]}, horizon=3, **options).fit(raw)
    x, y = windows(raw, 3, horizon=3)
    cut = int(0.75 * len(x))
    scaler, model = s.best_estimator_.steps
    assert scaler[1].scaler_.mean_[0] == pytest.approx(x[: cut - 2].mean())
    assert model[1].n_samples_processed_ == cut - 2
    assert model[1].history_[0]["val_loss"] >= 0
    assert y[cut - 3, -1] < y[cut, 0]
    out = backtest(pipeline, raw, initial=55, lookback=3, horizon=3)
    assert out["predicted"].shape == (3, 3, 1)


def test_actual_parameters_and_cache(tmp_path):
    x, y = windows(np.column_stack([raw, raw, raw]), 3, y=raw)
    p = make_pipeline(FeatureSelector([1]), base)
    n = clone(base).fit(x[:, :, :1], y).n_parameters_
    s = MultiObjectiveSearch(
        p,
        {"gruregressor__hidden_size": [2]},
        objectives={"MAE": "min", "n_parameters": "min"},
        constraints={"n_parameters": n},
        cache=True,
        **options,
    ).fit(x, y)
    assert s.best_score_[1] == n
    assert s.n_candidate_evaluations_ == 1 and s.n_cache_hits_ == 5
    s.export(tmp_path / "run.json")
    obj = json.loads((tmp_path / "run.json").read_text())
    assert obj["best_params"] == s.best_params_ and obj["cache_hits"] == 5


def test_horizon_comparison():
    with pytest.raises(ValueError, match="orizon"):
        TemporalSearch(base, {"horizon": [1, 3]}, **options).fit(raw)
    origins = []

    def comparable(m, x, y, h):
        # Compare only the same first lead at every origin.
        origins.append(y.reshape(len(x), h)[:, 0])
        return -np.abs(m.predict(x).reshape(len(x), h)[:, 0] - origins[-1]).mean()

    s = TemporalSearch(
        base, {"lookback": [2, 3], "horizon": [1, 3]}, horizon_scorer=comparable, **options
    ).fit(raw)
    assert s.origins_[-1] == 57 and s.origins_[0] == 3
    np.testing.assert_array_equal(origins[0], origins[2])
    assert s.predict(raw).size == s.horizon_
    assert np.isfinite(s.score(raw, raw))


def test_invalid_folds():
    class Unsafe:
        def split(self, x):
            yield np.array([-1, 0]), np.arange(10, 16)

    with pytest.raises(ValueError, match="indices"):
        TemporalSearch(base, {"lookback": [2]}, cv=Unsafe()).fit(raw)


def test_spatial_time():
    frames = np.random.default_rng(14).normal(size=(28, 2, 3, 4))
    x, y = windows(frames, 3, horizon=2)
    assert x.shape == (24, 3, 2, 3, 4) and y.shape == (24, 4, 3, 4)
    np.testing.assert_array_equal(y[0], frames[3:5].reshape(4, 3, 4))
    est = ConvLstmRegressor(hidden_size=2, epochs=1, device="cpu", spatial_output=True)
    s = TemporalSearch(
        est,
        {"lookback": [2, 3]},
        horizon=2,
        objectives={"MAE": "min", "n_parameters": "min"},
        **options,
    ).fit(frames)
    assert s.pareto_front_
    pred = forecast(s.best_estimator_, frames, s.best_params_["lookback"], 2)
    np.testing.assert_allclose(pred, s.predict(frames).reshape(2, 2, 3, 4))
    model = clone(est).fit(*windows(frames, 2))
    assert forecast(model, frames, 2, 3, strategy="recursive").shape == (3, 2, 3, 4)


def test_types_and_limits():
    assert isinstance(
        SearchSpace({"a": dict(type="integer", low=1.0, high=2.0)}).decode([0.5])["a"], int
    )
    with pytest.raises(ValueError):
        scalarize([1, 2], ["min", "min"], [1, np.inf])
    with pytest.raises(ValueError):
        windows(raw, 2, horizon=1.5)
    model = clone(base).fit(*windows(raw, 2))
    np.testing.assert_allclose(
        forecast(model, raw, 2, lags=np.array([1, 2], dtype=np.uint8)), forecast(model, raw, 2)
    )
