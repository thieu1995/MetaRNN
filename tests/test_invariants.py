"""Numerical and budget edge cases across training strategies."""

import numpy as np
import pytest
import torch

from metarnn import EsnRegressor, MetaGruRegressor, RecurrentRegressor
from metarnn.model_selection import MetaheuristicSearchCV, TemporalSearch
from metarnn.optimization import SearchSpace, scalarize, solve
from metarnn.optimization.pareto import select_solution

x = np.random.default_rng(7).normal(size=(10, 6, 2)).astype("float32")
y = x[:, :, 0]
kw = dict(epochs=1, device="cpu", random_state=4, hidden_size=3)


def test_masked_accumulation():
    mask = np.arange(6) < np.arange(1, 11)[:, None]
    cfg = dict(pooling="sequence", learning_rate=0.02, optimizer="SGD", **kw)
    a = RecurrentRegressor(**cfg).fit(x, y, lengths=mask)
    b = RecurrentRegressor(**cfg, batch_size=2, training_options={"accumulation": 5}).fit(
        x, y, lengths=mask
    )
    np.testing.assert_allclose(a.predict(x, lengths=mask), b.predict(x, lengths=mask), atol=1e-6)
    mask[3, 1] = False
    with pytest.raises(ValueError, match="right"):
        a.predict(x, lengths=mask)


def test_sequence_washout():
    a = EsnRegressor(
        **kw, pooling="sequence", readout="ridge", architecture_options={"washout": 2}
    ).fit(x, y)
    pred = a.predict(x)
    assert not pred[:, :2].any()
    assert a.evaluate(x, y, ["MAE"])["MAE"] == pytest.approx(np.abs(y[:, 2:] - pred[:, 2:]).mean())
    assert np.isfinite(a.score(x, y, sample_weight=np.ones(10)))


def test_selector_cost():
    a = MetaGruRegressor(
        **kw,
        optimization_strategy="subspace",
        search_options={
            "parameterization": "subspace",
            "rank": 2,
            "regularizer": lambda v: 0.01 * np.linalg.norm(v),
            "solver": {"cache": True, "max_evaluations": 3},
        },
    )
    assert a.fit(x, y[:, 0]).best_solution_.size == 2
    assert a.n_function_evaluations_ == 3
    with pytest.raises(ValueError, match="dimensions"):
        MetaGruRegressor(**kw, search_options={"solver": {"max_dimensions": 2}}).fit(x, y[:, 0])
    with pytest.raises(ValueError):
        MetaGruRegressor(**kw, search_options={"solver": {"max_evaluations": 0}}).fit(x, y[:, 0])


def test_constraints():
    a = MetaheuristicSearchCV(
        RecurrentRegressor(**kw),
        {"hidden_size": [0, 2, 3]},
        constraints={"inference_latency": 20},
        solver={"max_evaluations": 5},
        cv=2,
        random_state=5,
    ).fit(x, y[:, -1])
    assert a.best_params_["hidden_size"] > 0
    ts = TemporalSearch(
        RecurrentRegressor(**kw),
        {"lags": [[1, 2], [1, 4]]},
        cv=2,
        solver={"max_evaluations": 2},
        random_state=1,
    )
    ts.fit(x.reshape(-1, 2))
    assert ts.origins_[0] == 4
    assert ts.predict(x[0]).shape == (1, 2)


def test_decoding():
    for spec in [
        {"type": "invalid"},
        {"type": "float", "low": 0, "high": 1, "log": True},
        {"type": "integer", "low": 0.5, "high": 3},
        {"type": "binary", "when": {"foo": True}},
    ]:
        with pytest.raises(ValueError):
            SearchSpace({"a": spec})
    s = SearchSpace({"a": {"type": "integer", "low": 1, "high": 4, "log": True}})
    assert s.decode([0.5])["a"] == 2
    with pytest.raises(ValueError):
        s.decode([2.0])
    with pytest.raises(TypeError):
        solve(sum, [0], [1], optimizer=lambda: 42)


def test_archive_cases():
    r = [{"values": [1, 2]}, {"values": [2, 1]}]
    d = ["min", "min"]
    assert select_solution(r, d, 1) == r[-1]
    assert select_solution(r, d, lambda records: records[0]) == r[0]
    for method in ["tchebycheff", "epsilon", "unknown"]:
        with pytest.raises(ValueError):
            scalarize([1, 2], d, [1, 1], method)
    with pytest.raises(ValueError):
        scalarize([1, 2], d, [1, 1], scales=[0, 1])


def test_block_list_and_stopping():
    est = RecurrentRegressor(
        architecture="xlstm",
        architecture_options={"blocks": ["s", "m"]},
        hidden_size=[3, 4],
        device="cpu",
        epochs=5,
        random_state=1,
        patience=1,
        validation_fraction=0.3,
        training_options={"min_delta": 1e8},
        scheduler={"name": "ReduceLROnPlateau"},
    ).fit(x, y[:, -1])
    assert len(est.history_) == 2
    assert est.model_.blocks[-1].directions[0].layer.kind == "m"
    assert torch.isfinite(next(est.model_.parameters())).all()
