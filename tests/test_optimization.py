import numpy as np
import pytest
import torch
from mealpy import DE, PSO

from metarnn import HybridLstmRegressor, MetaGruRegressor, MetaMinGruRegressor
from metarnn.optimization.adapter import solve
from metarnn.optimization.space import SearchSpace

solver = {"name": "OriginalPSO", "epoch": 1, "pop_size": 5}
X = np.random.default_rng(1).normal(size=(10, 3, 2))
y = X[:, -1, 0]
kw = dict(hidden_size=2, epochs=1, device="cpu", random_state=3)


@pytest.mark.parametrize(
    "spec",
    [
        solver,
        DE.OriginalDE(epoch=1, pop_size=6),
        lambda: PSO.OriginalPSO(epoch=1, pop_size=5),
        "OriginalPSO",
    ],
)
def test_solve(spec):
    out = solve(
        lambda v: -np.sum(v * v),
        [-1] * 3,
        [1] * 3,
        optimizer=spec,
        direction="max",
        max_evaluations=7,
        seed=1,
    )
    assert out.evaluations == 7 and out.fitness == max(r["fitness"] for r in out.history)
    assert out.fitness == pytest.approx(-sum(out.solution**2))
    if isinstance(spec, DE.OriginalDE):
        assert spec.problem is None


def test_space():
    s = SearchSpace(
        {
            "a": {"type": "binary"},
            "b": {"type": "integer", "low": 1, "high": 4, "when": {"a": True}},
            "c": {"type": "float", "low": 0.01, "high": 1, "log": True},
        }
    )
    assert s.decode([0.1, 1, 0.5]) == {"a": False, "c": pytest.approx(0.1)}
    assert s.decode([1, 1, 1])["b"] == 4
    with pytest.raises(ValueError):
        SearchSpace({"q": []})
    for key, err in [("memory_limit", MemoryError), ("max_dimensions", ValueError)]:
        with pytest.raises(err):
            solve(sum, [-1, -1], [1, 1], **{key: 1})


@pytest.mark.parametrize("method", ["partial_weights", "full_weights"])
def test_weights(method):
    model = MetaGruRegressor(
        **kw, optimizer=solver, optimization_strategy=method, objective="MSE"
    ).fit(X, y)
    assert model.n_gradient_updates_ == 0
    assert model.best_fitness_ == pytest.approx(model.evaluate(X, y, ["MSE"])["MSE"])
    if method == "partial_weights":
        from metarnn.architectures import RecurrentNet

        with torch.random.fork_rng():
            torch.manual_seed(3)
            base = RecurrentNet(2, 1, "gru", hidden_size=2)
        for a, b in zip(model.model_.blocks.parameters(), base.blocks.parameters(), strict=True):
            assert torch.equal(a, b)
    else:
        assert model.best_solution_.size == model.n_parameters_


@pytest.mark.parametrize(
    "schedule",
    ["initialization", "local_refinement", "refinement", "head", "alternating", "blockwise"],
)
def test_hybrid(schedule):
    m = HybridLstmRegressor(**kw, optimization_strategy=schedule, meta_optimizer=solver).fit(X, y)
    assert m.n_gradient_updates_ and m.n_function_evaluations_ >= 5
    assert len(m.history_) == (4 if schedule in ("alternating", "blockwise") else 2)


def test_vectorized():
    a = MetaMinGruRegressor(
        **kw, optimizer=DE.OriginalDE(epoch=1, pop_size=6), search_options={"vectorized": True}
    ).fit(X, y)
    b = MetaMinGruRegressor(
        **kw,
        optimizer=DE.OriginalDE(epoch=1, pop_size=6),
        search_options={"solver": {"mode": "swarm"}},
    ).fit(X, y)
    np.testing.assert_allclose(
        [r["fitness"] for r in a.optimization_history_],
        [r["fitness"] for r in b.optimization_history_],
        rtol=1e-5,
    )
