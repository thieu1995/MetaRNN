"""Exercise the installed metric registry, search reports and rejection paths."""

import json

import numpy as np
import pytest
import torch
from mealpy import PSO
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from torch import nn

from metarnn import EsnRegressor, GruClassifier, GruRegressor, HybridGruRegressor, MetaGruRegressor
from metarnn.architectures.cells import ExtendedLSTM
from metarnn.forecasting import forecast, walk_forward, windows
from metarnn.metrics import available_metrics, evaluate_metrics
from metarnn.optimization import MultiObjectiveSearch, ParameterCodec, solve
from metarnn.preprocessing import FeatureSelector, fit_partition
from metarnn.runtime import seeded

x = np.random.default_rng(25).normal(size=(18, 4, 2))
y = x[:, -1, 0]
cfg = dict(device="cpu", random_state=3, hidden_size=2, epochs=1)
limit = {"max_evaluations": 3}


@pytest.mark.parametrize("kind", ["classification", "multilabel", "regression"])
def test_every_metric_dispatch(kind):
    targets = np.arange(15) % 3
    prob = None
    if kind == "classification":
        pred = np.roll(targets, 1)
        prob = np.full((len(targets), 3), 0.2)
        prob[np.arange(len(targets)), pred] = 0.6
    elif kind == "multilabel":
        targets = (np.arange(45).reshape(15, 3) % 5 > 2).astype(int)
        pred = np.roll(targets, 1, axis=0)
        prob = 0.15 + 0.7 * pred
    else:
        targets = np.arange(15, dtype=float) + 1
        pred = targets + 0.25
    metrics = {
        k: {"X_shape": (15, 2)} if k in ("RSE", "ACOD", "AR2") else {}
        for k in available_metrics(kind)
    }
    result = evaluate_metrics(targets, pred, metrics, task=kind, probabilities=prob, scores=prob)
    assert result.keys() == metrics.keys() and np.isfinite(list(result.values())).all()
    if kind == "regression":
        assert result["RMSE"] == pytest.approx(0.25)
    elif kind == "multilabel":
        assert result["AS"] == pytest.approx((targets == pred).all(1).mean())
    else:
        assert result["CEL"] == pytest.approx(-np.log(0.2))


def test_probabilities_and_thresholds():
    labels = np.column_stack([y > 0, y > 0.5])
    m = GruClassifier(**cfg, threshold=[0, 1]).fit(x, labels)
    p = m.predict(x)
    assert p[:, 0].all() and not p[:, 1].any()
    assert m.evaluate(x, labels, "log_loss")["log_loss"] > 0
    with pytest.raises(ValueError):
        m.evaluate(x, labels[:, :1], "accuracy")
    with pytest.raises(ValueError):
        evaluate_metrics(
            [0, 1],
            [1, 0],
            "log_loss",
            task="classification",
            probabilities=np.array([[1.0, -0.1], [0.3, 0.4]]),
        )
    with pytest.raises(ValueError):
        GruClassifier(**cfg, threshold=[0.2]).fit(x, y > 0)
    with pytest.raises(ValueError):
        GruClassifier(**cfg, class_weight=[np.nan, 1]).fit(x, y > 0)
    with pytest.raises(ValueError):
        GruClassifier(**cfg).fit(x, np.ones(len(x)))


def test_xlstm_scale_boundary_gradient():
    m = ExtendedLSTM(1, 1, kind="m").double()
    with torch.no_grad():
        m.input.weight.zero_()
        m.input.bias.copy_(torch.tensor([1, 0.5, 1, 0, 0, 0]))
    m(torch.ones((1, 1, 1), dtype=torch.double)).sum().backward()
    assert m.input.bias.grad[-2].item() == pytest.approx(0.25)


def test_scheduler_and_callbacks():
    called = []

    def scheduler(opt):
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.02, total_steps=3)

    callbacks = [lambda est, row: True, lambda est, row: called.append(row["epoch"])]
    m = GruRegressor(**cfg, batch_size=6, scheduler=scheduler, callbacks=callbacks).fit(x, y)
    assert called == [1] and m.n_gradient_updates_ == 3
    reference = nn.Linear(1, 1)
    opt = torch.optim.Adam(reference.parameters())
    sched = scheduler(opt)
    for _ in range(3):
        opt.step()
        sched.step()
    assert m.optimizer_.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])


@pytest.mark.parametrize(
    "settings",
    [
        {"optimizer": "LBFGS", "weight_decay": 0.2},
        {"optimizer": "LBFGS", "dropout": 0.3},
        {"optimizer": "LBFGS", "training_options": {"accumulation": 2}},
        {"training_options": {"amp": True}},
        {"training_options": {"clip_norm": -1}},
        {"training_options": {"accumulation": 1.5}},
        {"epochs": 1.5},
        {"optimization_strategy": "full_weights"},
        {"loss": "ce"},
        {"optimizer": "Bogus"},
        {"training_options": {"clip_nrom": 1}},
        {"learning_rate": np.nan},
    ],
)
def test_bad_training_requests(settings):
    with pytest.raises(ValueError):
        GruRegressor(**{**cfg, **settings}).fit(x, y)


def test_invalid_shapes_and_history():
    with pytest.raises(ValueError):
        GruRegressor(**cfg, pooling="sequence").fit(x, y)
    with pytest.raises(ValueError):
        GruRegressor(**cfg).fit(x[:3], y)
    with pytest.raises(ValueError):
        EsnRegressor(**cfg, readout="ridge", loss="mae").fit(x, y)
    with pytest.raises(ValueError):
        fit_partition(GruRegressor(**cfg, validation_fraction=0.9), x, y, gap=3)
    with pytest.raises(ValueError):
        FeatureSelector([0, 0]).fit(x)
    with pytest.raises(ValueError):
        list(walk_forward(5, 3, step=0))
    with pytest.raises(ValueError):
        windows(np.arange(7), 3, lags=[0])
    with pytest.raises(ValueError):
        windows(np.arange(7), 3, horizon=7)
    with pytest.raises(ValueError):
        forecast(GruRegressor(), y[:1], 3)
    with pytest.raises(ValueError):
        forecast(GruRegressor(**cfg).fit(x, x[:, -1]), np.arange(20).reshape(-1, 2), 3, 2)


def test_multimetric_callable_export_and_epsilon(tmp_path):
    est = make_pipeline(GruRegressor(**cfg))
    search = MultiObjectiveSearch(
        est,
        {"gruregressor__hidden_size": [2, 3]},
        objectives={mean_absolute_error: "min", "n_parameters": "min"},
        method="epsilon",
        epsilon=[[50], [100]],
        cv=2,
        random_state=3,
        solver=limit,
        selection=0,
    ).fit(x, y)
    assert search.n_function_evaluations_ == 6
    assert search.best_score_[0] == min(r["values"][0] for r in search.pareto_front_)
    search.export(tmp_path / "front.json")
    obj = json.loads((tmp_path / "front.json").read_text())
    assert "mean_absolute_error" in obj["objectives"]
    assert all(r["values"][1] <= 100 for r in obj["pareto"])


def test_hpo_sign():
    est = HybridGruRegressor(
        **cfg,
        optimization_strategy="hyperparameter",
        objective="MAE",
        search_options={"search_space": {"hidden_size": [2]}, "cv": 2, "solver": limit},
    ).fit(x, y)
    expected = np.mean(
        [
            GruRegressor(**cfg).fit(x[t], y[t]).evaluate(x[v], y[v], "MAE")["MAE"]
            for t, v in KFold(2).split(x)
        ]
    )
    assert est.best_score_ == pytest.approx(-expected)


def test_quiet_complete_generations(capsys):
    m = MetaGruRegressor(
        **cfg,
        optimizer=dict(name="OriginalDE", epoch=2, pop_size=6),
        search_options={"solver": {"max_evaluations": 18}},
    ).fit(x, y)
    assert m.n_function_evaluations_ == 18
    assert [r["evaluation"] for r in m.optimization_history_ if "generation" in r] == [12, 18]
    streams = capsys.readouterr()
    assert not streams.out and "epoch/s" not in streams.err


def test_vectorization_preflight():
    with pytest.raises(ValueError):
        MetaGruRegressor(
            **cfg, objective="MAE", search_options={"vectorized": True, "solver": limit}
        ).fit(x, y)
    with pytest.raises(ValueError):
        solve(sum, [-1], [1], incumbent=[3])
    with pytest.raises(ValueError):
        solve(sum, [-1], [1], time_limit=np.nan)


def test_seeded_configuration_export(tmp_path):
    with seeded(19):
        a = MetaGruRegressor(
            **cfg, optimizer=PSO.OriginalPSO(epoch=1, pop_size=5), search_options={"solver": limit}
        ).fit(x, y)
    a.export(tmp_path / "metadata.json")
    obj = json.loads((tmp_path / "metadata.json").read_text())
    assert obj["config"]["optimizer"]["name"] == "OriginalPSO"
    assert obj["config"]["optimizer"]["pop_size"] == 5
    assert obj["evaluations"] == 3 and obj["optimization_time"] > 0
    with pytest.raises(ValueError):
        ParameterCodec(a.model_, selector=[])
    with pytest.raises(ValueError):
        ParameterCodec(a.model_, bounds=(0, 1, 2))
