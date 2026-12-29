"""Exercise model extensions, scientific invariants and guardrails."""

import numpy as np
import pytest
from torch import nn

from metarnn import (
    ConvLstmRegressor,
    EsnClassifier,
    HybridGruRegressor,
    MetaEsnClassifier,
    MetaLstmRegressor,
    RecurrentRegressor,
    load_model,
    register_architecture,
)
from metarnn.architectures import RecurrentNet
from metarnn.metrics import evaluate_metrics
from metarnn.optimization import ParameterCodec, solve
from metarnn.runtime import device_for

X = np.random.default_rng(1).normal(size=(16, 3, 2))
y = X[:, -1, 0]
cfg = dict(epochs=2, hidden_size=3, device="cpu", random_state=13)
opt = {"name": "OriginalPSO", "epoch": 1, "pop_size": 5}


def test_hpo(tmp_path):
    m = HybridGruRegressor(
        **cfg,
        optimization_strategy="hyperparameter",
        meta_optimizer=opt,
        search_options={
            "search_space": {"hidden_size": [4, 5]},
            "cv": 2,
            "solver": {"max_evaluations": 3},
        },
    ).fit(X, y)
    assert m.best_params_["hidden_size"] in (4, 5)
    assert m.n_function_evaluations_ == 3 and m.n_gradient_updates_ == 14
    m.save(tmp_path / "artifact")
    np.testing.assert_array_equal(m.predict(X), load_model(tmp_path / "artifact").predict(X))


@pytest.mark.parametrize("mode", ["normal", "subspace"])
def test_initialization(mode):
    m = HybridGruRegressor(
        **cfg,
        optimization_strategy="initialization",
        selector="gate:z",
        meta_optimizer=opt,
        search_options={
            "parameterization": mode,
            "fitness_samples": 5,
            "fitness_batch_size": 2,
            "local_epochs": 1,
            "rank": 4,
            "solver": {"max_evaluations": 2},
        },
    ).fit(X, y)
    assert m.best_solution_.size == (2 if mode == "normal" else 4)
    assert m.n_gradient_updates_ == 4


def test_masks_and_isolation():
    net = RecurrentNet(2, 1, "lstm", hidden_size=3)
    codec = ParameterCodec(net, {"head.weight": [[True, False, True]]})
    before = net.head.weight.clone()
    codec.assign([0.0, -1.0])
    assert net.head.weight[0, 1] == before[0, 1]
    assert ParameterCodec(net, ["bias", "input_weights"]).size > 3
    assert ParameterCodec(net, lambda n, p: n == "head.bias").size == 1
    with pytest.raises(ValueError):
        ParameterCodec(net, "absent")
    with pytest.raises(ValueError):
        ParameterCodec(net, {"head.bias": [True, False]})
    with pytest.raises(ValueError):
        codec.assign([np.inf, 0])
    with pytest.raises(ValueError):
        MetaLstmRegressor(**cfg, selector="head").fit(X, y)


def test_classification_and_ridge():
    for label in (y > 0, np.arange(16) % 3):
        est = EsnClassifier(**cfg, readout="ridge").fit(X, label)
        assert est.predict(X).shape == label.shape
    est = MetaEsnClassifier(**cfg, optimizer=opt, objective="accuracy").fit(X, y > 0)
    assert est.best_fitness_ == pytest.approx(est.score(X, y > 0))


def test_extension_and_callback():
    class Custom(nn.Module):
        def __init__(self, width, size, bias):
            super().__init__()
            self.layer = nn.GRU(width, size, bias=bias, batch_first=True)

        def forward(self, x):
            return self.layer(x)[0]

    register_architecture("testing-cell", Custom)
    with pytest.raises(ValueError):
        register_architecture("gru", Custom)
    m = RecurrentRegressor(
        **cfg,
        architecture={"name": "testing-cell", "head_size": 5},
        callbacks=[lambda est, row: True],
        loss=nn.L1Loss(),
        training_options={"clip_value": 1.0},
    ).fit(X, y, validation_data=(X, y))
    assert len(m.history_) == 1
    assert m.evaluate(X, y, [lambda a, b: np.mean(abs(a - b))])["<lambda>"] > 0


def test_spatial_predictions():
    x = X.reshape(16, 3, 2, 1, 1)
    m = ConvLstmRegressor(**cfg, spatial_output=True).fit(x, x[:, -1])
    assert m.predict(x).shape == (16, 2, 1, 1)
    assert np.isfinite(m.evaluate(x, x[:, -1], ["MAE"])["MAE"])


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("esn", {"leak": 0}),
        ("xlstm", {"kind": "bad"}),
        ("indrnn", {"activation": "sigmoid"}),
        ("convlstm", {"kernel_size": 2}),
    ],
)
def test_bad_arch(name, kwargs):
    with pytest.raises(ValueError):
        RecurrentNet(2, 1, name, options=kwargs)


def test_safety():
    with pytest.raises(ValueError):
        device_for("meta")
    with pytest.raises(ValueError):
        solve(sum, [0], [1], mode="thread")
    with pytest.raises(ValueError):
        solve(sum, [1], [0])
    with pytest.raises(TimeoutError):
        solve(sum, [0], [1], time_limit=0)
    with pytest.raises(ValueError):
        solve(sum, [0], [1], optimizer="bogus")
    with pytest.raises(ValueError):
        solve(lambda x: np.inf, [0], [1])
    with pytest.raises(ValueError):
        evaluate_metrics(y, y, ["wrong"])
    with pytest.raises(ValueError):
        evaluate_metrics(y, y[:-1], "MAE")
    with pytest.raises(ValueError):
        evaluate_metrics([1, 0], [1, 0], "AUC", task="classification")
    with pytest.raises(ValueError):
        RecurrentRegressor(**cfg, validation_fraction=0.1).fit(X, y, validation_data=(X, y))
