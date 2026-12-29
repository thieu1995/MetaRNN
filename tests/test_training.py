import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_validate,
)
from sklearn.pipeline import make_pipeline

from metarnn import EsnRegressor, GruClassifier, LstmRegressor, RecurrentRegressor, load_model

X = np.random.default_rng(32).normal(size=(24, 4, 2)).astype("float32")
y = X[:, -1, 0]
cfg = dict(epochs=2, hidden_size=3, random_state=7, device="cpu")


def test_regressor(tmp_path):
    model = LstmRegressor(
        **cfg,
        validation_fraction=0.25,
        scheduler={"name": "StepLR", "step_size": 1},
        checkpoint=tmp_path / "state",
        training_options=dict(metrics=["MAE"], clip_norm=1.0, accumulation=2),
        batch_size=4,
    )
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(X, y)
    assert model.history_[1]["learning_rate"] < 0.001 and "val_MAE" in model.history_[0]
    assert (tmp_path / "state").exists() and model.n_gradient_updates_ == 6
    out = model.predict(X)
    assert out.shape == y.shape
    np.testing.assert_array_equal(out, model.fit(X, y).predict(X))
    model.save(tmp_path / "net")
    model.export(tmp_path / "manifest")
    np.testing.assert_array_equal(out, load_model(tmp_path / "net").predict(X))
    assert np.isfinite(model.score(X, y))
    model.set_params(warm_start=True).fit(X, y)
    assert not np.array_equal(model.predict(X), out)


@pytest.mark.parametrize("loss", ["bce", "focal", "cross_entropy"])
def test_classifier(loss):
    labels = np.where(y > 0, "up", "down")
    m = GruClassifier(**cfg, loss=loss, class_weight={"up": 2, "down": 1})
    assert is_classifier(clone(m))
    m.fit(X, labels)
    assert m.decision_function(X).shape == (24,)
    assert set(m.predict(X)) <= set(labels)
    np.testing.assert_allclose(m.predict_proba(X).sum(1), 1, atol=1e-6)
    assert 0 <= m.score(X, labels) <= 1
    assert np.isfinite(m.evaluate(X, labels, ["F1", "log_loss", "ROC-AUC"])["log_loss"])


def test_multi():
    m = GruClassifier(**cfg)
    m.fit(X, np.arange(len(y)) % 3)
    assert m.predict_proba(X).shape == (24, 3)
    assert 0 <= m.evaluate(X, np.arange(len(y)) % 3, ["F1"])["F1"] <= 1
    labels = np.stack([y > 0, y > 1], 1).astype(int)
    m.fit(X, labels)
    assert m.predict(X).shape == labels.shape
    assert m.evaluate(X, labels, ["BCE"])["BCE"] > 0
    reg = LstmRegressor(**cfg, pooling="sequence").fit(X, X, lengths=[3] * 24)
    assert reg.predict(X).shape == X.shape
    assert np.isfinite(reg.score(X, X, lengths=[3] * 24))


def test_sklearn():
    p = make_pipeline(LstmRegressor(**cfg))
    assert len(cross_validate(p, X, y, cv=TimeSeriesSplit(2))["test_score"]) == 2
    for search, kw in [(GridSearchCV, {}), (RandomizedSearchCV, {"n_iter": 1})]:
        s = search(p, {"lstmregressor__hidden_size": [2, 3]}, cv=2, **kw).fit(X, y)
        assert s.predict(X).shape == y.shape


@pytest.mark.parametrize(
    "opt",
    [
        "Adam",
        "AdamW",
        "SGD",
        "RMSprop",
        "Adagrad",
        "Adadelta",
        "Adamax",
        "NAdam",
        "RAdam",
        "ASGD",
        "LBFGS",
    ],
)
def test_gradient_optimizer(opt):
    m = RecurrentRegressor(**cfg, optimizer=opt).fit(X, y)
    assert np.isfinite(m.predict(X)).all()


def test_learns():
    m = RecurrentRegressor(epochs=40, learning_rate=0.05, device="cpu", random_state=2).fit(X, y)
    assert m.history_[-1]["loss"] < m.history_[0]["loss"] / 2
    m = EsnRegressor(**cfg, readout="ridge").fit(X, y)
    assert m.n_gradient_updates_ == 0 and m.score(X, y) > 0


def test_lstm_single_window():
    x = np.ones((8, 12, 3), dtype="float32")
    m = LstmRegressor(epochs=1, device="cpu", hidden_size=4).fit(x, np.arange(8))
    enabled = torch.backends.mkldnn.enabled
    np.testing.assert_allclose(m.predict(x[:1]), m.predict(x)[:1], atol=1e-6)
    assert torch.backends.mkldnn.enabled == enabled
