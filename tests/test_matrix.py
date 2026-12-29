"""End-to-end CPU contract across all 90 predictive estimators."""

import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError, SkipTestWarning
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator

from metarnn import ESTIMATORS, GruClassifier, GruRegressor
from metarnn.architectures import ALIASES, RecurrentNet
from metarnn.preprocessing import SequenceScaler
from metarnn.runtime import mps_supported


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_family(name):
    cls = ESTIMATORS[name]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 3, 2, 3, 4) if "Conv" in name else (12, 3, 2))
    s = cls(
        hidden_size=2,
        epochs=1,
        device="cpu",
        random_state=10,
        meta_optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 5},
        search_options={"solver": {"max_evaluations": 3}},
    )
    y = np.tile(["cat", "dog"], 6) if is_classifier(s) else np.arange(12.0)
    assert s.get_params()["epochs"] == 1
    assert clone(s).set_params(hidden_size=3).hidden_size == 3
    with pytest.raises(NotFittedError):
        s.predict(x)
    assert s.fit(x, y) is s
    out = s.predict(x)
    assert out.shape == (12,)
    if is_classifier(s):
        assert set(out) <= set(y)
        np.testing.assert_allclose(s.predict_proba(x).sum(1), 1, atol=1e-6)
    else:
        assert np.isfinite(out).all()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(s)).predict(x), out)
    np.testing.assert_array_equal(s.fit(x, y).predict(x), out)
    p = make_pipeline(SequenceScaler(), s)
    assert np.isfinite(cross_validate(p, x, y, cv=2, error_score="raise")["test_score"]).all()


@pytest.mark.accelerator
@pytest.mark.parametrize("name", ALIASES)
@pytest.mark.parametrize(
    "device",
    [
        d
        for d, ok in [
            ("mps", mps_supported()),
            ("cuda", torch.cuda.is_available()),
        ]
        if ok
    ],
)
def test_accelerator(device, name):
    x = torch.randn((3, 4, 2, 3, 4) if name == "convlstm" else (3, 4, 2)).to(device)
    net = RecurrentNet(2, 1, name, hidden_size=4).to(device)
    y = net(x)
    y.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())
    assert y.isfinite().all()
    m = GruRegressor(architecture=name, hidden_size=4, epochs=1, device=device, random_state=7)
    assert np.isfinite(m.fit(x, [1, 2, 3]).predict(x)).all()


@pytest.mark.parametrize("cls", [GruRegressor, GruClassifier])
def test_sklearn_contract(cls):
    with pytest.warns(SkipTestWarning, match="Can.t test estimator"):
        check_estimator(cls(epochs=1, device="cpu"))


@pytest.mark.accelerator
@pytest.mark.parametrize("name", ALIASES.values())
@pytest.mark.parametrize("prefix", ["Meta", "Hybrid"])
@pytest.mark.parametrize(
    "device",
    [
        d
        for d, ok in [
            ("mps", mps_supported()),
            ("cuda", torch.cuda.is_available()),
        ]
        if ok
    ],
)
def test_accelerator_search(device, name, prefix):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(6, 3, 1, 3, 3) if name == "ConvLstm" else (6, 3, 1))
    estimator = ESTIMATORS[prefix + name + "Regressor"](
        epochs=1,
        hidden_size=3,
        device=device,
        random_state=17,
        search_options={"solver": {"max_evaluations": 3}},
    )
    estimator.fit(x, np.arange(len(x)))
    assert estimator.n_function_evaluations_ == 3
    assert np.isfinite(estimator.predict(x)).all()
