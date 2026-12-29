import numpy as np
import pytest
import torch
from permetrics import RegressionMetric

from metarnn.metrics import available_metrics, direction, evaluate_metrics
from metarnn.optimization.parameters import ParameterCodec
from metarnn.runtime import device_for, seeded, sequences


def test_codec():
    net = torch.nn.LSTM(2, 3)
    c = ParameterCodec(net, "gate:f", {"bias*": (-2, 0)})
    before = c.flatten()
    assert c.size == 21 and c.lower.min() == -2
    c.assign(before + 1)
    np.testing.assert_allclose(c.flatten(), before + 1, atol=1e-6)
    with pytest.raises(ValueError):
        c.assign(before[:-1])


def test_runtime():
    for _ in range(2):
        state = torch.get_rng_state()
        with seeded(12, True):
            value = torch.rand(1)
        assert torch.equal(torch.get_rng_state(), state)
        assert value.item() == pytest.approx(0.46568745)
    with pytest.raises(ValueError):
        sequences(np.ones((2, 4)), device_for("cpu"))


def test_metrics():
    y = np.arange(6.0).reshape(3, 2)
    p = y + np.array([1.0, 2.0])
    assert evaluate_metrics(y, p, ["RMSE"])["RMSE"] == np.mean(RegressionMetric(y, p).RMSE())
    assert direction("roc_auc", "classification") == "max"
    assert "NSE" in available_metrics()
    with pytest.raises(ValueError):
        direction("MBE", "regression")
    with pytest.raises(ValueError):
        evaluate_metrics(y, p, [lambda y, p: np.nan])
    out = evaluate_metrics(
        [0, 1, 1],
        [0, 1, 0],
        ["F1", "accuracy", "log_loss"],
        task="classification",
        probabilities=np.array([[0.8, 0.2], [0.1, 0.9], [0.6, 0.4]]),
    )
    assert out["F1"] == pytest.approx(2 / 3)
    assert out["log_loss"] == pytest.approx(-np.log([0.8, 0.9, 0.4]).mean())
