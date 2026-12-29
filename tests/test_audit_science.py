"""Equation, numerical stability, masking and metric audit cases."""

import math

import numpy as np
import pytest
import torch
from sklearn.metrics import cohen_kappa_score, f1_score, matthews_corrcoef

from metarnn import GruRegressor
from metarnn.architectures import RecurrentNet
from metarnn.architectures.cells import ConvLSTM, ExtendedLSTM, MinimalGate
from metarnn.metrics import evaluate_metrics
from metarnn.optimization.parameters import ParameterCodec
from metarnn.preprocessing import SequenceScaler


def test_log_memory_can_recover_from_tiny_input():
    # exp(-150) then exp(+150) must retain a unit contribution.
    cell = ExtendedLSTM(2, 1, kind="m", forget="exp")
    with torch.no_grad():
        cell.input.weight.zero_()
        cell.input.bias.copy_(torch.tensor([1, 1, 0, 0, -150, 0]))
        cell.input.weight[2, 0] = 1
        cell.input.weight[-1, 1] = 1
    x = torch.tensor([[[1.0, 0.0], [0.0, 150.0]]], requires_grad=True)
    h = cell(x)
    assert h[0, -1, 0].item() == pytest.approx(0.5)
    h.sum().backward()
    assert x.grad.isfinite().all()
    assert x.grad[0, 0, 0].item() == pytest.approx(0.5)


def test_minlstm_distinct_gates():
    cell = MinimalGate(1, 1, lstm=True).double()
    with torch.no_grad():
        cell.input.weight.zero_()
        cell.input.bias.copy_(torch.tensor([1.0, math.log(3), -math.log(3)], dtype=torch.double))
    out = cell(torch.ones(1, 2, 1, dtype=torch.double))
    torch.testing.assert_close(out.flatten(), torch.tensor([0.75, 0.9375], dtype=torch.double))


def test_peepholes_use_correct_memory_steps():
    cell = ConvLSTM(1, 1, kernel_size=1)
    with torch.no_grad():
        cell.gates.weight.zero_()
        cell.gates.bias.copy_(torch.tensor([0, 0, math.atanh(0.5), 0]))
        cell.peep[:, 0, 0, 0] = torch.tensor([-2.0, 1.0, 3.0])
    c = torch.tensor(0.25)
    c = c.sigmoid() * c + (-2 * c).sigmoid() * 0.5
    h = (3 * c).sigmoid() * c.tanh()
    torch.testing.assert_close(cell(torch.ones(1, 2, 1, 1, 1)).flatten()[1], h)


def test_xlstm_depth_and_bad_options():
    net = RecurrentNet(2, 1, "xlstm", options={"blocks": ["s", "m"]})
    assert [b.directions[0].layer.kind for b in net.blocks] == ["s", "m"]
    with pytest.raises(ValueError):
        RecurrentNet(2, 1, "gru", options={"num_layers": 3})
    with pytest.raises(ValueError):
        net(torch.ones(2, 4, 2), torch.tensor([3, 0]))


@pytest.mark.parametrize(
    "architecture,options,gate,size",
    [
        ("convlstm", {"kernel_size": 1}, "o", 12),
        ("xlstm", {"kind": "m"}, "i", 3),
        ("xlstm", {"kind": "s"}, "f", 10),
        ("minimalrnn", {}, "u", 10),
        ("mingru", {}, "z", 6),
        ("minlstm", {}, "f", 6),
    ],
)
def test_gate_selection(architecture, options, gate, size):
    net = RecurrentNet(2, 1, architecture, hidden_size=2, options=options)
    codec = ParameterCodec(net, "gate:" + gate)
    assert codec.size == size
    before = torch.cat([p.flatten() for p in net.parameters()])
    codec.assign(codec.flatten() + 2)
    after = torch.cat([p.flatten() for p in net.parameters()])
    assert int((before != after).sum()) == size


def test_invalid_padding_never_enters_fit():
    x = np.arange(12.0).reshape(3, 4, 1)
    mask = np.arange(4) < np.array([[1], [3], [4]])
    x[~mask] = np.nan
    a = SequenceScaler().fit_transform(x, lengths=mask)
    np.testing.assert_allclose(a[mask].mean(), 0, atol=1e-12)
    with pytest.raises(ValueError):
        SequenceScaler().fit(x, lengths=[1.0, 2.0, 3.5])
    est = GruRegressor(pooling="sequence", epochs=2, device="cpu", random_state=2)
    est.fit(a, a, lengths=mask)
    pred = est.predict(a, lengths=mask)
    assert np.isfinite(pred).all() and not pred[~mask].any()
    assert np.isfinite(est.score(a, a, lengths=mask))


def test_in_sample_scale_uses_train_history():
    y = np.array([10.0, 11.0, 17.0])
    train = np.arange(0, 20, 2.0)
    out = evaluate_metrics(y, y + 2, {"MASE": {"y_train": train, "m": 2}})
    assert out["MASE"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        evaluate_metrics(y, y + 2, {"MASE": {"y_train": np.ones(5)}})


def test_multiclass_global_metrics():
    y = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    p = np.array([0, 0, 1, 1, 1, 0, 2, 1])
    out = evaluate_metrics(y, p, ["MCC", "cohens_kappa"], task="classification")
    assert out["MCC"] == pytest.approx(matthews_corrcoef(y, p))
    assert out["cohens_kappa"] == pytest.approx(cohen_kappa_score(y, p))
    y, p = [1, 2, 1, 2], [1, 1, 0, 1]
    assert evaluate_metrics(y, p, "F1", task="classification")["F1"] == pytest.approx(
        f1_score(y, p, average="macro")
    )
