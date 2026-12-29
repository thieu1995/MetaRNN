import math

import pytest
import torch

from metarnn.architectures import RecurrentNet
from metarnn.architectures.cells import (
    ConvLSTM,
    ExtendedLSTM,
    IndRNN,
    MinimalGate,
    MinimalRNN,
    Reservoir,
)


@pytest.mark.parametrize(
    "layer,expected",
    [
        (MinimalGate(1, 1, lstm=False), 0.75),
        (MinimalGate(1, 1, lstm=True), 0.75),
        (IndRNN(1, 1), 1.5),
        (MinimalRNN(1, 1), 0.75 * math.tanh(1)),
        (ExtendedLSTM(1, 1), 0.5 * math.tanh(1)),
        (ConvLSTM(1, 1, kernel_size=1), 0.5 * math.tanh(0.75 * math.tanh(1))),
    ],
)
def test_two_steps(layer, expected):
    with torch.no_grad():
        for param in layer.parameters():
            param.zero_()
        if isinstance(layer, ConvLSTM):
            layer.gates.weight[2, 0] = 1
            x = torch.ones(1, 2, 1, 1, 1)
        else:
            layer.input.weight[0] = 1
            if isinstance(layer, IndRNN):
                layer.recurrent_weight.fill_(0.5)
            x = torch.ones(1, 2, 1)
        assert layer(x)[:, 1].item() == pytest.approx(expected)


@pytest.mark.parametrize("kind", ["s", "m"])
def test_extended_reference(kind):
    cell = ExtendedLSTM(2, 3, kind=kind).double()
    x = torch.randn(1, 5, 2, dtype=torch.double, requires_grad=True)
    h = torch.zeros(3, dtype=x.dtype)
    n = c = h
    for xt, actual in zip(x[0], cell(x)[0], strict=True):
        drive = cell.input(xt)
        if kind == "m":
            q, k, v, o, i, f = drive.split([3, 3, 3, 3, 1, 1])
            k = k / math.sqrt(3)
            c = f.sigmoid() * c + i.exp() * torch.outer(v, k)
            n = f.sigmoid() * n + i.exp() * k
            h = o.sigmoid() * (c @ q) / (n @ q).abs().clamp_min(1)
        else:
            z, o, i, f = (drive + cell.recurrent(h)).chunk(4)
            c = f.sigmoid() * c + i.exp() * z.tanh()
            n = f.sigmoid() * n + i.exp()
            h = o.sigmoid() * c / n
        torch.testing.assert_close(h, actual)
    assert torch.autograd.gradcheck(cell, (x,))
    assert cell(100 * x).isfinite().all()


def test_reservoir():
    r = Reservoir(1, 4, spectral_radius=0.66, leak=0.5)
    assert torch.linalg.eigvals(r.reservoir).abs().max().item() == pytest.approx(0.66, abs=1e-5)
    assert not list(r.parameters())
    torch.testing.assert_close(r(torch.zeros(1, 1, 1))[0, 0], 0.5 * r.offset.tanh())
    with pytest.raises(ValueError, match="washout"):
        RecurrentNet(1, 1, "esn", options={"washout": 3})(torch.ones(1, 3, 1))


def test_spatial_maps():
    net = RecurrentNet(
        2,
        1,
        "convlstm",
        hidden_size=3,
        num_layers=2,
        spatial_output=True,
        residual=True,
        pooling="sequence",
    )
    assert net(torch.randn(2, 5, 2, 3, 4)).shape == (2, 5, 1, 3, 4)
