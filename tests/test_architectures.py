import pytest
import torch

from metarnn.architectures import ALIASES, RecurrentNet


@pytest.mark.parametrize("name", list(ALIASES))
@pytest.mark.parametrize("n,t", [(1, 2), (3, 6)])
def test_architecture(name, n, t):
    shape = (n, t, 2, 4, 5) if name == "convlstm" else (n, t, 2)
    x = torch.randn(*shape, requires_grad=True)
    net = RecurrentNet(2, 3, name, hidden_size=4)
    out = net(x)
    assert out.shape == (n, 3) and torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad.isfinite().all() and all(
        p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
    )
    with pytest.raises(ValueError):
        net(x[:, 0])
    if name == "stackedrnn":
        assert len(net.blocks) == 2


@pytest.mark.parametrize("pool", ["last", "mean", "max", "attention", "sequence"])
def test_padding(pool):
    net = RecurrentNet(
        2,
        1,
        ["bigru", "bilstm"],
        hidden_size=[3, 4],
        pooling=pool,
        initial_state="learned",
        layer_norm=True,
        residual=True,
    )
    x = torch.randn(2, 5, 2)
    out = net(x, torch.tensor([3, 5]))
    expected = net(x[:1, :3])
    if pool == "sequence":
        assert not out[0, 3:].any()
        out = out[:, :3]
    torch.testing.assert_close(out[:1], expected)
