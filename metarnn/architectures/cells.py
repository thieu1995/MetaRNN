"""Sequential custom recurrent layers. Equations and variants are in docs/architectures.md."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConvLSTM(nn.Module):
    """Shi et al. spatial gates with channel-wise peepholes shared over sites."""

    def __init__(
        self, width: int, size: int, bias: bool = True, kernel_size: int = 3, peepholes: bool = True
    ):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Use a positive odd spatial kernel")
        self.size = size
        self.gates = nn.Conv2d(
            width + size, 4 * size, kernel_size, padding=kernel_size // 2, bias=bias
        )
        self.peep = nn.Parameter(torch.zeros(3, size, 1, 1), requires_grad=peepholes)

    def forward(self, x):
        h = x.new_zeros(len(x), self.size, *x.shape[-2:])
        c = h
        pi, pf, po = self.peep.unbind()
        states = []
        for xt in x.unbind(1):
            i, f, g, o = self.gates(torch.cat((xt, h), 1)).chunk(4, 1)
            c = (f + pf * c).sigmoid() * c + (i + pi * c).sigmoid() * g.tanh()
            h = (o + po * c).sigmoid() * c.tanh()
            states.append(h)
        return torch.stack(states, 1)


class Reservoir(nn.Module):
    """Fixed leaky tanh reservoir with a spectral radius measured before leaking."""

    def __init__(
        self,
        width: int,
        size: int,
        bias: bool = True,
        spectral_radius: float = 0.9,
        sparsity: float = 0.8,
        leak: float = 1.0,
        input_scale: float = 1.0,
    ):
        super().__init__()
        if not 0 < leak <= 1 or not 0 <= sparsity < 1 or spectral_radius < 0 or input_scale <= 0:
            raise ValueError("Invalid leak, sparsity, spectral radius or input scale")
        self.leak = leak
        self.register_buffer(
            "input_weight", torch.empty(size, width).uniform_(-input_scale, input_scale)
        )
        self.register_buffer(
            "offset", torch.empty(size).uniform_(-1, 1) if bias else torch.zeros(size)
        )
        w = torch.empty(size, size).uniform_(-1, 1)
        w.masked_fill_(torch.rand_like(w) < sparsity, 0)
        if w.is_meta:
            self.register_buffer("reservoir", w)
            return
        radius = torch.linalg.eigvals(w.double()).abs().max()
        if radius < 1e-8:
            w[0, 0] = 1.0
            radius = torch.linalg.eigvals(w.double()).abs().max()
        self.register_buffer("reservoir", (w * (spectral_radius / radius)).float())

    def forward(self, x):
        h = x.new_zeros((len(x), self.reservoir.shape[0]))
        states = []
        for drive in F.linear(x, self.input_weight, self.offset).unbind(1):
            h = h.lerp((drive + F.linear(h, self.reservoir)).tanh(), self.leak)
            states.append(h)
        return torch.stack(states, 1)


class IndRNN(nn.Module):
    """Li et al. independent recurrent weights constrained to a symmetric interval."""

    def __init__(
        self, width: int, size: int, bias=True, activation="relu", limit=1.0, recurrent_dropout=0.0
    ):
        super().__init__()
        if limit <= 0 or activation not in ("relu", "tanh"):
            raise ValueError("IndRNN requires a positive limit and relu or tanh")
        self.input = nn.Linear(width, size, bias=bias)
        self.recurrent_weight = nn.Parameter(torch.empty(size).uniform_(0, limit))
        self.limit = limit
        self.activation = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.drop = nn.Dropout(recurrent_dropout)

    def forward(self, x):
        z = self.input(x)
        h = torch.zeros_like(z[:, 0])
        weight = self.recurrent_weight.clamp(-self.limit, self.limit)
        states = []
        for xt in z.unbind(1):
            h = self.activation(xt + self.drop(h) * weight)
            states.append(h)
        return torch.stack(states, 1)


class MinimalRNN(nn.Module):
    """Chen's latent input and recurrent update gate."""

    def __init__(self, width: int, size: int, bias=True, recurrent_dropout=0.0):
        super().__init__()
        self.input = nn.Linear(width, size, bias=bias)
        self.recurrent = nn.Linear(2 * size, size, bias=bias)
        self.drop = nn.Dropout(recurrent_dropout)

    def forward(self, x):
        z = self.input(x).tanh()
        h = torch.zeros_like(z[:, 0])
        states = []
        for xt in z.unbind(1):
            u = self.recurrent(torch.cat([self.drop(h), xt], -1)).sigmoid()
            h = xt.lerp(h, u)
            states.append(h)
        return torch.stack(states, 1)


class MinimalGate(nn.Module):
    """Feng et al. sequential minGRU or normalized minLSTM with linear proposals."""

    def __init__(self, width: int, size: int, bias=True, *, lstm: bool):
        super().__init__()
        self.n = 3 if lstm else 2
        self.input = nn.Linear(width, self.n * size, bias=bias)

    def forward(self, x):
        candidate, i, *forget = self.input(x).chunk(self.n, -1)
        if forget:
            # sigmoid(i) / (sigmoid(i) + sigmoid(f)) in log odds
            i = F.logsigmoid(i) - F.logsigmoid(forget[0])
        h = torch.zeros_like(candidate[:, 0])
        states = []
        for z, g in zip(candidate.unbind(1), i.sigmoid().unbind(1), strict=True):
            h = h.lerp(z, g)
            states.append(h)
        return torch.stack(states, 1)


class ExtendedLSTM(nn.Module):
    """Single-head stabilized sLSTM or mLSTM, Beck et al., equations 8–27."""

    def __init__(self, width: int, size: int, bias=True, kind="s", forget="sigmoid"):
        super().__init__()
        if kind not in ("s", "m") or forget not in ("sigmoid", "exp"):
            raise ValueError("Use kind s or m and forget sigmoid or exp")
        self.size = size
        self.kind = kind
        self.forget = forget
        self.input = nn.Linear(width, 4 * size + (2 if kind == "m" else 0), bias=bias)
        if kind == "s":
            self.recurrent = nn.Linear(size, 4 * size, bias=False)

    def forward(self, x):
        d = self.size
        h = x.new_zeros(len(x), d)
        matrix = self.kind == "m"
        c = x.new_zeros(len(x), d, d) if matrix else h
        n = h
        scale = torch.full_like(h[:, :1] if matrix else h, -torch.inf)
        states = []
        for drive in self.input(x).unbind(1):
            if matrix:
                q, k, v, o, li, lf = drive.split([d, d, d, d, 1, 1], -1)
                k = k / math.sqrt(d)
            else:
                z, o, li, lf = (drive + self.recurrent(h)).chunk(4, -1)
            lf = lf if self.forget == "exp" else F.logsigmoid(lf)
            previous = lf + scale
            scale = torch.maximum(previous, li)
            i, f = (li - scale).exp(), (previous - scale).exp()
            if matrix:
                c = f.unsqueeze(-1) * c + (i * v).unsqueeze(-1) * k.unsqueeze(1)
                n = f * n + i * k
                # Scale only the readout by exp(-max(scale, 0)). Keep memory
                # normalized even if the current absolute magnitude underflows.
                positive = scale.clamp_min(0)
                # Share the split point so the derivative is correct at scale == 0.
                factor = (scale - positive).exp()
                floor = (-positive).exp().clamp_min(torch.finfo(x.dtype).tiny)
                denom = torch.maximum((n * q).sum(-1, keepdim=True).abs() * factor, floor)
                h = o.sigmoid() * (c @ q.unsqueeze(-1)).squeeze(-1) * factor / denom
            else:
                c = f * c + i * z.tanh()
                n = f * n + i
                h = o.sigmoid() * c / n
            states.append(h)
        return torch.stack(states, 1)
