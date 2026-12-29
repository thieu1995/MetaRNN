"""Composable sequence encoders and task-independent output heads."""

from collections.abc import Callable
from functools import partial

import torch
from torch import nn

from .cells import ConvLSTM, ExtendedLSTM, IndRNN, MinimalGate, MinimalRNN, Reservoir

_NATIVE = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
_CUSTOM = {
    "convlstm": ConvLSTM,
    "esn": Reservoir,
    "indrnn": IndRNN,
    "minimalrnn": MinimalRNN,
    "xlstm": ExtendedLSTM,
    "mingru": partial(MinimalGate, lstm=False),
    "minlstm": partial(MinimalGate, lstm=True),
}
ALIASES = {
    "rnn": "Rnn",
    "lstm": "Lstm",
    "gru": "Gru",
    "birnn": "BiRnn",
    "bilstm": "BiLstm",
    "bigru": "BiGru",
    "stackedrnn": "StackedRnn",
    "convlstm": "ConvLstm",
    "esn": "Esn",
    "indrnn": "IndRnn",
    "minimalrnn": "MinimalRnn",
    "xlstm": "XLstm",
    "minlstm": "MinLstm",
    "mingru": "MinGru",
}


def key(name: str) -> str:
    """Normalize aliases without conflating MinimalRNN and minGRU."""
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def register_architecture(name: str, factory: Callable) -> None:
    """Register a module factory accepting input_size, hidden_size, bias and options."""
    tag = key(name)
    if not tag or tag in ALIASES or tag in _CUSTOM or not callable(factory):
        raise ValueError(f"Invalid or duplicate architecture {name}")
    _CUSTOM[tag] = factory


def _reverse(x, lengths):
    steps = torch.arange(x.shape[1], device=x.device)
    index = lengths[:, None] - 1 - steps
    return x[torch.arange(len(x), device=x.device)[:, None], torch.where(index < 0, steps, index)]


class Direction(nn.Module):
    """One causal pass. Only valid prefixes are reversed by the caller."""

    def __init__(self, cell: str, width: int, size: int, bias: bool, options: dict, learned: bool):
        super().__init__()
        self.native = cell in _NATIVE
        if self.native:
            if set(options) - ({"activation"} if cell == "rnn" else set()):
                raise ValueError(f"Unsupported {cell} layer options: {sorted(options)}")
            if cell == "rnn":
                options["nonlinearity"] = options.pop("activation", "tanh")
            self.layer = _NATIVE[cell](width, size, bias=bias, batch_first=True, **options)
        elif cell in _CUSTOM:
            self.layer = _CUSTOM[cell](width, size, bias=bias, **options)
        else:
            raise ValueError(f"Unknown recurrent architecture {cell!r}")
        if learned and not self.native:
            raise ValueError("Learned initial states require native RNN, GRU or LSTM cells")
        self.h0 = nn.Parameter(torch.zeros(1, 1, size)) if learned else None
        self.c0 = nn.Parameter(torch.zeros(1, 1, size)) if learned and cell == "lstm" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.native:
            return self.layer(x)
        state = None
        if self.h0 is not None:
            state = self.h0.expand(1, len(x), -1).contiguous()
            if self.c0 is not None:
                state = (state, self.c0.expand_as(state).contiguous())
        # Some arm64 oneDNN builds cannot create the no-grad batch-one primitive.
        if (
            x.device.type == "cpu"
            and isinstance(self.layer, nn.LSTM)
            and len(x) == 1
            and not torch.is_grad_enabled()
            and torch.backends.mkldnn.enabled
        ):
            with torch.backends.mkldnn.flags(enabled=False):
                return self.layer(x, state)[0]
        return self.layer(x, state)[0]


class Block(nn.Module):
    """Independent directions, optional residual projection, normalization and dropout."""

    def __init__(self, cell, width, size, bias, options, learned, bidir, residual, norm, dropout):
        super().__init__()
        self.directions = nn.ModuleList(
            Direction(cell, width, size, bias, options.copy(), learned)
            for _ in range(1 + int(bidir))
        )
        self.width = len(self.directions) * size
        self.spatial = cell == "convlstm"
        self.skip = None
        if residual:
            self.skip = (
                nn.Identity() if width == self.width else nn.Linear(width, self.width, bias=False)
            )
        self.norm = nn.LayerNorm(self.width) if norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths):
        z = self.directions[0](x)
        if len(self.directions) == 2:
            rev = self.directions[1](_reverse(x, lengths))
            z = torch.cat((z, _reverse(rev, lengths)), dim=2)
        if z.shape[:3] != (*x.shape[:2], self.width) or z.ndim != x.ndim:
            raise ValueError("Recurrent layer returned an incompatible sequence")
        z = z.movedim(2, -1)
        if self.skip is not None:
            z = z + self.skip(x.movedim(2, -1))
        return self.dropout(self.norm(z)).movedim(-1, 2)


class RecurrentNet(nn.Module):
    """Build a shared causal stack with optional bidirectional passes.

    Parameters
    ----------
    input_size, output_size : int
        Input features (channels) and output width.
    architecture : str or sequence of str
        A cell or ordered heterogeneous stack.
    hidden_size : int or sequence of int
        Width per direction. Lists define the depth.
    pooling : str
        Last, mean, max, attention or sequence.
    options : dict
        Cell-specific keyword arguments. Use a list of dicts for mixed stacks.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        architecture="rnn",
        *,
        hidden_size=16,
        num_layers=1,
        bidirectional=False,
        dropout=0.0,
        bias=True,
        layer_norm=False,
        residual=False,
        pooling="last",
        head_size=None,
        initial_state="zeros",
        options=None,
        dropout_position="all",
        spatial_output=False,
    ):
        super().__init__()
        if min(input_size, output_size) < 1 or (head_size is not None and head_size < 1):
            raise ValueError("Input, head and output dimensions must be positive")
        if initial_state not in ("zeros", "learned") or dropout_position not in (
            "all",
            "between",
            "head",
        ):
            raise ValueError("Invalid initial state or dropout position")
        if pooling not in ("last", "mean", "max", "attention", "sequence"):
            raise ValueError("Invalid pooling method")
        if not isinstance(num_layers, int) or num_layers < 1 or not 0 <= dropout < 1:
            raise ValueError("Positive depth and dropout in [0,1) required")
        cells = [architecture] if isinstance(architecture, str) else list(architecture)
        cells = [key(c) for c in cells]
        if not cells:
            raise ValueError("Empty architecture")
        sizes = [hidden_size] if isinstance(hidden_size, int) else list(hidden_size)
        depth = max(num_layers, len(sizes), len(cells), 2 if "stackedrnn" in cells else 1)
        if cells == ["xlstm"] and isinstance(options, dict) and "blocks" in options:
            pattern = options["blocks"]
            if (
                not isinstance(pattern, (tuple, list, str))
                or not pattern
                or not set(pattern) <= {"s", "m"}
            ):
                raise ValueError("Use an xLSTM block sequence of s and m")
            depth = max(depth, len(pattern))
        if len(sizes) == 1:
            sizes *= depth
        if len(cells) == 1:
            cells *= depth
        configs = options if isinstance(options, (list, tuple)) else [options or {}] * depth
        if len(sizes) != depth or len(cells) != depth or len(configs) != depth or min(sizes) < 1:
            raise ValueError("Specify one size, cell and option set per layer")
        self.spatial = "convlstm" in cells
        if self.spatial and set(cells) != {"convlstm"}:
            raise ValueError("ConvLSTM requires an entirely spatial stack")
        if spatial_output and not self.spatial:
            raise ValueError("Spatial output requires ConvLSTM")
        self.input_size = input_size
        self.pooling = pooling
        self.spatial_output = spatial_output
        self.washout = 0
        self.blocks = nn.ModuleList()
        width = input_size
        for j, (cell, size, config) in enumerate(zip(cells, sizes, configs, strict=True)):
            bi = bidirectional or cell in ("birnn", "bilstm", "bigru")
            cell = cell[2:] if cell in ("birnn", "bilstm", "bigru") else cell
            cell = "rnn" if cell == "stackedrnn" else cell
            opts = dict(config)
            if cell == "esn":
                washout = opts.pop("washout", 0)
                if not isinstance(washout, int) or washout < 0:
                    raise ValueError("Expected nonnegative integer washout")
                self.washout = max(self.washout, washout)
                if bi and self.washout:
                    raise ValueError("Bidirectional ESN requires zero washout")
            if cell == "xlstm" and "blocks" in opts:
                blocks = opts.pop("blocks")
                if not blocks:
                    raise ValueError("Empty xLSTM block configuration")
                opts["kind"] = blocks[j % len(blocks)]
            active = dropout_position == "all" or (dropout_position == "between" and j < depth - 1)
            block = Block(
                cell,
                width,
                size,
                bias,
                opts,
                initial_state == "learned",
                bi,
                residual,
                layer_norm,
                dropout if active else 0.0,
            )
            self.blocks.append(block)
            width = block.width
        self.attention = nn.Linear(width, 1, bias=False) if pooling == "attention" else None
        self.head_dropout = nn.Dropout(dropout if dropout_position == "head" else 0.0)
        self.head = (
            nn.Linear(width, output_size, bias=bias)
            if head_size is None
            else nn.Sequential(
                nn.Linear(width, head_size, bias=bias),
                nn.GELU(),
                nn.Linear(head_size, output_size, bias=bias),
            )
        )

    def features(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Extract features with the hidden dimension last, preserving spatial maps on request."""
        if x.ndim != (5 if self.spatial else 3) or x.shape[2] != self.input_size or x.shape[1] == 0:
            raise ValueError("Expected (N,T,C,H,W)" if self.spatial else "Expected (N,T,F)")
        if lengths is None:
            lengths = torch.full((len(x),), x.shape[1], device=x.device)
        elif (
            lengths.shape != (len(x),)
            or lengths.dtype not in (torch.long, torch.int)
            or ((lengths < 1) | (lengths > x.shape[1])).any()
        ):
            raise ValueError("Expected one integer length in [1,T] per sample")
        if self.washout and (lengths <= self.washout).any():
            raise ValueError("All series must extend beyond washout")
        for block in self.blocks:
            x = block(x, lengths)
        if self.spatial:
            x = x.movedim(2, -1) if self.spatial_output else x.mean((-2, -1))
        step = torch.arange(x.shape[1], device=x.device)
        valid = (step < lengths[:, None]) & (step >= self.washout)
        mask = valid.view(*valid.shape, *([1] * (x.ndim - 2)))
        if self.pooling == "sequence":
            return x.masked_fill(~mask, 0)
        if self.pooling == "last":
            out = x[torch.arange(len(x), device=x.device), lengths - 1]
            if len(self.blocks[-1].directions) == 2:
                out = torch.cat([out.chunk(2, -1)[0], x[:, 0].chunk(2, -1)[1]], -1)
            return out
        if self.pooling == "max":
            return x.masked_fill(~mask, -torch.inf).amax(1)
        if self.pooling == "attention":
            weight = self.attention(x).masked_fill(~mask, -torch.inf).softmax(1)
            return (x * weight).sum(1)
        return x.masked_fill(~mask, 0).sum(1) / mask.sum(1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        out = self.head(self.head_dropout(self.features(x, lengths)))
        if self.spatial_output:
            out = out.movedim(-1, 2 if self.pooling == "sequence" else 1)
        if self.pooling == "sequence":
            if lengths is None:
                lengths = torch.full((len(x),), x.shape[1], device=x.device)
            steps = torch.arange(x.shape[1], device=x.device)
            padded = (steps >= lengths[:, None]) | (steps < self.washout)
            out = out.masked_fill(padded.view(*padded.shape, *([1] * (out.ndim - 2))), 0)
        return out
