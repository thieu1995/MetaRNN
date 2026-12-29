"""Subset selection and reversible parameter vectorization."""

from fnmatch import fnmatch

import numpy as np
import torch
from torch import nn

from ..architectures.cells import ConvLSTM, ExtendedLSTM, MinimalGate, MinimalRNN


class ParameterCodec:
    """Map trainable tensors to a bounded vector without touching buffers.

    Parameters
    ----------
    selector : str, sequence, callable or dict
        Name prefix, shell pattern, role, gate, predicate or name-to-mask mapping.
    bounds : pair or dict
        Global interval or pattern-to-interval mapping with optional '*' default.
    """

    def __init__(self, model: nn.Module, selector=None, bounds=(-1.0, 1.0)):
        self.entries = []
        self.shapes = {}
        limits = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            mask = self._select(model, name, p, selector)
            mask = torch.as_tensor(mask, device=p.device, dtype=torch.bool)
            if mask.ndim == 0:
                mask = mask.expand_as(p)
            if mask.shape != p.shape:
                raise ValueError(f"Wrong mask shape for {name}")
            if not mask.any():
                continue
            idx = mask.flatten().nonzero().flatten()
            self.entries.append((name, p, idx))
            self.shapes[name] = tuple(p.shape)
            limit = bounds
            if isinstance(bounds, dict):
                limit = next(
                    (v for k, v in bounds.items() if k != "*" and fnmatch(name, k)),
                    bounds.get("*", (-1, 1)),
                )
            if np.shape(limit) != (2,):
                raise ValueError("Bounds must be a single pair per tensor")
            limits.append(np.tile(limit, (len(idx), 1)))
        if not self.entries:
            raise ValueError("Parameter selector matched no trainable weights")
        ranges = np.concatenate(limits).astype(float)
        if (
            ranges.shape[1] != 2
            or not np.isfinite(ranges).all()
            or np.any(ranges[:, 0] >= ranges[:, 1])
        ):
            raise ValueError("Each lower bound must be finite and below its upper bound")
        self.lower, self.upper = ranges.T
        self.size = len(self.lower)

    @staticmethod
    def _select(model, name, p, selector):
        if selector is None:
            return True
        if callable(selector):
            return selector(name, p)
        if isinstance(selector, dict):
            return selector.get(name, False)
        if not isinstance(selector, str):
            if not len(selector):
                raise ValueError("Empty parameter selection")
            masks = [
                torch.as_tensor(
                    ParameterCodec._select(model, name, p, s), device=p.device
                ).expand_as(p)
                for s in selector
            ]
            return torch.stack(masks).any(0)
        owner_path, _, param = name.rpartition(".")
        layer = model.get_submodule(owner_path)
        parent_path, _, field = owner_path.rpartition(".")
        parent = model.get_submodule(parent_path)
        if selector.startswith("gate:"):
            gate = selector[5:]
            gates = ""
            widths = None
            if isinstance(layer, nn.LSTM):
                gates = "ifgo"
            elif isinstance(layer, nn.GRU):
                gates = "rzn"
            elif isinstance(layer, ConvLSTM) and param == "peep":
                gates = "ifo"
            elif isinstance(parent, ConvLSTM) and field == "gates":
                gates = "ifgo"
            elif isinstance(parent, MinimalRNN) and field == "recurrent":
                gates = "u"
            elif isinstance(parent, MinimalGate):
                gates = "gz" if parent.n == 2 else "gif"
            elif isinstance(parent, ExtendedLSTM):
                gates = "zoif" if parent.kind == "s" else "qkvoif"
                if parent.kind == "m":
                    widths = [parent.size] * 4 + [1, 1]
            mask = torch.zeros_like(p, dtype=torch.bool)
            if gate in list(gates):
                chunks = mask.split(widths, 0) if widths else mask.chunk(len(gates), 0)
                chunks[gates.index(gate)].fill_(True)
            return mask
        if (
            isinstance(parent, ConvLSTM)
            and field == "gates"
            and param == "weight"
            and selector in ("input_weights", "recurrent_weights")
        ):
            mask = torch.zeros_like(p, dtype=torch.bool)
            mask[:, : -parent.size] = selector == "input_weights"
            mask[:, -parent.size :] = selector == "recurrent_weights"
            return mask
        roles = {
            "input_weights": ("weight_ih", "input.weight"),
            "recurrent_weights": ("weight_hh", "recurrent.weight", "recurrent_weight"),
            "bias": ("bias",),
        }
        return (
            (selector in roles and any(k in name for k in roles[selector]))
            or name.startswith(selector + ".")
            or fnmatch(name, selector)
        )

    def flatten(self) -> np.ndarray:
        """Return an independent CPU copy in named parameter order."""
        return (
            torch.cat([p.detach().flatten()[idx] for _, p, idx in self.entries])
            .cpu()
            .double()
            .numpy()
            .copy()
        )

    def unpack(self, vector) -> dict[str, torch.Tensor]:
        """Build replacement tensors for functional evaluation."""
        first = self.entries[0][1]
        v = torch.as_tensor(vector, device=first.device, dtype=first.dtype)
        if v.shape != (self.size,):
            raise ValueError(f"Expected vector of length {self.size}")
        parts = v.split([len(idx) for _, _, idx in self.entries])
        return {
            n: p.detach().flatten().scatter(0, i, s).view_as(p)
            for (n, p, i), s in zip(self.entries, parts, strict=True)
        }

    @torch.no_grad()
    def assign(self, vector) -> None:
        """Apply just the selected entries, preserving all remaining values."""
        if not np.isfinite(vector).all():
            raise ValueError("Weights must be finite")
        state = self.unpack(vector)
        for name, p, _ in self.entries:
            p.copy_(state[name])
