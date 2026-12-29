"""Compare our torch cells against isolated NX-AI xlstm 2.0.6 kernels.

Install the trusted reference with the command in docs/architectures.md first.
"""

from pathlib import Path
from runpy import run_path

import torch

from metarnn.architectures.cells import ExtendedLSTM


def compare(root: Path):
    """Compare outputs and input gradients for both heads using identical projections."""
    scalar = run_path(str(root / "slstm/src/vanilla/slstm.py"))["slstm_forward_pointwise"]
    matrix = run_path(str(root / "mlstm/backends.py"))["parallel_stabilized_simple"]
    torch.manual_seed(36)
    for kind in ("s", "m"):
        x = torch.randn(3, 9, 5, dtype=torch.float64, requires_grad=True)
        cell = ExtendedLSTM(5, 4, kind=kind).double()
        drive = cell.input(x)
        if kind == "s":
            states = x.new_zeros(4, len(x), 4)
            outputs = []
            for xt in drive.unbind(1):
                z, o, i, f = (xt + cell.recurrent(states[0])).chunk(4, -1)
                raw = torch.cat([i, f, z, o], -1)
                states, _ = scalar(raw, torch.zeros_like(raw), torch.zeros_like(raw), states, {})
                outputs.append(states[0])
            expected = torch.stack(outputs, 1)
        else:
            q, k, v, o, i, f = drive[:, None].split([4, 4, 4, 4, 1, 1], -1)
            expected = (matrix(q, k, v, i, f, eps=0.0) * o.sigmoid()).squeeze(1)
        actual = cell(x)
        for key, a, b in (
            ("output", actual, expected),
            (
                "input gradient",
                torch.autograd.grad(actual.sum(), x)[0],
                torch.autograd.grad(expected.sum(), x)[0],
            ),
        ):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
            print(kind, key, "maximum absolute error", float((a - b).detach().abs().max()))


if __name__ == "__main__":
    compare(Path(".cache/reference/xlstm/blocks"))
