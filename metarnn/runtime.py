"""Scoped randomness, device selection and tensor validation."""

import platform
import random
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version

import numpy as np
import torch


def mps_supported() -> bool:
    """Exclude the torch 2.3 MPS runtime that aborted in the architecture matrix."""
    return torch.backends.mps.is_available() and not torch.__version__.startswith("2.3.")


def device_for(name: str) -> torch.device:
    """Resolve auto, or fail before allocating on an unavailable device."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": mps_supported(),
        "cpu": True,
    }
    if name == "auto":
        name = next(k for k, v in available.items() if v)
    device = torch.device(name)
    if device.type == "mps" and torch.backends.mps.is_available() and not mps_supported():
        raise ValueError(
            "PyTorch 2.3 MPS is unsafe for this workload. Upgrade torch or select CPU."
        )
    if not available.get(device.type):
        raise ValueError(f"Unavailable or unsupported device {name}")
    return device


@contextmanager
def seeded(seed: int | None, deterministic: bool = False) -> Iterator[None]:
    """Restore caller RNG states and deterministic settings even on failure."""
    py, npstate = random.getstate(), np.random.get_state()
    mode = torch.get_deterministic_debug_mode()
    mps = torch.mps.get_rng_state() if mps_supported() else None
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        try:
            if seed is None:
                seed = random.SystemRandom().randrange(2**32)
            random.seed(int(seed))
            np.random.seed(seed)
            torch.manual_seed(seed)
            if deterministic:
                torch.use_deterministic_algorithms(True)
            yield
        finally:
            random.setstate(py)
            np.random.set_state(npstate)
            torch.set_deterministic_debug_mode(mode)
            if mps is not None:
                torch.mps.set_rng_state(mps)


def array(x) -> np.ndarray:
    """Convert array-like data or detached tensors to NumPy."""
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def sequences(x, device: torch.device, lengths=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return finite float sequences and lengths for right-padded samples."""
    if not torch.is_tensor(x):
        x = np.ascontiguousarray(x, dtype=np.float32)
    x = torch.as_tensor(x, device=device, dtype=torch.float32).detach()
    if x.ndim not in (3, 5) or min(x.shape) < 1:
        raise ValueError("Expected finite nonempty (N,T,F) or (N,T,C,H,W) input")
    n, t = x.shape[:2]
    sizes = sequence_lengths(lengths, n, t, device)
    if lengths is not None:
        x = mask_padding(x, sizes)
    if not x.isfinite().all():
        raise ValueError("Sequence inputs must be finite on valid time steps")
    return x, sizes


def mask_padding(x: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Remove even nonfinite padding before any arithmetic."""
    pad = torch.arange(x.shape[1], device=x.device) >= sizes[:, None]
    return x.masked_fill(pad.view(*pad.shape, *([1] * (x.ndim - 2))), 0)


def sequence_lengths(lengths, n: int, t: int, device) -> torch.Tensor:
    """Validate a lengths vector or a right-padded boolean validity mask."""
    if lengths is None:
        return torch.full((n,), t, device=device)
    sizes = torch.as_tensor(lengths, device=device)
    if sizes.dtype == torch.bool:
        if sizes.shape != (n, t):
            raise ValueError("A boolean mask must have shape (N,T)")
        lengths = sizes.sum(1)
        if not torch.equal(sizes, torch.arange(t, device=device) < lengths[:, None]):
            raise ValueError("Only right padding is supported")
        sizes = lengths
    if sizes.shape != (n,) or sizes.is_floating_point() or not ((sizes > 0) & (sizes <= t)).all():
        raise ValueError("lengths must contain one integer in [1,T] per sequence")
    return sizes.long()


def json_data(value):
    """Describe configurations as JSON data, including named callables and MEALPY settings."""
    if isinstance(value, dict):
        return {getattr(k, "__name__", str(k)): json_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_data(v) for v in value]
    if isinstance(value, (np.generic, np.ndarray)) or torch.is_tensor(value):
        return json_data(value.tolist())
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    if hasattr(value, "get_parameters") and not isinstance(value, type):
        return {"name": type(value).__name__, **json_data(value.get_parameters())}
    if hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    return str(value)


def environment() -> dict:
    """Report the local runtime for experiment manifests."""
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        cuda=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        mps=torch.backends.mps.is_available(),
        packages={
            p: version(p)
            for p in (
                "numpy",
                "torch",
                "scipy",
                "scikit-learn",
                "mealpy",
                "permetrics",
                "matplotlib",
                "joblib",
            )
        },
    )
