"""Offline fixtures and a checksum-verified UCI archive reader."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from metarnn.forecasting import windows

HAR_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def har(path, limit=None):
    """Read six inertial channels per window, retaining official participant groups."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != HAR_SHA256:
        raise ValueError("Unexpected UCI HAR archive digest")
    subsets = []
    with ZipFile(BytesIO(raw)) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        for part in ("train", "test"):
            prefix = f"UCI HAR Dataset/{part}/"
            labels = np.loadtxt(BytesIO(z.read(prefix + f"y_{part}.txt")), dtype=int)
            idx = (
                np.arange(len(labels))
                if limit is None
                else np.concatenate(
                    [np.flatnonzero(labels == k)[:limit] for k in np.unique(labels)]
                )
            )
            signals = []
            for sensor in ("body_acc", "body_gyro"):
                for axis in "xyz":
                    name = prefix + f"Inertial Signals/{sensor}_{axis}_{part}.txt"
                    rows = z.read(name).splitlines()
                    signals.append(np.loadtxt([rows[i] for i in idx], dtype=np.float32))
            subsets.extend((np.stack(signals, axis=-1), labels[idx]))
    return tuple(subsets)


def dataset(task: str, length: int, seed: int, n: int = 96):
    """Generate disjoint train and test samples, or rolling one-step observations."""
    rng = np.random.default_rng(seed)
    cut = 3 * n // 4
    if task in ("univariate", "multivariate"):
        t = np.arange(n + length)
        series = np.column_stack([np.sin(t * np.pi / 6), np.cos(t * np.pi / 6)])[
            :, : 1 if task == "univariate" else 2
        ]
        x, y = windows(series + 0.05 * rng.normal(size=series.shape), length)
    elif task == "spatial":
        field = np.zeros((n, length + 1, 1, 6, 6), np.float32)
        row, col = rng.integers(0, 6, size=(2, n))
        for i in range(length + 1):
            field[np.arange(n), i, 0, row, (col + i) % 6] = 1
        x, y = field[:, :-1], field[:, -1]
    elif task in ("classification", "regression"):
        x = rng.normal(size=(n, length, 3))
        y = x[:, -1, 0] + 0.6 * x[:, 0, 1] - 0.2 * x[:, :, 2].mean(1)
        if task == "classification":
            y = (y > 0).astype(int)
    else:
        raise ValueError("Unknown benchmark task")
    return x[:cut], y[:cut], x[cut:], y[cut:]
