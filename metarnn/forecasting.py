"""Chronological windows and rolling-origin evaluation."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from .preprocessing import fit_partition
from .runtime import array


def series(X):
    """Coerce a raw series and reject already-windowed input."""
    a = array(X)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim not in (2, 4) or min(a.shape) < 1:
        raise ValueError(
            "Raw time series must have shape (time,) or (time,features) or (time,C,H,W)"
        )
    return a


def offsets(lookback: int, stride: int = 1, lags=None):
    """Positive lags in oldest-first order. Lag one is the last observed point."""
    if (
        not isinstance(lookback, (int, np.integer))
        or lookback < 1
        or not isinstance(stride, (int, np.integer))
        or stride < 1
    ):
        raise ValueError("Positive integer lookback and stride required")
    values = np.arange(lookback)[::-1] * stride + 1 if lags is None else np.asarray(lags)
    if (
        values.ndim != 1
        or not values.size
        or values.dtype.kind not in "iu"
        or min(values) < 1
        or len(np.unique(values)) != len(values)
    ):
        raise ValueError("Lags must be distinct positive integers")
    if int(values.max()) > np.iinfo(np.intp).max:
        raise ValueError("Lag exceeds index range")
    return np.sort(values.astype(np.intp))[::-1]


def windows(
    X,
    lookback: int,
    horizon: int = 1,
    *,
    y=None,
    stride: int = 1,
    lags=None,
    step: int = 1,
    strategy="multioutput",
    origins=None,
    return_origins=False,
):
    """Build observed windows and future targets, never sharing a time within a pair.

    Parameters
    ----------
    stride : int
        Spacing inside a window. Step instead controls spacing between origins.
    origins : array, optional
        Index of each first unobserved time.
    strategy : str
        Direct returns only the final lead. Multioutput flattens lead then feature.
    """
    x = series(X)
    target = x if y is None else series(y)
    lag = offsets(lookback, stride, lags)
    if (
        not isinstance(horizon, (int, np.integer))
        or not isinstance(step, (int, np.integer))
        or horizon < 1
        or step < 1
        or len(x) != len(target)
        or strategy not in ("direct", "multioutput")
    ):
        raise ValueError("Invalid horizon, step, strategy or series lengths")
    idx = np.arange(lag[0], len(x) - horizon + 1, step) if origins is None else np.asarray(origins)
    if (
        idx.ndim != 1
        or not idx.size
        or idx.dtype.kind not in "iu"
        or min(idx) < lag[0]
        or int(max(idx)) + horizon > len(x)
    ):
        raise ValueError("Insufficient observed history or future targets for requested origins")
    idx = idx.astype(np.intp)
    inputs = x[idx[:, None] - lag]
    outputs = target[idx[:, None] + np.arange(horizon)]
    outputs = (
        outputs[:, -1] if strategy == "direct" else outputs.reshape(len(idx), -1, *target.shape[2:])
    )
    if outputs.ndim == 2 and outputs.shape[1] == 1:
        outputs = outputs.ravel()
    return (inputs, outputs, idx) if return_origins else (inputs, outputs)


class SlidingWindow(TransformerMixin, BaseEstimator):
    """Create a batch of input windows. Call supervised for aligned X and y."""

    def __init__(self, lookback=8, horizon=1, stride=1, lags=None, step=1):
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride
        self.lags = lags
        self.step = step

    def fit(self, X, y=None):
        self.n_features_in_ = series(X).shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        x = series(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features")
        lag = offsets(self.lookback, self.stride, self.lags)
        return x[np.arange(max(lag), len(x) + 1, self.step)[:, None] - lag]

    def supervised(self, X, y=None):
        return windows(X, y=y, **self.get_params())


def chronological_split(X, validation=0.2, test=0.2):
    """Split raw data before windowing. Every partition must be nonempty."""
    a = int(len(X) * (1 - validation - test))
    b = int(len(X) * (1 - test))
    if not 0 < a < b < len(X):
        raise ValueError("Expected three nonempty chronological partitions")
    return X[:a], X[a:b], X[b:]


def walk_forward(
    n: int, initial: int, horizon: int = 1, step: int = 1, *, max_train_size=None, gap=0
):
    """Yield strictly past training and future test indices for each origin."""
    if (
        min(initial, horizon, step) < 1
        or initial + gap + horizon > n
        or gap < 0
        or (max_train_size is not None and max_train_size < 1)
    ):
        raise ValueError("Invalid walk-forward sizes")
    for end in range(initial, n - gap - horizon + 1, step):
        yield (
            np.arange(max(0, end - (max_train_size or n)), end),
            np.arange(end + gap, end + gap + horizon),
        )


def forecast(
    estimator,
    history,
    lookback: int,
    horizon: int = 1,
    *,
    strategy="multioutput",
    stride=1,
    lags=None,
):
    """Forecast a complete series, recursively feeding only predicted observations."""
    a = series(history)
    lag = offsets(lookback, stride, lags)
    if (
        not isinstance(horizon, (int, np.integer))
        or len(a) < max(lag)
        or horizon < 1
        or strategy not in ("recursive", "multioutput", "direct")
    ):
        raise ValueError("Invalid history, strategy or horizon")

    def predict(data):
        prediction = estimator.predict(data[-lag][None])
        if a.ndim == 4 and (prediction.ndim != 4 or prediction.shape[-2:] != a.shape[-2:]):
            raise ValueError("Spatial forecasts require a spatial output head")
        return prediction.reshape(-1, *a.shape[1:])

    if strategy != "recursive":
        result = predict(a)
        if len(result) != (horizon if strategy == "multioutput" else 1):
            raise ValueError("Trained output does not match strategy and horizon")
        return result
    for _ in range(horizon):
        pred = predict(a)
        if len(pred) != 1:
            raise ValueError("Recursive forecasts need a one-step model")
        a = np.concatenate([a, pred])
    return a[-horizon:]


def backtest(
    estimator,
    X,
    *,
    initial: int,
    lookback: int,
    horizon: int = 1,
    step: int = 1,
    max_train_size=None,
    strategy="multioutput",
):
    """Refit on each past segment and return origins, targets and predictions."""
    data = series(X)
    results = []
    for train, test in walk_forward(
        len(data), initial, horizon, step, max_train_size=max_train_size
    ):
        history = data[train]
        x, y = windows(
            history,
            lookback,
            1 if strategy == "recursive" else horizon,
            strategy="direct" if strategy == "direct" else "multioutput",
        )
        est = fit_partition(
            clone(estimator), x, y, gap=0 if strategy == "recursive" else horizon - 1
        )
        pred = forecast(est, history, lookback, horizon, strategy=strategy)
        results.append((test[0], data[test][-len(pred) :], pred))
    return {
        k: np.asarray(a)
        for k, a in zip(("origins", "true", "predicted"), zip(*results, strict=True), strict=True)
    }
