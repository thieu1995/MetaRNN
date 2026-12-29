"""Training-only transformations for sequential and spatiotemporal arrays."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .runtime import array, sequence_lengths


def fit_partition(est, x, y, *, gap=0, preflight=None):
    """Fit one fresh estimator, separating internal validation before learning transforms.

    Parameters
    ----------
    gap : int
        Number of training origins to purge before an internal holdout.
    preflight : callable, optional
        Called on the terminal model and its transformed training inputs before fit.
    """
    base = est.steps[-1][1] if isinstance(est, Pipeline) else est
    fraction = getattr(base, "validation_fraction", 0)
    validation = None
    if fraction:
        cut = int((1 - fraction) * len(x))
        if not 0 < cut - gap <= cut < len(x):
            raise ValueError("Insufficient training data after validation split and gap")
        validation = x[cut:], y[cut:]
        x, y = x[: cut - gap], y[: cut - gap]
    if isinstance(est, Pipeline) and len(est) > 1:
        prefix = est[:-1]
        x = prefix.fit_transform(x, y)
        if validation is not None:
            validation = prefix.transform(validation[0]), validation[1]
        # Pipeline caching may clone transformers during fit_transform.
        est.steps[:-1] = prefix.steps
    if preflight is not None:
        preflight(base, x, y)
    if validation is None:
        base.fit(x, y)
    else:
        base.set_params(validation_fraction=0.0)
        try:
            base.fit(x, y, validation_data=validation)
        finally:
            base.set_params(validation_fraction=fraction)
    return est


def pad_sequences(sequences, value=0.0):
    """Right pad variable-length arrays and return data, lengths and validity mask."""
    items = [array(a) for a in sequences]
    lengths = np.asarray([len(a) for a in items])
    if not items or min(lengths) == 0 or any(a.shape[1:] != items[0].shape[1:] for a in items):
        raise ValueError("Each sequence needs a positive length and matching trailing dimensions")
    result = np.full(
        (len(items), max(lengths), *items[0].shape[1:]), value, dtype=np.result_type(*items, value)
    )
    for i, item in enumerate(items):
        result[i, : len(item)] = item
    return result, lengths, np.arange(max(lengths)) < lengths[:, None]


def _rows(X, lengths):
    x = array(X)
    if x.ndim not in (3, 5):
        raise ValueError("Use rank three or five arrays")
    a = np.moveaxis(x, 2, -1)
    valid = np.ones(a.shape[:-1], dtype=bool)
    if lengths is not None:
        sizes = sequence_lengths(array(lengths), len(x), x.shape[1], "cpu").numpy()
        mask = np.arange(x.shape[1]) < sizes[:, None]
        valid &= mask.reshape(*mask.shape, *([1] * (valid.ndim - 2)))
    return a, valid


class SequenceScaler(TransformerMixin, BaseEstimator):
    """Scale each feature or channel over valid training sites only."""

    def __init__(self, method="standard", impute=None):
        self.method = method
        self.impute = impute

    def fit(self, X, y=None, *, lengths=None):
        data, valid = _rows(X, lengths)
        self.n_features_in_ = data.shape[-1]
        rows = data[valid]
        self.imputer_ = None
        if self.impute:
            self.imputer_ = SimpleImputer(strategy=self.impute, keep_empty_features=True)
            rows = self.imputer_.fit_transform(rows)
        options = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
        self.scaler_ = (
            options[self.method]() if isinstance(self.method, str) else clone(self.method)
        )
        self.scaler_.fit(rows)
        return self

    def _apply(self, X, lengths, inverse):
        check_is_fitted(self)
        data, valid = _rows(X, lengths)
        out = data.astype(float, copy=True)
        rows = data[valid]
        if inverse:
            out[valid] = self.scaler_.inverse_transform(rows)
        else:
            if self.imputer_:
                rows = self.imputer_.transform(rows)
            out[valid] = self.scaler_.transform(rows)
        return np.moveaxis(out, -1, 2)

    def transform(self, X, *, lengths=None):
        return self._apply(X, lengths, False)

    def fit_transform(self, X, y=None, *, lengths=None):
        return self.fit(X, y, lengths=lengths).transform(X, lengths=lengths)

    def inverse_transform(self, X, *, lengths=None):
        return self._apply(X, lengths, True)


class TargetScaler(TransformerMixin, BaseEstimator):
    """Shape-preserving target transform for TransformedTargetRegressor or manual use."""

    def __init__(self, transformer=None):
        self.transformer = transformer

    def fit(self, X, y=None):
        a = array(X)
        self.transformer_ = (
            clone(self.transformer) if self.transformer is not None else StandardScaler()
        )
        self.transformer_.fit(a.reshape(len(a), -1))
        return self

    def _apply(self, X, inverse):
        check_is_fitted(self)
        a = array(X)
        fn = self.transformer_.inverse_transform if inverse else self.transformer_.transform
        return fn(a.reshape(len(a), -1)).reshape(a.shape)

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Select features or channels, keeping the temporal axis intact."""

    def __init__(self, indices):
        self.indices = indices

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[2]
        idx = np.asarray(self.indices)
        if (
            idx.ndim != 1
            or not len(idx)
            or idx.dtype.kind not in "iu"
            or len(np.unique(idx)) != len(idx)
            or min(idx) < 0
            or max(idx) >= self.n_features_in_
        ):
            raise ValueError("Invalid or empty feature selection")
        self.indices_ = idx.copy()
        return self

    def transform(self, X):
        check_is_fitted(self)
        if X.shape[2] != self.n_features_in_:
            raise ValueError("Wrong number of features")
        return X[:, :, self.indices_]


def _seed_worker(worker_id: int):
    import random

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def data_loader(X, y, batch_size=32, *, seed=0, workers=0, shuffle=True):
    """Build an independently seeded CPU tensor loader."""
    generator = torch.Generator().manual_seed(seed)
    dataset = torch.utils.data.TensorDataset(torch.as_tensor(array(X)), torch.as_tensor(array(y)))
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def segment(X, length: int, stride: int | None = None):
    """Segment a raw sequence into complete, optionally overlapping observations."""
    if length < 1 or (stride is not None and stride < 1):
        raise ValueError("Positive length and stride required")
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(array(X), length, axis=0), -1, 1)[
        :: stride or length
    ]
