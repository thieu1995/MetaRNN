import numpy as np
import pytest

from metarnn import RnnRegressor
from metarnn.forecasting import (
    SlidingWindow,
    backtest,
    chronological_split,
    walk_forward,
    windows,
)
from metarnn.preprocessing import (
    FeatureSelector,
    SequenceScaler,
    TargetScaler,
    data_loader,
    pad_sequences,
    segment,
)


@pytest.mark.parametrize("method", ["minmax", "standard", "robust"])
def test_scaling(method):
    x, lens, mask = pad_sequences([np.ones((2, 2)), np.zeros((4, 2))], 99.0)
    s = SequenceScaler(method, impute="mean")
    x[0, 0, 1] = np.nan
    z = s.fit_transform(x, lengths=lens)
    assert (z[~mask] == 99).all() and np.isfinite(z).all()
    assert s.inverse_transform(z, lengths=lens)[0, 1, 1] == pytest.approx(1)
    t = TargetScaler().fit(z)
    np.testing.assert_allclose(t.inverse_transform(t.transform(z)), z, atol=1e-7)
    assert FeatureSelector([0]).fit_transform(z).shape == (2, 4, 1)
    assert segment(z[1], 2).shape == (2, 2, 2)
    assert np.array_equal(next(iter(data_loader(z, lens)))[0], next(iter(data_loader(z, lens)))[0])


def test_origins():
    a = np.arange(30)
    x, y, i = windows(a, 3, 2, stride=2, return_origins=True)
    np.testing.assert_array_equal(x[0, :, 0], [0, 2, 4])
    assert (x[:, -1, 0] < y[:, 0]).all() and (y[:, 0] == i).all()
    assert windows(a, 2, 3, strategy="direct")[1][0] == 4
    assert SlidingWindow(3).fit_transform(a)[-1, -1, 0] == 29
    assert sum(map(len, chronological_split(a))) == 30
    assert all(max(t) < min(v) for t, v in walk_forward(20, 10, 2, max_train_size=6))
    with pytest.raises(ValueError):
        windows(x, 2)


@pytest.mark.parametrize("strategy", ["multioutput", "recursive", "direct"])
def test_backtest(strategy):
    data = np.arange(24, dtype=float).reshape(12, 2)
    out = backtest(
        RnnRegressor(epochs=1, device="cpu", random_state=3),
        data,
        initial=8,
        lookback=3,
        horizon=2,
        strategy=strategy,
    )
    assert out["predicted"].shape == out["true"].shape
    assert out["true"][0, -1, 0] == 18
    assert out["origins"].tolist() == [8, 9, 10]
