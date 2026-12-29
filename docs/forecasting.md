# Forecasting and preprocessing

Treat an origin t as the first unobserved time. A window with positive lags L contains x[t − l] for each l in descending order. Targets cover t through t + horizon − 1. All members of a bidirectional model's input are therefore known at prediction time. The same guarantee does not apply to per-time predictions inside a bidirectional sequence.

## Direct and recursive predictions

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from metarnn import GruRegressor
from metarnn.preprocessing import SequenceScaler
from metarnn.forecasting import chronological_split, windows, forecast, backtest

data = np.sin(np.arange(120) / 5)
train, validation, test = chronological_split(data)
model = make_pipeline(SequenceScaler(), GruRegressor(epochs=3, device="cpu"))
model.fit(*windows(train, lookback=12, horizon=3))
first_three = forecast(model, train, 12, 3)
print(first_three[:, 0], validation[:3])

model.fit(*windows(train, 12, 1))
print(forecast(model, train, 12, 3, strategy="recursive"))
results = backtest(model, data, initial=96, lookback=12, horizon=3, step=3)
print(results["origins"])
```

* **Direct** trains on just the final lead h. Pass `strategy="direct"` to both windows and forecast. Train distinct estimators for distinct leads.
* **Multi-output** is the default. A single vector contains lead one then lead two and so on, with features ordered inside each lead. Forecast reshapes to (horizon, features).
* **Recursive** feeds predicted values back to a one-step model. Future ground truth never enters that rollout. The forecast helper assumes all input variables are also targets. Use `windows(X, ..., y=target)` with ordinary estimator prediction for distinct covariates and targets.

`stride` is spacing inside the observed sequence. `step` separates origins. For example, lookback 3 and stride 2 use lags 5, 3 and 1. Explicit `lags=[1, 7, 14]` overrides that spacing. `segment` extracts fixed-length segments. `SlidingWindow.transform` includes the last observation for future inference. Its `supervised` method returns only aligned training pairs. Windowing changes sample count, so do it before a length-preserving sklearn pipeline.

## Validation protocol

1. Set the horizon from the forecasting question. Split the raw timeline before learning imputation, scaling, feature selection or parameters. Reserve the final test period.
2. Allow windows to use earlier observed context, even across a split, while keeping **all target timestamps** inside the intended partition. With one origin per step and horizon h, a TimeSeriesSplit gap of h − 1 excludes target overlap. With irregular timestamps, define splits from the actual timestamps.
3. Fit preprocessing independently on every training fold. A random split or default KFold on overlapping time windows leaks information. For regular series TemporalSearch defaults to expanding splits and enforces the target gap. It fixes a common origin grid, scores the same validation dates and rebuilds windows for final refitting.
4. For rolling one-step evaluation, earlier observed outcomes can enter later origins. For a fixed origin, never feed future truth into later leads. `walk_forward` emits index pairs. `backtest` clones and refits at each origin. Set `max_train_size` to slide a finite history. Overlapping test windows correlate errors and should not be counted as independent trials.

```python
from metarnn.model_selection import TemporalSearch

search = TemporalSearch(
    model,
    {"lookback": [4, 8], "stride": [1, 2], "gruregressor__hidden_size": [3, 5]},
    horizon=2,
    cv=2,
    solver={"max_evaluations": 6},
    random_state=7,
)
search.fit(train)
print(search.best_params_, search.predict(train))
```

## Horizon and frame sequences

The default search treats the forecast horizon as fixed. When the question explicitly compares horizons, pass a callable `horizon_scorer(estimator, X, y, horizon)` whose higher values are better. The largest allowed horizon determines the last common origin and outer split gap. The example compares the same first lead whether the model trains on one or three leads. Use `horizon_` to inspect the selected task. Comparing unadjusted errors at different leads would answer a different question.

```python
def first_lead_score(estimator, X, y, horizon):
    first = y.reshape(len(y), horizon)[:, 0]
    predicted = estimator.predict(X).reshape(len(y), horizon)[:, 0]
    return -np.mean(np.abs(first - predicted))


horizon_search = TemporalSearch(
    model,
    {"lookback": [4, 6], "horizon": [1, 3]},
    horizon_scorer=first_lead_score,
    cv=2,
    random_state=7,
    solver={"max_evaluations": 3},
).fit(train)
print(horizon_search.horizon_)
```

For frame prediction supply raw arrays shaped (time, channels, height, width). Windowing inserts a sample axis. Multi-output targets combine only the lead and channel axes. Fit a ConvLSTM regressor with `spatial_output=True`. The forecast helper restores (horizon, channels, height, width). A mask in temporal feature search selects observed channels while retaining the original targets. Three-dimensional and five-dimensional inputs are already windowed and are rejected by the raw-series interface.

Search and backtesting split any internal validation tail before fitting pipeline preprocessing. For a multi-step forecast they also remove the last h − 1 training origins before that holdout. Raw series must stay in chronological order and custom temporal fold indices must be strictly increasing, disjoint and in range.

## Data representation

A raw NumPy array, CPU or accelerator tensor, Series or DataFrame can supply numeric data. Row order defines chronology. Sort timestamps and remove nonfeature columns before passing data. Tensors converted to NumPy are detached. Device-resident sequence tensors stay on device through ordinary network calls. The package does not infer calendar frequencies or fill time gaps.

`SequenceScaler(method="standard", impute="median")` estimates channel statistics over training observations, excluding supplied padding lengths. Other methods are `minmax` and `robust`. Inverse scaling cannot reconstruct missing values. `TargetScaler` flattens each target sample for transformation and restores its rank. Fit it on training targets only. For fixed vector targets use sklearn's TransformedTargetRegressor. `FeatureSelector` slices the same feature columns at every time and spatial position. Variable lengths are supported on direct fits. The search wrappers currently assume dense equally sized samples.
