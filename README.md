# MetaRNN

**Train recurrent neural networks with gradients, metaheuristics or both.**

[![PyPI](https://img.shields.io/pypi/v/metarnn.svg?logo=pypi&logoColor=white)](https://pypi.org/project/metarnn/)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://pypi.org/project/metarnn/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![MEALPY](https://img.shields.io/badge/MEALPY-3.1%2B-12776D)](https://github.com/thieu1995/mealpy)
[![PerMetrics](https://img.shields.io/badge/PerMetrics-2.2%2B-6754B1)](https://github.com/thieu1995/permetrics)

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaRNN?logo=github)](https://github.com/thieu1995/MetaRNN/releases/latest)
[![CI](https://github.com/thieu1995/MetaRNN/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thieu1995/MetaRNN/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/metarnn/badge/?version=latest)](https://metarnn.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-MIT-f4ba42.svg)](https://github.com/thieu1995/MetaRNN/blob/main/LICENSE)
[![Open issues](https://img.shields.io/github/issues/thieu1995/MetaRNN)](https://github.com/thieu1995/MetaRNN/issues)

[📚 Documentation](https://metarnn.readthedocs.io/en/latest/) · [💻 Examples](https://github.com/thieu1995/MetaRNN/tree/main/examples) · [🧭 API](https://metarnn.readthedocs.io/en/latest/api/) · [📦 Releases](https://github.com/thieu1995/MetaRNN/releases) · [📝 Changelog](https://github.com/thieu1995/MetaRNN/blob/main/CHANGELOG.md) · [💬 Support](https://github.com/thieu1995/MetaRNN/issues)

MetaRNN is a Python library for sequence regression, classification and time-series forecasting. You can fit a GRU with Adam, search its weights with Differential Evolution, or train its features with Adam and optimize its output layer with a swarm. All three models share the scikit-learn `fit` and `predict` interface.

**14 recurrent configurations** · **90 estimators** · **9 optimization strategies** · **7 hybrid schedules**

## ⚡ Install and train a model

```bash
python -m pip install metarnn
```

Use Python 3.10 or newer. For CUDA, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) in the same environment. Each Python example below runs independently with synthetic data.

### 🧬 Optimize a GRU with Differential Evolution

```python
import numpy as np
from mealpy import DE
from metarnn import MetaGruRegressor

# 80 independent sequences, eight observations per sequence, two sensors.
X = np.random.default_rng(10).normal(size=(80, 8, 2))
y = X[:, -1, 0] + 0.3 * X[:, 0, 1]

model = MetaGruRegressor(
    hidden_size=3,
    optimizer=DE.OriginalDE(epoch=4, pop_size=8),
    optimization_strategy="full_weights",
    objective="RMSE",
    bounds=(-1.0, 1.0),
    search_options={"solver": {"max_evaluations": 40}},
    random_state=10,
    device="cpu",
)
model.fit(X[:64], y[:64])
print("Weights searched", model.best_solution_.size)
print("Fitness calls", model.n_function_evaluations_)
print("Test metrics", model.evaluate(X[64:], y[64:], ["RMSE", "MAE"]))
```

This GRU has 67 trainable parameters. DE searches all 67 with a budget of 40 fitness calls, including the initial population. For a smaller search, set `optimization_strategy="partial_weights"` and `selector="head"`. Only three readout coefficients and one bias are then eligible.

### 🎯 Classify sequences with particle swarm optimization

```python
import numpy as np
from mealpy import PSO
from metarnn import MetaLstmClassifier

X = np.random.default_rng(22).normal(size=(96, 7, 2))
labels = np.where(X[:, -3:, 0].mean(axis=1) > 0, "warm", "cool")

# PSO adjusts six readout coefficients and a bias. The encoder stays fixed.
clf = MetaLstmClassifier(
    hidden_size=6,
    optimizer=PSO.OriginalPSO(epoch=4, pop_size=8),
    optimization_strategy="partial_weights",
    selector="head",
    objective="log_loss",
    random_state=9,
    device="cpu",
).fit(X[:72], labels[:72])

print("Probability columns", clf.classes_)
print(clf.predict_proba(X[72:75]))
print(clf.evaluate(X[72:], labels[72:], ["accuracy", "F1", "log_loss"]))
```

### 🔀 Learn features with AdamW and refine the readout with PSO

```python
import numpy as np
from mealpy import PSO
from metarnn import HybridLstmRegressor

X = np.random.default_rng(5).normal(size=(72, 6, 2))
y = X[:, -1, 0] - X[:, -2, 1]

# AdamW learns all weights first. PSO then searches only the output layer.
model = HybridLstmRegressor(
    hidden_size=8,
    gradient_optimizer="AdamW",
    epochs=5,
    meta_optimizer=PSO.OriginalPSO(epoch=3, pop_size=8),
    optimization_strategy="head",
    objective="MAE",
    random_state=5,
    device="cpu",
).fit(X[:56], y[:56])

print("Gradient updates", model.n_gradient_updates_)
print("PSO evaluations", model.n_function_evaluations_)
print("Predictions", model.predict(X[56:59]))
```

### 📈 Forecast the next three observations with an LSTM

```python
import numpy as np
from metarnn import LstmRegressor
from metarnn.forecasting import forecast, windows

series = np.sin(np.arange(100) / 5)
# Reserve the final three observations before building supervised examples.
history = series[:-3]
X, y = windows(history, lookback=12, horizon=3)
model = LstmRegressor(hidden_size=8, optimizer="Adam", epochs=8, random_state=4, device="cpu")
model.fit(X, y)
print("Forecast", forecast(model, history, lookback=12, horizon=3)[:, 0])
print("Observed", series[-3:])
```

For rolling evaluation use [backtesting and chronological splits](https://metarnn.readthedocs.io/en/latest/forecasting/). Fit scalers only on the corresponding training data.

## 🧩 Choose an estimator

Choose a row for the training method, then a column for the task. Generic estimators accept `architecture="gru"`, registered cells or a mixed stack such as `architecture=["gru", "lstm"], hidden_size=[8, 4]`.

| How weights are learned | Regression | Classification |
|---|---|---|
| PyTorch gradients | `RecurrentRegressor` | `RecurrentClassifier` |
| Direct MEALPY search | `MetaRecurrentRegressor` | `MetaRecurrentClassifier` |
| Gradient and search stages | `HybridRecurrentRegressor` | `HybridRecurrentClassifier` |

Each of these six families also has 14 named constructors. Choose the prefix, architecture stem and task suffix. For example, `Meta` + `BiGru` + `Classifier` gives `MetaBiGruClassifier`.

| Architecture | Constructor stems | Working example |
|---|---|---|
| RNN, LSTM and GRU | `Rnn`, `Lstm`, `Gru` | [Direct weight search](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/de_gru_regression.py) |
| Bidirectional encoders | `BiRnn`, `BiLstm`, `BiGru` | [Multiclass F1](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/bigru_multiclass.py) |
| Stacked RNN | `StackedRnn` | [All 14 readouts](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/encoder_readouts.py) |
| Convolutional LSTM | `ConvLstm` | [Spatial PSO](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/convlstm_frames.py) |
| Echo State Network | `Esn` | [Ridge and Grey Wolf Optimization](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/gwo_esn_readout.py) |
| Independent and minimal recurrent cells | `IndRnn`, `MinimalRnn`, `MinLstm`, `MinGru` | [Block-wise training](https://github.com/thieu1995/MetaRNN/blob/main/examples/hybrid/blockwise_stack.py) |
| Extended LSTM | `XLstm` | [Select sLSTM and mLSTM gates](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/xlstm_gate_search.py) |

Ordinary sequences use `(samples, time, features)`. ConvLSTM preserves `(samples, time, channels, height, width)`. For variable lengths, pass `lengths=` with an integer vector or right-padded boolean mask. The [architecture guide](https://metarnn.readthedocs.io/en/latest/architectures/) describes the exact cell variants, including sequential single-head xLSTM and sequential minLSTM and minGRU.

## 🧭 What can I optimize?

| Goal | Interface | Run a focused example |
|---|---|---|
| Tune learning rate, width and preprocessing | `MetaheuristicSearchCV` | [DE with a pipeline](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/pipeline_search.py) |
| Select cells, pooling and directions | `MetaheuristicSearchCV` | [Constrained architecture search](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/architecture_search.py) |
| Find an initial weight distribution | `initialization` | [PSO before AdamW](https://github.com/thieu1995/MetaRNN/blob/main/examples/hybrid/initialize_lstm.py) |
| Fit a parameter subset | `partial_weights` | [Binary LSTM readout](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/pso_lstm_classification.py) |
| Search all trainable weights | `full_weights` | [Custom objective and penalty](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/custom_objective.py) |
| Combine gradients and metaheuristics | `Hybrid…` estimators | [All seven schedules](https://github.com/thieu1995/MetaRNN/tree/main/examples/hybrid) |
| Select channels or sensor groups | `FeatureSearch` | [Grouped features](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/grouped_features.py) |
| Tune lags, lookback and stride | `TemporalSearch` | [Raw time series](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/temporal_search.py) |
| Balance accuracy and size | `MultiObjectiveSearch` | [Export a Pareto front](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/pareto_classifier.py) |

**Choosing a budget.** A population of P candidates with D coordinates needs at least 8 × P × D bytes for the raw vectors. Gradients, activations and solver copies require additional memory. Start with the readout or an explicit [low-dimensional search](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/subspace_regression.py) for large networks. Multi-objective search combines repeated scalar MEALPY runs with an external archive of observed non-dominated solutions.

## 🛠️ Installation, examples and benchmarks

```bash
git clone https://github.com/thieu1995/MetaRNN.git
cd MetaRNN
python -m pip install -e ".[dev,benchmark]"
python examples/metaheuristics/compare_optimizers.py
python examples/hybrid/local_refinement.py
python examples/model_selection/temporal_search.py
```

- [Browse all 29 standalone examples](https://github.com/thieu1995/MetaRNN/tree/main/examples) or follow the [guided tutorials](https://metarnn.readthedocs.io/en/latest/tutorials/).
- [Compare search budgets and reproduce benchmark results](https://metarnn.readthedocs.io/en/latest/benchmarks/). The small included runs are workflow checks. They do not establish an algorithm ranking.
- [Contribute a model](https://github.com/thieu1995/MetaRNN/blob/main/CONTRIBUTING.md) or [report an issue](https://github.com/thieu1995/MetaRNN/issues/new) with the input shape, versions, seed and a minimal reproducer.

## 📖 Citation and license

MetaRNN is maintained by [Nguyen Van Thieu](https://github.com/thieu1995) under the [MIT license](https://github.com/thieu1995/MetaRNN/blob/main/LICENSE). Please cite the software version used, the original recurrent architectures and the optimization algorithms in your research. GitHub can generate a citation from [CITATION.cff](https://github.com/thieu1995/MetaRNN/blob/main/CITATION.cff).

```bibtex
@software{nguyen2026metarnn,
  author  = {Nguyen, Van Thieu},
  title   = {{MetaRNN}: A Unified Python Framework for Gradient-Based and Metaheuristic Optimization of Recurrent Neural Networks},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/thieu1995/MetaRNN/releases/tag/v0.1.1}
}
```
