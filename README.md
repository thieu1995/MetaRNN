# MetaRNN

Train the same recurrent network with PyTorch gradients, MEALPY weight search, or a hybrid schedule. MetaRNN provides scikit-learn estimators, PerMetrics evaluation and rolling-origin forecasting. Developed by Nguyen Van Thieu and distributed under the MIT license.

[Documentation](https://metarnn.readthedocs.io/en/latest/) · [Guided examples](https://github.com/thieu1995/MetaRNN/blob/main/docs/tutorials.md) · [Source code](https://github.com/thieu1995/MetaRNN) · [CI](https://github.com/thieu1995/MetaRNN/actions/workflows/ci.yml)

## Install from PyPI

```bash
python -m pip install metarnn
```

The first release targets Python 3.10 and newer. For CUDA, install the matching [PyTorch distribution](https://pytorch.org/get-started/locally/) in the same environment. The examples below use synthetic data and work offline once installed.

## Install from a checkout

Use Python 3.10 or later in a virtual environment.

```bash
python -m pip install -e ".[dev]"
python examples/quickstart.py
pytest -m "not slow"
```

For normal use, install the source directory with `python -m pip install .`. The optional `benchmark` extra includes Pfevaluator. See the [installation guide](https://github.com/thieu1995/MetaRNN/blob/main/docs/index.md) for accelerator and version notes.

## Predict a sequence target

```python
import numpy as np
from metarnn import LstmRegressor

rng = np.random.default_rng(7)
X = rng.normal(size=(96, 8, 3))
y = X[:, -1, 0] + 0.5 * X[:, 0, 1]
model = LstmRegressor(hidden_size=8, epochs=10, random_state=42, device="cpu")
model.fit(X[:72], y[:72])
print(model.evaluate(X[72:], y[72:], metrics=["MAE", "RMSE", "R2"]))
```

Use `GruClassifier` for label prediction, `MetaGruRegressor` for direct weight search, or `HybridGruRegressor` for search followed by gradient training. The generic `RecurrentRegressor(architecture=["gru", "lstm"], hidden_size=[8, 4])` builds a mixed stack. Changing the class prefix reuses the same architecture and target conversion.

| Need | Guide | Executable example |
|---|---|---|
| Native and custom recurrent cells | [Architecture equations](https://github.com/thieu1995/MetaRNN/blob/main/docs/architectures.md) | [All 14 encoders](https://github.com/thieu1995/MetaRNN/blob/main/examples/architectures.py) |
| Regression and classification | [Training and evaluation](https://github.com/thieu1995/MetaRNN/blob/main/docs/training.md) | [Quick start](https://github.com/thieu1995/MetaRNN/blob/main/examples/quickstart.py) |
| Parameter, architecture and data search | [Nine strategies](https://github.com/thieu1995/MetaRNN/blob/main/docs/optimization.md) | [Optimization](https://github.com/thieu1995/MetaRNN/blob/main/examples/strategies.py) |
| Leakage-aware time series | [Forecasting](https://github.com/thieu1995/MetaRNN/blob/main/docs/forecasting.md) | [Rolling origins](https://github.com/thieu1995/MetaRNN/blob/main/examples/forecasting.py) |
| Spatial movie prediction | [Frame sequences](https://github.com/thieu1995/MetaRNN/blob/main/docs/forecasting.md) | [ConvLSTM output maps](https://github.com/thieu1995/MetaRNN/blob/main/examples/spatial.py) |
| Reproducible experiments | [Benchmarks](https://github.com/thieu1995/MetaRNN/blob/main/docs/benchmarks.md) | [Runner](https://github.com/thieu1995/MetaRNN/blob/main/benchmarks/run.py) |

Ordinary inputs are `(samples, time, features)`. ConvLSTM consumes `(samples, time, channels, height, width)`. Generic 2D scalers cannot consume these ranks. Use `SequenceScaler` inside the CV pipeline. Never use shuffled folds on overlapping forecast windows.

A full weight population costs at least eight bytes per coordinate per candidate. Start with a small readout or set explicit evaluation, memory and dimensionality limits. Multi-objective search uses repeated scalarization with an external archive. xLSTM implements sequential single-head sLSTM and mLSTM cells. See [implementation status](https://github.com/thieu1995/MetaRNN/blob/main/IMPLEMENTATION_STATUS.md) for verified combinations and [release readiness](https://github.com/thieu1995/MetaRNN/blob/main/RELEASE_READINESS.md) for measured results and open risks.

Run `mkdocs build --strict` to generate the API documentation. See [design](https://github.com/thieu1995/MetaRNN/blob/main/DESIGN.md), [roadmap](https://github.com/thieu1995/MetaRNN/blob/main/ROADMAP.md), [contributing](https://github.com/thieu1995/MetaRNN/blob/main/CONTRIBUTING.md) and [software citation](https://github.com/thieu1995/MetaRNN/blob/main/CITATION.cff). Use the repository URL in citations to distinguish this project from other software named MetaRNN.
