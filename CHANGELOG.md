# 📝 MetaRNN changelog

[GitHub releases](https://github.com/thieu1995/MetaRNN/releases) · [PyPI history](https://pypi.org/project/metarnn/#history) · [Documentation](https://metarnn.readthedocs.io/en/latest/)

## 0.1.1 (2026-12-29)

MetaRNN 0.1.1 adds **24 standalone optimization examples** and a practical guide to choosing a model, solver and evaluation budget. The library now ships 29 offline examples in the source distribution.

### 🧬 11 examples for direct metaheuristic optimization

- [Compare DE, PSO and GWO](https://github.com/thieu1995/MetaRNN/blob/v0.1.1/examples/metaheuristics/compare_optimizers.py) on the same reservoir and validation split. Try optimizer instances, configuration dictionaries and factories.
- [Fit the readout of every encoder](https://github.com/thieu1995/MetaRNN/blob/v0.1.1/examples/metaheuristics/encoder_readouts.py), select xLSTM gates, train a spatial ConvLSTM head or minimize a custom error quantile with a weight penalty.
- Inspect how a low-dimensional search reduces the number of coordinates and how vectorized minGRU scoring compares with ordinary synchronous DE.

### 🔀 7 examples for hybrid training

Follow [one script per schedule](https://github.com/thieu1995/MetaRNN/tree/v0.1.1/examples/hybrid) for initialization, hyperparameter search and refitting, refinement, pretrained readouts, alternating stages, block-wise search and local refinement. The examples distinguish gradient updates from fitness calls and validation scores from test results.

### 🔍 6 examples for model selection

[Run a complete search](https://github.com/thieu1995/MetaRNN/tree/v0.1.1/examples/model_selection) with fold-local preprocessing, conditional architectures, grouped sensors, chronological windows, ESN settings or an accuracy–size Pareto front. The Pareto example exports both JSON and an SVG figure.

### 📚 Documentation and packaging

- The README now includes linked project badges, four runnable examples and a guide to the estimator families and optimization strategies.
- The source archive now includes the catalog and all 29 examples alongside the library and its public documentation. CI executes scripts in nested example directories. Release descriptions come from the matching changelog section.
- **Compatibility** — Existing 0.1.0 calls continue to work. Model equations, training behavior and dependency requirements are unchanged.

```bash
python -m pip install --upgrade metarnn==0.1.1
```

[📦 PyPI](https://pypi.org/project/metarnn/0.1.1/) · [📚 Guided examples](https://metarnn.readthedocs.io/en/latest/tutorials/) · [💻 All 29 scripts](https://github.com/thieu1995/MetaRNN/tree/v0.1.1/examples) · [🔎 Full comparison](https://github.com/thieu1995/MetaRNN/compare/v0.1.0...v0.1.1)

## 0.1.0 (2026-12-29)

MetaRNN brings gradient training, direct weight search and hybrid optimization to a common scikit-learn interface for recurrent regression, classification and forecasting.

### 🧠 Models and tasks

- Train **14 recurrent configurations** through **90 estimators**, including named classes such as `LstmRegressor`, `MetaGruClassifier` and `HybridBiLstmRegressor`.
- Use native RNN, LSTM and GRU layers, bidirectional and stacked networks, spatial ConvLSTM, fixed-reservoir ESN, IndRNN, MinimalRNN, xLSTM, minLSTM and minGRU.
- Fit scalar, multi-output and aligned sequence targets. Classifiers restore original labels and provide probabilities for binary, multiclass and multilabel tasks.

### 🧬 Optimization

- Search all trainable weights or select individual layers, gates, biases and readouts with MEALPY. Bound the number of evaluations, search dimensions and raw population memory.
- Choose among seven hybrid schedules, from optimized initialization to alternating stages and local refinement of individual candidates.
- Search hyperparameters, network structure, feature groups and temporal windows. Compare objectives through repeated scalarized searches and an external Pareto archive.

### 📈 Forecasting and evaluation

- Build sliding windows, generate direct and recursive forecasts and backtest with chronological splits. ConvLSTM keeps spatial axes intact for frame prediction.
- Evaluate with PerMetrics, track fitness and gradient updates, save fitted estimators and export experiment histories. The benchmark suite includes synthetic sequences, spatial prediction and a UCI HAR subset.

### 🔬 Compatibility and scope

Python 3.10+ with PyTorch, scikit-learn, MEALPY and PerMetrics. CPU and Apple MPS were exercised during development. NVIDIA CUDA and mixed precision still require hardware validation. xLSTM uses sequential single-head sLSTM and mLSTM cells.

```bash
python -m pip install metarnn==0.1.0
```

[📦 PyPI](https://pypi.org/project/metarnn/0.1.0/) · [💻 Versioned examples](https://github.com/thieu1995/MetaRNN/tree/v0.1.0/examples) · [📚 Documentation](https://metarnn.readthedocs.io/en/latest/) · [📊 Benchmark protocol](https://github.com/thieu1995/MetaRNN/blob/v0.1.0/docs/benchmarks.md)
