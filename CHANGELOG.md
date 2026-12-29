# 📝 MetaRNN changelog

[GitHub releases](https://github.com/thieu1995/MetaRNN/releases) · [PyPI history](https://pypi.org/project/metarnn/#history) · [Documentation](https://metarnn.readthedocs.io/en/latest/)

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
