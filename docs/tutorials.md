# Guided examples

Start with a working Python environment and the [installation guide](index.md). Each example is a standalone program in the [examples directory](https://github.com/thieu1995/MetaRNN/tree/main/examples). Run the following from the repository root. The programs generate their own data, train small networks and print results. A PyPI installation provides the library. The links below point to the corresponding example source.

| Command | What to inspect |
|---|---|
| `python examples/quickstart.py` | [Labels, probabilities and fold scores](https://github.com/thieu1995/MetaRNN/blob/main/examples/quickstart.py) |
| `python examples/architectures.py` | [Inputs and readouts for every encoder](https://github.com/thieu1995/MetaRNN/blob/main/examples/architectures.py) |
| `python examples/forecasting.py` | [Rolling evaluation and future predictions](https://github.com/thieu1995/MetaRNN/blob/main/examples/forecasting.py) |
| `python examples/spatial.py` | [Prediction on a spatial grid](https://github.com/thieu1995/MetaRNN/blob/main/examples/spatial.py) |
| `python examples/strategies.py` | [Search, budgets and Pareto decisions](https://github.com/thieu1995/MetaRNN/blob/main/examples/strategies.py) |

## 1. Decide what a sample means

Suppose a machine reports two sensor readings every minute. You have 80 independent operating cycles of ten minutes each. A scalar target describes each whole cycle. The input has shape (80, 10, 2) and the response has shape (80,). The first axis can be subdivided because the cycles are independent. For segments extracted from one continuous recording, use the [chronological protocol](forecasting.md) instead.

```python
import numpy as np
from metarnn import GruRegressor
from metarnn.preprocessing import SequenceScaler

# Simulate one scalar per independent cycle. Keep 16 cycles for a final test.
rng = np.random.default_rng(23)
X = rng.normal(size=(80, 10, 2))
y = X[:, -1, 0] + 0.25 * X[:, :, 1].mean(axis=1)

# Fit preprocessing only on the optimization partition. The next 16 cycles
# select an epoch. The final 16 play no role in the choice.
scaler = SequenceScaler().fit(X[:48])
train = scaler.transform(X[:48])
validation = scaler.transform(X[48:64])
test = scaler.transform(X[64:])
model = GruRegressor(
    hidden_size=8,
    learning_rate=0.01,
    batch_size=12,
    epochs=12,
    patience=3,
    random_state=11,
    device="cpu",
    training_options={"metrics": ["MAE"], "clip_norm": 1.0},
)
model.fit(train, y[:48], validation_data=(validation, y[48:64]))
print("Best validation loss", min(row["val_loss"] for row in model.history_))
print("Test metrics", model.evaluate(test, y[64:], ["MAE", "RMSE", "R2"]))
assert model.predict(test).shape == (16,)
```

Each epoch contains four optimizer updates. Validation loss selects the restored weights. The last history entry may therefore describe a different epoch from the returned model. MAE and RMSE are in target units. An R² below zero means that the predictions have greater squared error than a constant equal to the evaluation-set mean.

## 2. Interpret probabilities and thresholds

For a separate classification experiment, define an alarm when the response crosses a threshold. The estimator sorts the labels during fitting. A probability column refers to its entry in `classes_`. To change the decision rule for a specific label, find the column explicitly.

```python
from metarnn import GruClassifier

# Class names are strings. "alarm" need not be the second class.
labels = np.where(y > 0.0, "alarm", "normal")
classifier = GruClassifier(epochs=4, device="cpu", random_state=12)
classifier.fit(train, labels[:48])
column = np.flatnonzero(classifier.classes_ == "alarm").item()
alarm_probability = classifier.predict_proba(validation)[:, column]
print("Alarms on validation data", (alarm_probability >= 0.7).sum())
```

Choose the threshold using validation costs and class balance. Report the fixed decision rule on an untouched test partition. Independent multilabel probabilities use one sigmoid per label. They can sum to more than one.

## 3. Allocate a search budget

A GRU with input width two and hidden width four has three gates. With two bias vectors this gives 3 × 4 × (2 + 4 + 2) = 96 recurrent parameters. A scalar linear readout adds five. The next example restricts a population to those five coordinates.

```python
from metarnn import MetaGruRegressor

# Keep all encoder coordinates fixed during direct readout optimization.
head = MetaGruRegressor(
    hidden_size=4,
    optimizer={"name": "OriginalDE", "epoch": 2, "pop_size": 6},
    optimization_strategy="partial_weights",
    selector="head",
    objective="MAE",
    search_options={"solver": {"max_evaluations": 18}},
    random_state=8,
    device="cpu",
)
head.fit(train, y[:48], validation_data=(validation, y[48:64]))
assert head.n_parameters_ == 101 and head.best_solution_.size == 5
assert head.n_gradient_updates_ == 0
print("Training MAE", head.best_fitness_, "calls", head.n_function_evaluations_)
```

The fixed encoder above starts from random weights. To learn features first, choose `HybridGruRegressor(optimization_strategy="head")`. A hybrid stage adds training work and its incumbent counts against the fitness budget. Inspect [the strategy guide](optimization.md) for how validation enters each schedule.

## 4. Save enough to repeat inference

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from metarnn import load_model
import joblib

# Save the fitted scaler beside the model so a new raw cycle receives the
# same transformation. A manifest is readable without loading either file.
with TemporaryDirectory() as folder:
    root = Path(folder)
    model.save(root / "model.joblib")
    joblib.dump(scaler, root / "scaler.joblib")
    model.export(root / "run.json")
    restored = load_model(root / "model.joblib", device="cpu")
    transform = joblib.load(root / "scaler.joblib")
    prediction = restored.predict(transform.transform(X[64:]))
    np.testing.assert_allclose(prediction, model.predict(test), atol=1e-6)
```

Load only trusted artifacts. Joblib can execute code during deserialization. Record the feature order, units, training split and software versions along with these files. A checkpoint contains weights. Full estimator persistence also includes target metadata, label encoding and network configuration. A warm start creates a fresh optimizer.

## 5. Adapt the examples

* For several outputs, pass an array of shape (samples, outputs). A column target remains a column after prediction.
* For an aligned output at every observed time, select `pooling="sequence"` and supply targets with matching time length. Use valid lengths or right-padded masks for unequal lengths.
* For a future value, choose a prediction origin and build windows using positive lags. Never include a target timestamp in its input window.
* For images, maintain the axes (samples, time, channels, height, width). Use the spatial example to check the order of leads and output channels.
* To report a research comparison, start with the [benchmark protocol](benchmarks.md). Record seeds, elapsed time, objective calls, updates and processed samples for every method.

## 6. Choose a MEALPY experiment

The [complete example catalog](https://github.com/thieu1995/MetaRNN/tree/main/examples) links 29 independent programs. Each uses local synthetic data, fixed seeds and a small CPU budget. Start with the decision you want the optimizer to make.

| Question | Run from the repository root | What to compare |
|---|---|---|
| Which optimizer should fit my readout? | [`python examples/metaheuristics/compare_optimizers.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/compare_optimizers.py) | Validation log loss for DE, PSO and GWO on a common ESN reservoir |
| Can I restrict search to particular gates? | [`python examples/metaheuristics/xlstm_gate_search.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/metaheuristics/xlstm_gate_search.py) | Names and sizes of the selected parameters |
| How does refinement change training error? | [`python examples/hybrid/refine_gru.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/hybrid/refine_gru.py) | Fitness of the initial network and the best solution after refinement |
| Can I afford to train every proposal? | [`python examples/hybrid/local_refinement.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/hybrid/local_refinement.py) | Total gradient updates, validation MAE and held-out MAE |
| Which sensors should I keep? | [`python examples/model_selection/grouped_features.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/grouped_features.py) | Selected channels, hidden width and test balanced accuracy |
| How much history is useful? | [`python examples/model_selection/temporal_search.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/temporal_search.py) | Selected lookback, channels and error over the two forecast leads |
| Is a larger classifier worthwhile? | [`python examples/model_selection/pareto_classifier.py`](https://github.com/thieu1995/MetaRNN/blob/main/examples/model_selection/pareto_classifier.py) | Validation accuracy against parameter count for every retained solution |

### Read a solver comparison

The optimizer comparison splits 80 sequences into 48 for fitting, 16 for choosing the solver and 16 for the final test. It clones the same estimator for each run and caps each search at 32 objective calls. The lowest validation log loss selects the solver. A fresh estimator then fits all 64 development samples. The last line reports performance on the 16 untouched samples. To add a solver, extend the `solvers` dictionary and check its minimum population size and parameter requirements.

### Interpret the cost of a hybrid schedule

In local refinement, each evaluation trains a copy on 48 examples with a batch size of 16 for two epochs. That costs six gradient updates per evaluated proposal. A limit of 12 calls therefore allows up to 72 updates. The selected `best_solution_` contains the starting coordinates. The fitted `model_` contains the trained weights. The example checks that evaluating this fitted model reproduces the validation fitness.

### Move to your own time series

In the temporal search example, replace the generated series with rows sorted from oldest to newest. Keep the final two observations aside before fitting. The search receives raw rows so it can vary the lookback and stride without changing the evaluation dates. For repeated forecast origins, follow the [walk-forward protocol](forecasting.md). For accuracy and size objectives, the Pareto example writes an SVG and JSON in a temporary directory. Choose a persistent output folder to retain those files.
