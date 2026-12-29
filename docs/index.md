# Getting started

MetaRNN exposes a common sequence estimator for supervised regression, classification and forecasting. A network produces raw outputs. A task adapter translates targets, labels and probabilities. Separate trainers handle backpropagation, MEALPY search and hybrid schedules.

## Installation

Use Python 3.10 or newer in a dedicated environment. Install the library from PyPI and verify the version in that interpreter.

```bash
python -m pip install metarnn
python -c "import metarnn; print(metarnn.__version__)"
```

To run the [guided examples](tutorials.md) from source, clone the repository and create a virtual environment.

```bash
git clone https://github.com/thieu1995/MetaRNN.git
cd MetaRNN
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

Use `.venv\Scripts\activate` on Windows. For a development checkout install `python -m pip install -e ".[dev,benchmark]"`. The wheel includes the Python library. The source archive adds tutorials, benchmarks and tests. The metadata permits minor and patch upgrades within the dependency families. Linux CI tests Python 3.10 through 3.14 on CPU. MEALPY also depends on pandas.

## First fit

```python
import numpy as np
from metarnn import GruClassifier

x = np.random.default_rng(8).normal(size=(64, 6, 2))
labels = np.where(x[:, -1, 0] > 0, "up", "down")
clf = GruClassifier(hidden_size=4, epochs=5, device="cpu", random_state=3)
clf.fit(x[:48], labels[:48])
print(clf.classes_, clf.predict_proba(x[48:50]))
print(clf.score(x[48:], labels[48:]))
```

The output columns follow `classes_`. A binary decision score is the log odds of the second class. For regression, the target rank controls whether a single output comes back as a vector or column. The [training guide](training.md) lists all task shapes.

## Choose a workflow

| Goal | Interface |
|---|---|
| Train recurrent features with gradients | `LstmRegressor`, `GruClassifier`, or a generic recurrent estimator |
| Fit a fixed reservoir | `EsnRegressor(readout="ridge")` |
| Search a small head without gradients | `MetaGruClassifier(optimization_strategy="partial_weights")` |
| Optimize an initialization and then fine-tune | `HybridLstmRegressor(optimization_strategy="initialization")` |
| Compare model configurations | `MetaheuristicSearchCV` |
| Optimize temporal lags on raw series | `TemporalSearch` |
| Study trade-offs | `MultiObjectiveSearch` |

Use [architecture options](architectures.md) for recurrence details and [the search guide](optimization.md) for computational limits. The [example catalog](https://github.com/thieu1995/MetaRNN/tree/main/examples) includes 29 offline programs. Follow the [guided experiments](tutorials.md#6-choose-a-mealpy-experiment) to compare MEALPY solvers, hybrid training costs and model selection decisions.

## Devices

Choose `device="cpu"`, `"cuda"`, `"cuda:0"`, `"mps"` or `"auto"`. Automatic selection prefers CUDA, then eligible Apple MPS, then CPU. Install the [PyTorch build appropriate to the machine](https://pytorch.org/get-started/locally/) first. Requesting an unavailable device raises an error. PyTorch 2.3 MPS aborted on the test host, so auto excludes it and explicit MPS requests require an upgrade. The tested MPS version is 2.16.0. No local CUDA hardware was available. Unsupported accelerator operations propagate their errors. Single-window CPU LSTM inference temporarily disables the oneDNN backend to work around an observed primitive failure. Ridge solving and reservoir spectral initialization run on CPU.

The [API reference](api.md), [reproducibility guide](benchmarks.md) and [FAQ](troubleshooting.md) cover extension points and operational limits.
