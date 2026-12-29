# 💻 MetaRNN examples

All 29 programs run independently on CPU with synthetic data. After installing the package, run a file from the repository root. Each program explains its inputs, the weights or settings it can change and the results to inspect.

```bash
python -m pip install -e .
python examples/metaheuristics/de_gru_regression.py
python examples/hybrid/pretrain_classifier.py
python examples/model_selection/temporal_search.py
```

## Which example should I use?

- **I want to use a MEALPY optimizer.** Start with [a small GRU](metaheuristics/de_gru_regression.py). Compare the size of the search vector with the number of fitness calls. Then [compare three optimizers](metaheuristics/compare_optimizers.py) under one budget.
- **My network has too many weights.** [Fit a readout](metaheuristics/pso_lstm_classification.py) on fixed features, [learn the features with Adam first](hybrid/pretrain_classifier.py) or [reduce the search dimension](metaheuristics/subspace_regression.py).
- **I want to choose an architecture or a window.** Use [cross-validation](model_selection/architecture_search.py) for independent samples. For a continuous series, compare [windows on the same chronological validation periods](model_selection/temporal_search.py).

Use the small example budgets to understand the API. For a study, repeat trials across seeds and record objective evaluations, gradient updates, processed samples and elapsed time. Follow the [benchmark guide](https://metarnn.readthedocs.io/en/latest/benchmarks/) for comparisons.

## Start here

| Run this file | What you will learn |
|---|---|
| [`quickstart.py`](quickstart.py) | Gradient regression, classification and cross-validation with fold-local scaling. |
| [`architectures.py`](architectures.py) | Fit each encoder once, including spatial inputs and mixed s/m memory. |
| [`forecasting.py`](forecasting.py) | Rolling-origin validation and a recursive multivariate forecast. |
| [`spatial.py`](spatial.py) | Predict two future frames directly and inspect the error at each lead. |
| [`strategies.py`](strategies.py) | Exercise S01 through S09 on bounded, offline problems. |

## Direct metaheuristic training

| Run this file | What you will learn |
|---|---|
| [`de_gru_regression.py`](metaheuristics/de_gru_regression.py) | Fit every GRU weight with Differential Evolution and inspect the evaluation budget. |
| [`pso_lstm_classification.py`](metaheuristics/pso_lstm_classification.py) | Fit a binary LSTM readout with particle swarm optimization. |
| [`compare_optimizers.py`](metaheuristics/compare_optimizers.py) | Compare three MEALPY optimizers with the same readout and fitness budget. |
| [`gwo_esn_readout.py`](metaheuristics/gwo_esn_readout.py) | Compare ridge regression and Grey Wolf Optimization on the same fixed ESN. |
| [`bigru_multiclass.py`](metaheuristics/bigru_multiclass.py) | Maximize macro F1 for three classes with a bidirectional GRU. |
| [`convlstm_frames.py`](metaheuristics/convlstm_frames.py) | Tune a spatial ConvLSTM readout with PSO and forecast a future frame. |
| [`encoder_readouts.py`](metaheuristics/encoder_readouts.py) | Apply one PSO readout strategy to every built-in encoder. |
| [`xlstm_gate_search.py`](metaheuristics/xlstm_gate_search.py) | Use a named selector to tune only xLSTM forget gates and the output head. |
| [`custom_objective.py`](metaheuristics/custom_objective.py) | Penalize large errors and weight magnitude with a custom objective. |
| [`subspace_regression.py`](metaheuristics/subspace_regression.py) | Search a low-dimensional subspace of a heterogeneous recurrent network. |
| [`vectorized_mingru.py`](metaheuristics/vectorized_mingru.py) | Compare scalar and vectorized DE fitness for a minGRU. |

## Hybrid training

| Run this file | What you will learn |
|---|---|
| [`initialize_lstm.py`](hybrid/initialize_lstm.py) | Choose an LSTM initialization with PSO, then fine-tune using AdamW. |
| [`tune_then_fit.py`](hybrid/tune_then_fit.py) | Tune classifier hyperparameters with PSO and refit using the best settings. |
| [`refine_gru.py`](hybrid/refine_gru.py) | Refine a pretrained GRU and compare the search against its starting weights. |
| [`pretrain_classifier.py`](hybrid/pretrain_classifier.py) | Learn bidirectional features with Adam and fit the classification head with DE. |
| [`alternating_mingru.py`](hybrid/alternating_mingru.py) | Alternate gradient updates and PSO on a minGRU readout. |
| [`blockwise_stack.py`](hybrid/blockwise_stack.py) | Optimize a mixed stack one block at a time for multilabel classification. |
| [`local_refinement.py`](hybrid/local_refinement.py) | Rank short gradient-trained copies and restore the exact validation winner. |

## Model selection

| Run this file | What you will learn |
|---|---|
| [`pipeline_search.py`](model_selection/pipeline_search.py) | Tune an LSTM inside a fold-local scikit-learn pipeline. |
| [`architecture_search.py`](model_selection/architecture_search.py) | Search cell types, conditional activations and topology under a size limit. |
| [`esn_hyperparameters.py`](model_selection/esn_hyperparameters.py) | Tune a reservoir and its ridge penalty on a one-step forecasting task. |
| [`grouped_features.py`](model_selection/grouped_features.py) | Select paired sensors and hidden width jointly for classification. |
| [`temporal_search.py`](model_selection/temporal_search.py) | Choose lookback, sampling stride and input channels on a chronological grid. |
| [`pareto_classifier.py`](model_selection/pareto_classifier.py) | Trade classification accuracy against model size and save the observed front. |
