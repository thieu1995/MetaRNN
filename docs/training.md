# Training and evaluation

## Tensor contracts

| Task | Target y | Output |
|---|---|---|
| Sequence regression | (N,) or (N,D) | Input target rank preserved |
| Aligned regression with `pooling="sequence"` | (N,T) or (N,T,D) | Output at each valid step |
| Spatial regression with `spatial_output=True` | (N,D,H,W) or (N,T,D,H,W) | Dense maps on the original grid |
| Binary or multiclass classification | (N,) labels | Original labels, probabilities (N,K) |
| Multilabel classification | (N,K) binary indicator | Indicators and independent probabilities (N,K) |

Input features are finite float32 arrays or tensors of shape (N,T,F). ConvLSTM uses (N,T,C,H,W). Pass independent sample lengths through `fit`, `predict`, `score` and `evaluate` using `lengths=`. A right-padded boolean validity matrix is also accepted. Only valid values need to be finite. Estimator checks replace masked input and aligned target padding with zero. Sequence losses and metrics remove padding. Sequence-to-sequence outputs align with observed inputs. Keep the model unidirectional for causal per-time predictions.

```python
import numpy as np
from metarnn import GruRegressor
from metarnn.preprocessing import pad_sequences

x, lengths, mask = pad_sequences([np.ones((4, 2)), np.zeros((6, 2))])
model = GruRegressor(pooling="sequence", epochs=2, device="cpu")
model.fit(x, x[:, :, 0], lengths=lengths)
print(model.predict(x, lengths=mask).shape)
```

## Shared gradient engine

`optimizer` accepts a PyTorch optimizer class or its case-sensitive torch.optim name. The default is Adam. Every fit recreates the optimizer, scheduler and histories. Warm starts load compatible network weights only. Set `training_options["optimizer_params"]` for optimizer-specific keyword arguments. The engine counts outer updates, and counts samples seen again by LBFGS closures. LBFGS uses a fresh closure per minibatch. Choose a full batch for conventional deterministic optimization. Avoid dropout, clipping, AMP, accumulation and weight decay with it.

```python
from metarnn import LstmRegressor


def stop_if_solved(estimator, row):
    return row.get("val_loss", 1.0) < 0.001


reg = LstmRegressor(
    optimizer="AdamW",
    weight_decay=1e-4,
    learning_rate=0.003,
    batch_size=16,
    epochs=50,
    patience=5,
    validation_fraction=0.2,
    scheduler={"name": "ReduceLROnPlateau", "patience": 2},
    callbacks=[stop_if_solved],
    random_state=7,
    training_options={
        "accumulation": 2,
        "clip_norm": 1.0,
        "metrics": ["MAE"],
        "restore_best": True,
        "min_delta": 1e-5,
    },
)
```

The validation fraction reserves the tail before shuffling. For multi-step time series supply explicit disjoint targets in `validation_data=(X_val, y_val)`, optionally followed by validation lengths. Use a separate holdout test. The engine restores the lowest validation loss by default when validation is present. With patience alone it monitors training loss. A truthy callback stops the current stage. The `checkpoint` path receives the best gradient stage weights. Weight searches and ridge write the final fitted state, so a hybrid checkpoint includes refinement. Scheduler factories receive the optimizer. OneCycleLR and CyclicLR advance on optimizer updates, including the last partially accumulated group. Configure their schedules using the actual number of updates. Other schedulers advance once per epoch. ReduceLROnPlateau receives the monitored loss.

Training tensors reside on the selected device. Mini-batches index the resident tensor. `shuffle=False` in training options preserves ordering. `amp=True` requests CUDA mixed precision with gradient scaling. Unscaled gradients can be clipped with `clip_value` or `clip_norm`. The separate seeded CPU `data_loader` utility supports worker processes for custom workflows. The built-in engine expects partitions to fit in device memory.

## Losses and decisions

Use `mse`, `mae`, `huber`, `smooth_l1` or a callable returning one differentiable scalar. The callable receives raw network output and a shape-aligned target. Binary BCE uses one logit and float targets of shape (N,1). An explicit `cross_entropy` or `torch.nn.CrossEntropyLoss` selects two logits for binary tasks. Multiclass defaults to cross entropy with integer indices. Multilabel targets use BCE. Focal loss multiplies the weighted unreduced logit loss by (1 − probability of the true class)².

Supply `class_weight` as a positive vector or dictionary keyed by original class. Weighted cross entropy divides by the sum of observed class weights over the entire update, including uneven accumulation batches, following [PyTorch’s mean reduction](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html). Configure weights on a custom loss itself. Multilabel weights scale positive terms per label. Binary and multilabel decisions use `threshold` (default 0.5). Multiclass prediction uses argmax. Multilabel probability columns need not sum to one. All fitted labels come from the training fold.

## PerMetrics and sklearn scoring

`score` gives uniform-average R² or classification accuracy, including exact subset accuracy for multilabel targets. `evaluate` uses PerMetrics 2.2. The adapter resolves names against the installed SUPPORT dictionaries, dispatches probability and score metrics separately and averages output components. It rejects nonfinite values. A metric can still be mathematically undefined for a small or single-class partition. Default multiclass MCC and Cohen’s kappa use sklearn’s global confusion-matrix definitions. Set an explicit `average` to request PerMetrics one-vs-rest aggregation. Precision, recall and F1 default to macro averaging for multiclass labels. Probability inputs are checked for range and single-label normalization.

```python
from metarnn.metrics import available_metrics, evaluate_metrics

print(available_metrics("classification"))
print(
    evaluate_metrics(
        [0, 1, 1], [0, 1, 0], {"accuracy": {}, "F1": {"average": "macro"}}, task="classification"
    )
)
```

Examples include MAE, MSE, RMSE, R2, EVS, MAPE, SMAPE, MASE, NSE and KGE. Classification aliases include accuracy, balanced_accuracy, precision, recall, specificity, F1, MCC, cohens_kappa, ROC-AUC and log_loss. Labels passed to estimator metrics are encoded indices. PerMetrics is used for reporting and scalar search. Backpropagation uses PyTorch losses.

For forecasting, use the [in-sample seasonal naive error](https://otexts.com/fpp3/accuracy.html) as the MASE denominator. Pass only the corresponding training history. This dispatches to PerMetrics ForecastingMetric with the chosen season length. A constant history gives an undefined scale. A bare `"MASE"` retains the PerMetrics RegressionMetric convention using differences within the evaluated targets. Do not compare the two conventions.

```python
scaled = evaluate_metrics(
    [10.0, 11.0, 17.0],
    [12.0, 13.0, 19.0],
    {"MASE": {"y_train": np.arange(0, 20, 2.0), "m": 2}},
)
assert scaled["MASE"] == 0.5
```

## Scikit-learn integration

Mixins precede BaseEstimator. Constructor values are stored unchanged. Network creation, class encoding and device allocation happen in fit. Use `clone`, `Pipeline`, `GridSearchCV`, `RandomizedSearchCV`, `cross_validate` and appropriate splitters as shown in the examples. The 3D tag excludes generic two-dimensional estimator checks. sklearn has no dedicated five-dimensional tag. The integration suite tests the actual ranks. Use the sequence transformers in [forecasting](forecasting.md). Reserve validation sets before fitting any external transformer. The MetaRNN searches and backtest helper split the inner validation set before fitting pipeline transformers. For a standalone sklearn pipeline with a MetaRNN final step, use `metarnn.preprocessing.fit_partition(pipeline, X, y, gap=0)` on a fresh pipeline. Set the gap to the number of origins needed to keep training targets disjoint. Ordinary `Pipeline.fit` fits the scaler before it calls the model.
