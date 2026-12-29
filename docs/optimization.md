# Optimization strategies

Run [all nine strategies](https://github.com/thieu1995/MetaRNN/blob/main/examples/strategies.py) or choose a [guided MEALPY experiment](tutorials.md#6-choose-a-mealpy-experiment). All search budgets are small by design. Fit on training data only, optimize validation performance and report an untouched test result.

## MEALPY adapter

`metarnn.optimization.optimizers()` discovers the installed classes. Use the class name, a dictionary with `name` and constructor options, a MEALPY instance or a zero-argument factory. An instance is reconstructed from its public parameters. Use a factory for nonstandard constructors. The adapter passes a fresh FloatVar problem, direction and seed to solve. Optimizers with special representation or population assumptions still need compatible domains and sizes.

```python
from mealpy import DE
from metarnn import MetaGruRegressor

model = MetaGruRegressor(
    hidden_size=4,
    optimizer=DE.OriginalDE(epoch=3, pop_size=8),
    optimization_strategy="full_weights",
    objective="RMSE",
    bounds={"head.*": (-2, 2), "*": (-1, 1)},
    random_state=31,
    search_options={
        "solver": {
            "max_evaluations": 32,
            "time_limit": 30,
            "max_dimensions": 5000,
            "memory_limit": 10000000,
        }
    },
)
```

Direct weight fitting and untrained initialization search minimize the configured PyTorch loss on the training partition by default. A holdout is used for reporting the winning validation loss. With positive `local_epochs`, the candidates first train on the training partition and are ranked on the supplied validation data, falling back to training data when validation is absent. `objective="accuracy"` maximizes the declared PerMetrics score. Unknown directions such as MBE require `objective_direction`. A callable receives aligned NumPy targets and predictions. Use `search_options={"metric_params": {"probability": True}}` for a custom probability metric, or pass PerMetrics options such as averaging. A nonnegative `regularizer(vector)` adds cost for minimization and subtracts it for maximization.

```python
import numpy as np
from metarnn import MetaLstmRegressor


def tail_error(y, pred):
    return np.quantile(np.abs(y - pred), 0.90)


robust = MetaLstmRegressor(
    objective=tail_error,
    objective_direction="min",
    optimization_strategy="partial_weights",
    selector="head",
    search_options={"regularizer": lambda v: 1e-4 * np.mean(v**2)},
)
```

## S01 and S02. Configuration and architecture search

`MetaheuristicSearchCV` decodes a unit cube into typed parameters. Each coordinate represents a continuous value, equal-width integer or category bin, or binary decision. Positive ranges can be interpolated in log space. A `when` mapping refers to previously declared fields. Inactive fields retain estimator defaults.

```python
from metarnn import RecurrentRegressor
from metarnn.model_selection import MetaheuristicSearchCV

space = {
    "architecture": ["rnn", "gru", ["gru", "lstm"]],
    "architecture_options": {
        "type": "categorical",
        "choices": [{"activation": "tanh"}, {"activation": "relu"}],
        "when": {"architecture": "rnn"},
    },
    "hidden_size": [4, 8, [6, 4]],
    "dropout": {"type": "float", "low": 0, "high": 0.3},
    "learning_rate": {"type": "float", "low": 1e-4, "high": 0.01, "log": True},
    "bidirectional": {"type": "binary"},
    "batch_size": {"type": "integer", "low": 8, "high": 32},
}
tuner = MetaheuristicSearchCV(
    RecurrentRegressor(epochs=10, device="cpu"),
    space,
    cv=3,
    optimizer={"name": "OriginalPSO", "epoch": 3, "pop_size": 8},
    constraints={"n_parameters": 10000, "model_size": 100000},
    scoring="neg_mean_squared_error",
    trial_epochs=2,
    promote=2,
    random_state=42,
)
```

Other valid dimensions include `num_layers`, `residual`, `layer_norm`, `pooling`, `head_size`, `dropout_position`, `weight_decay`, `optimizer`, `scheduler` and whole `architecture_options` dictionaries. With a pipeline use step-prefixed names. Use configurations that preserve the target shape.

A meta-device construction checks topology before fitting. The initial limits reject hidden widths above 8192 and explicit depths above 128. Further limits cover trainable scalar count, state bytes, a memory proxy (state, arrays and block outputs), complexity proxy (state scalar count × steps × sites), number of features, training seconds and mean warmed single-sample latency in seconds. Estimates omit workspace, optimizer state, backward storage and allocator overhead. Timing constraints are checked after training. Preflight uses fold-local transformed training features and labels, including on refit. Matrix-memory layers include an additional width-squared term per step in the memory and work estimates. Invalid model constructions and exceeded resources appear in `rejected_`. Other training errors propagate.

Each fold fits a fresh clone. The objective minimizes the negative mean sklearn score. `trial_epochs` shortens candidate training. Optional `promote=k` re-evaluates the k best single-objective trials at full fidelity in addition to the solver budget. The winner is refit on all supplied data. Choose a chronological splitter for temporal samples.

## S03 through S05. Initialization and parameter search

`ParameterCodec` stores selected tensor names, shapes and indices, with one coordinate per eligible scalar. It never selects reservoir buffers. Bounds can be global or shell patterns. The first matching non-default pattern wins. A selector accepts a prefix such as `blocks.0`, an exact name, glob, union list, role (`head`, `bias`, `input_weights`, `recurrent_weights`), mapping of names to boolean tensors or a predicate `(name, parameter)`. Native gates use `gate:i`, `gate:f`, `gate:g`, `gate:o` for LSTM and `gate:r`, `gate:z`, `gate:n` for GRU. The same gate syntax supports ConvLSTM (`ifgo`, including active peepholes), MinimalRNN (`u`), minGRU (`gz`), minLSTM (`gif`), sLSTM (`zoif`) and mLSTM (`qkvoif`). Each letter selects one gate or projection. For example, `gate:f` selects each applicable forget projection, including the scalar mLSTM gate. Use masks for third-party projections.

* **S03** uses a hybrid initialization stage. With zero local epochs the objective scores raw initial weights. Positive local epochs instead score a temporary trained copy. Final training starts from the winning initial vector. The `normal` parameterization searches a location and scale for a fixed normal draw. `subspace` searches signed offsets shared by random groups of coordinates, with dimension `rank`. Both clip expanded coordinates to bounds.
* **S04** uses `partial_weights` on a Meta estimator. Its default selector is the head. All excluded parameters remain fixed during search. Use hybrid pretraining when excluded parameters need gradient learning.
* **S05** uses `full_weights` and requires direct encoding without a selector. All trainable coordinates enter the population. A Meta estimator takes zero gradient steps. Explicit low-rank search instead uses strategy `subspace` with `search_options={"parameterization": "subspace", "rank": 4}`.

## S06. Hybrid schedules

`meta_optimizer` configures MEALPY and `gradient_optimizer` configures torch.optim. Each gradient stage resets optimizer state, uses the configured epochs and applies its own early stopping. Search and gradient histories distinguish stages.

| Strategy | Schedule |
|---|---|
| initialization | Search, then gradient training for the full epoch budget |
| hyperparameter | Cross-validated configuration search, then gradient refit. Supply search_space and CV settings in search_options. |
| refinement | Gradient pretraining followed by a selected or full parameter search |
| head | Pretrain all trainable weights, then freeze the encoder during readout search |
| alternating | Repeat gradient then search for the requested cycles, default two |
| blockwise | Gradient then search per selector in blocks. Default block selection skips fixed reservoirs. |
| local_refinement | Keep initial vectors in MEALPY, score independently trained copies and restore the exact winning trained state. No extra replay. |

A feasible pretrained vector participates in direct refinement as the first budgeted evaluation. Subspace refinement starts with a zero displacement. Pure weight search retains the ordinary MEALPY initialization. In the configuration schedule, an explicit `objective` becomes a higher-is-better scorer via its direction. Use either this or a sklearn `scoring` argument. The configuration schedule tunes hyperparameters. Only the weight schedules optimize network coordinates directly. In multi-stage runs `best_solution_` and `best_fitness_` describe the last completed search stage. Gradient updates after that stage can change the final score.

## S07. Feature selection

`FeatureSearch` appends one decision per feature or group. A half-threshold produces a binary mask. Highest remaining coordinates restore the minimum width. Disjoint groups must partition the features. The objective adds `sparsity_penalty × selected_fraction` to negative validation score. Use the fitted search object's predict method to apply `feature_mask_` automatically. `selected_features_` stores column indices. The mask is shared across time and spatial positions.

## S08. Temporal selection

`TemporalSearch` accepts raw series only. It can jointly search lookback, stride, explicit positive lag lists, feature masks and estimator settings. A lag list overrides regular spacing. Set `feature_selection=True` to add group decisions. Candidate scoring uses identical origins determined by the longest available history. Each training fold ends before the validation targets. The default horizon is fixed. Searching it requires an explicit `horizon_scorer` and a common comparison rule. See [forecasting](forecasting.md).

## S09. Multi-objective search

The [MEALPY guide](https://mealpy.readthedocs.io/en/latest/pages/general/advance_guide.html) documents scalarization. MetaRNN runs separate scalar problems and maintains an **external** archive over observed objective vectors. This gives an empirical approximation and offers no guarantee of recovering the entire front.

1. Supply an ordered `objectives` mapping, for example `{"RMSE": "min", "n_parameters": "min"}`. Metrics and the resource names above can be mixed. Invert signs for maximization internally.
2. Callable metrics can be objective keys with explicit directions. `FeatureSearch` and `TemporalSearch` also accept an objectives mapping. For weighted sums, normalize nonnegative weights to unit sum and divide signed deviations by positive `scales`. For `tchebycheff`, minimize the maximum weighted absolute deviation from a required ideal `reference`. Enter references in original units.
3. With `epsilon`, pass thresholds for all objectives after the first. Feasible primary costs are transformed monotonically into (−0.5, 0.5). Infeasible costs exceed one by the sum of scaled constraint violations. The final archive excludes infeasible rows. Supply multiple rows such as `epsilon=[[100], [200]]` to run one search per threshold vector. The archive retains solutions feasible under any row. Use `selection=0` to select the best feasible primary objective. A single vector uses the ordinary number of seeded runs.
4. Each weight row runs its own seeded search and receives its own solver budget. Defaults include uniform and single-objective weights. A dominates B when no objective worsens and one strictly improves. The archive keeps one entry per distinct non-dominated vector. Selection defaults to minimum normalized Euclidean distance to the observed ideal. An integer selects one objective. A callable takes archive records and returns a member.
5. Use `search.export(path)` for vectors, parameters, masks and histories. `visualization.pareto` plots any two objective columns. Use the same reference front, reference point and scales across comparisons.

## Budgets and execution

The weight adapter uses [functional_call](https://docs.pytorch.org/docs/2.12/generated/torch.func.functional_call.html) for isolated parameter replacements. Local training uses independent model copies. Only sequential `single` and population-synchronous `swarm` execution are exposed. Shared-model thread and process evaluation are rejected. Optional `vectorized=True` batches compatible swarm updates through vmap with a torch loss. The tested combination is minGRU with OriginalDE. Initial populations and algorithms that ask for individual candidates can still use scalar calls. Fused recurrent kernels may lack batching rules.

Use `fitness_batch_size` to bound inference batches and `fitness_samples` for a fixed seeded evaluation subset. The `solver` dictionary accepts `max_evaluations`, `time_limit` in seconds, MEALPY `termination`, `max_dimensions` (default 100000) and `memory_limit` in bytes. A warning starts above 10000 coordinates. Raw population storage is at least 8 × population × dimension bytes. Time limits are checked between calls. In-flight work finishes. Hybrid stages share search limits. Cached weight fitness uses exact vectors. Configuration `cache=True` reuses decoded configurations and counts solver requests separately from fitted candidates. Cache only deterministic scores. Timing objectives must remain uncached. `n_candidate_evaluations_` counts decoded candidate assessments including rejected configurations and promotions, `n_cache_hits_` counts decoded cache reuse and `n_inner_evaluations_` records direct weight calls inside fold fits and refitting.
