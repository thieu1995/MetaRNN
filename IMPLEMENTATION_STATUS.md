# MetaRNN implementation ledger

Snapshot for 0.1.0 on 2026-12-29. The statuses are NOT_STARTED, IN_PROGRESS, IMPLEMENTED, TESTED, VERIFIED and BLOCKED. TESTED means relevant checks ran. VERIFIED requires an explicit independent comparison or an inspected artifact within the scope stated. A tested sample does not certify all parameter settings or hardware.

The local audit ran on an Apple M4 Pro with 24 GB of unified memory and macOS 27.3.1. Python 3.12.13 with torch 2.16.0 passed 359 tests, including 42 MPS cases. One CUDA check skipped. Coverage reached 94.42%. Python 3.10, 3.11, 3.13 and 3.14 each passed 317 non-accelerator cases. [Release evidence](RELEASE_READINESS.md) records the precise ranges tested and the benchmark data.

## Architecture and strategy compatibility

T means supported with an executed smoke case. U means unverified on this host. X means unsupported by this workflow. A dash means the combination does not apply. R and C are regression and classification. F is a forward forecast. G, M and H are gradient, pure metaheuristic and hybrid training. S01–S09 are identified below.

| ID | Encoder | R | C | F | G | M | H | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | CPU | CUDA | MPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A01 | RNN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A02 | LSTM | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A03 | GRU | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A04 | BiRNN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A05 | BiLSTM | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A06 | BiGRU | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A07 | Stacked RNN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A08 | ConvLSTM | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A09 | ESN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A10 | IndRNN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A11 | MinimalRNN | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A12 | xLSTM | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A13 | minLSTM | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |
| A14 | minGRU | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | T | U | T |

Each column records separate evidence. The table does not assert a full cross-product of every objective, task, device and solver. ConvLSTM has next-frame, recursive and direct multi-output evidence. TemporalSearch accepts raw 1D, 2D and (time, channels, height, width) arrays. ESN weight training targets eligible trainable tensors. The fixed reservoir itself is excluded. S02 includes width and pooling search for every encoder. MPS here means float32 on torch 2.16.0 for direct regression with all three training families. PyTorch 2.3 MPS is explicitly unsupported after a native abort. Mixed precision on CPU/MPS is X. Ridge outside ESN is X. Class probabilities for regressors are inapplicable.

## Encoder evidence

All rows use `metarnn/architectures/__init__.py` (stack) or `metarnn/architectures/cells.py` (cells). All run through `tests/test_architectures.py`, `tests/test_matrix.py` and `tests/test_strategy_matrix.py`. Custom cell equations are checked in `tests/test_cells.py`. See [the scientific references and equations](docs/architectures.md). Remaining work across all rows includes CUDA and larger stress profiles.

| ID | Status | Source | Reference or implementation | Scope and remaining limits |
|---|---|---|---|---|
| A01 RNN | TESTED | stack | PyTorch RNN | tanh or ReLU |
| A02 LSTM | TESTED | stack | PyTorch LSTM | CPU single-window fallback |
| A03 GRU | TESTED | stack | PyTorch GRU | PyTorch gate convention |
| A04 BiRNN | TESTED | stack | RNN + two directions | Requires full observed window |
| A05 BiLSTM | TESTED | stack | LSTM + two directions | No causal per-time inference |
| A06 BiGRU | TESTED | stack | GRU + two directions | No causal per-time inference |
| A07 Stacked RNN | TESTED | stack | RNN + depth | At least two layers |
| A08 ConvLSTM | TESTED | cells | Shi et al. 2015 | 5D windows or raw 4D frame sequences |
| A09 ESN | TESTED | cells | Jaeger 2001 | Readout only for a fixed reservoir |
| A10 IndRNN | TESTED | cells | Li et al. 2018 | Effective recurrent coefficients clipped |
| A11 MinimalRNN | TESTED | cells | Chen 2017 | Tanh latent encoder |
| A12 xLSTM | VERIFIED (cell comparison) | cells | Beck et al. 2024 | Single-head cell kernels, sequential |
| A13 minLSTM | TESTED | cells | Feng et al. 2024 | Sequential normalized gates |
| A14 minGRU | TESTED | cells | Feng et al. 2024 | Sequential linear proposal |

The xLSTM comparison script checks float64 values and input gradients against NX-AI xlstm 2.0.6. Complete upstream language-model blocks are outside the implemented variant. The minLSTM and minGRU fast parallel scans are not implemented.

## Estimator families

The single constructor, fitted task state and generated names live in `metarnn/models.py`, `metarnn/tasks.py` and `metarnn/__init__.pyi`. Each row represents a generic estimator plus 14 convenient constructors. All 90 were exercised with cloning, parameter updates, training, prediction, repeated fits, serialization, pipelines and two-fold CV. `tests/test_distribution.py` also compares typed exports against the registry.

| Family | Status | Trainer | Evidence | Remaining limitation |
|---|---|---|---|---|
| RecurrentRegressor | TESTED | training.py | test_training, test_matrix | Sequence outputs align to observed length |
| RecurrentClassifier | TESTED | training.py | test_training, test_matrix | Sample-level labels |
| MetaRecurrentRegressor | TESTED | optimization/weights.py | test_optimization, test_matrix | Direct search cost scales with dimension |
| MetaRecurrentClassifier | TESTED | optimization/weights.py | test_extended, test_matrix | Some probability metrics require all classes per fold |
| HybridRecurrentRegressor | TESTED | training.py and weights.py | test_extended, test_matrix | Optimizers restart between stages |
| HybridRecurrentClassifier | TESTED | training.py and weights.py | test_matrix | Separate calibration may be required |

## Optimization strategies

Files are relative to `metarnn/optimization`. Test stems are relative to `tests` and have a .py suffix. All applicable rows also have architecture coverage in test_matrix or test_strategy_matrix.

| ID | Status | Source | Evidence | Remaining work and limits |
|---|---|---|---|---|
| S01 Hyperparameters | TESTED | space, search | test_search, test_extended | CV refit, low fidelity and promotion. Dense data only |
| S02 Architecture | TESTED | space, search | test_search, test_invariants | Meta-device preflight. Work and memory limits are proxies |
| S03 Initialization | TESTED | weights, parameters | test_optimization, test_extended | Initial loss or isolated short training. Named native and custom gates in test_audit_science |
| S04 Partial weights | TESTED | parameters, weights | test_core, test_optimization | Use explicit masks for third-party projections |
| S05 Full weights | TESTED | parameters, adapter, weights | test_optimization, test_invariants | User must budget high-dimensional searches |
| S06 Hybrid | TESTED | weights, search and ../models.py | test_optimization, test_extended | Seven schedules. Local refinement restores the winning copy. S03 keeps the initial vector |
| S07 Features | TESTED | search | test_search | Disjoint groups and one shared channel mask |
| S08 Temporal windows | TESTED | search and ../forecasting.py | test_search, test_invariants | Regular grid. Horizon comparison needs an explicit scorer |
| S09 Multiple objectives | TESTED | search, pareto | test_search, test_invariants, benchmarks/pareto.py | Repeated scalarization and external archive. No native Pareto evolution |

[MEALPY scalarization](https://mealpy.readthedocs.io/en/latest/pages/general/advance_guide.html) and the installed Target implementation informed S09. See [strategy definitions](docs/optimization.md). The adapter supports scalar MEALPY optimizers with compatible bounds and constructor semantics. DE and PSO were run. Complete algorithm-by-algorithm coverage remains open.

## Supporting capabilities and phase history

| Phase | Status | Components | Evidence | Remaining work |
|---|---|---|---|---|
| 0 | VERIFIED | DESIGN.md, ROADMAP.md, AGENTS.md | Eight local checkouts, PyPI and installed API probes | Recheck project name before publication |
| 1 | TESTED | runtime, metrics, parameters | test_core, test_extended | Verify rare metric argument combinations separately |
| 2–3 | TESTED | architectures | Encoder table and scripts/check_xlstm.py | Long sequences and larger grids |
| 4 | TESTED | training, tasks, models | test_training, test_invariants | Checkpoint restores weights only |
| 5–7 | TESTED | optimization | S01–S09 table | Process and thread solver modes excluded |
| 8 | TESTED | preprocessing, forecasting, model_selection | test_data, test_search | No calendar inference or missing timestamp repair |
| 9 | TESTED | performance safeguards, functional evaluation, sklearn integration | test_optimization, test_matrix, test_strategy_matrix | vmap tested on minGRU with DE. Generic 2D sklearn checks skip these tags |
| 9 | BLOCKED | CUDA and AMP | No local CUDA device | Run accelerator matrix on NVIDIA hardware and validate AMP separately |
| 10 | TESTED | docs, examples, visualization | Strict MkDocs, test_distribution, test_examples, test_plots | Additional user studies and tutorials |
| 10 | TESTED | benchmarks, results and statistical helpers | test_benchmarks, 90 task runs and six Pareto searches | Larger sample sizes and external replication |
| 11 | VERIFIED (local artifacts) | pyproject.toml, MANIFEST.in, workflows | Local build, strict Twine checks, byte comparison and isolated wheel fits on Python 3.11 and 3.13 | [Linux CI passed on the release branch](https://github.com/thieu1995/MetaRNN/actions/runs/52587261074). Tag checks run independently |

## Audit of the original specification

| Status | Areas and files | Regression evidence |
|---|---|---|
| TESTED | S03–S06, training.py, tasks.py and models.py | test_audit_training checks direct fitting against the training set, exact local winner, feasible incumbent, HPO reset, weighted logit losses, multilabel ridge and warm starts |
| TESTED | architectures/cells.py, metrics.py, runtime.py and optimization/parameters.py | test_audit_science covers mLSTM underflow recovery, custom gates, masks, in-sample MASE and global multiclass agreement |
| TESTED | preprocessing.py, forecasting.py, optimization/search.py | test_audit_search covers nested holdout gaps, transformed input sizes, spatial windows, optional horizon scoring, cache and unsafe indices |
| TESTED | metrics.py, training.py, optimization/adapter.py and search.py | test_audit_contracts covers all 118 available metric codes, scheduler timing, complete MEALPY generations, multiple epsilon thresholds and export |
| VERIFIED | CITATION.cff, LICENSE, docs/requirements.txt and .readthedocs.yaml | CFF 1.2.0 schema validation and strict local build in an isolated docs environment |
| BLOCKED | CUDA mixed precision | test_audit_training includes a conditional CUDA AMP check. No NVIDIA device is available here |

## Remote validation

The [release branch workflow](https://github.com/thieu1995/MetaRNN/actions/runs/52587261074) completed successfully at `d00a9e1`. It covered the Linux CPU jobs on Python 3.10 through 3.14 and the separate distribution job. Hosted documentation and publication have separate service records.

## Next verification

The exact next hardware task is to run `pytest -m accelerator` on a CUDA host, verify the finite-gradient CUDA AMP case and record device, driver, torch and CUDA versions. Remote results are tracked by [GitHub Actions](https://github.com/thieu1995/MetaRNN/actions) and [Read the Docs](https://readthedocs.org/projects/metarnn/). [Release evidence](RELEASE_READINESS.md) separates completed measurements from planned research.
