# MetaRNN 0.1.0 release readiness

**First release audit, 2026-12-29.** This report records local evidence. Check the [CI runs](https://github.com/thieu1995/MetaRNN/actions/workflows/ci.yml), [release workflow](https://github.com/thieu1995/MetaRNN/actions/workflows/release.yml) and [PyPI files](https://pypi.org/project/metarnn/0.1.0/#files) for external delivery status. The first scientific software paper is proposed. It has no assigned DOI here.

## Scope delivered

* The [public interface](README.md) has six generic regression and classification estimators plus 84 named constructors. Each of 14 recurrent configurations can be trained using gradients, MEALPY weights or a hybrid schedule. API stubs expose the dynamically generated constructors to editors.
* The [architecture guide](docs/architectures.md) specifies PyTorch RNN, LSTM, GRU, three bidirectional configurations, stacked RNN, spatial ConvLSTM, fixed-reservoir ESN, IndRNN, MinimalRNN, single-head sLSTM and mLSTM under xLSTM, minLSTM and minGRU. ESN supports ridge, gradient and direct readout search.
* All [nine strategy interfaces](docs/optimization.md) were exercised. They cover configuration, architecture, initialization, partial weights, full weights, seven hybrid schedules, features, temporal windows and external scalarized multi-objective search. The scalar solver is MEALPY. The archive is maintained by MetaRNN.
* The library includes sequence-aware preprocessing, chronological validation, direct, multi-output and recursive forecasting, PerMetrics evaluation, plotting, scoped randomness, CPU state-dictionary persistence, experiment manifests and benchmark runners.

See [implementation evidence](IMPLEMENTATION_STATUS.md) for per-component files and limitations, and [design decisions](DESIGN.md) for upstream snapshots and package-name checks.

## Local validation

The host was a MacBook Pro with an Apple M4 Pro, 14 CPU cores, 24 GB unified memory and macOS 27.3.1 arm64. The main interpreter was CPython 3.12.13. All configurations used the PyPI releases MEALPY 3.1.0 and PerMetrics 2.2.0. The tested dependency combinations below are samples of the ranges declared in pyproject.toml.

| Python | PyTorch | NumPy | SciPy | sklearn | Matplotlib | Joblib | Passed |
|---|---|---|---|---|---|---|---|
| 3.10.20 | 2.3.1 | 1.26.4 | 1.11.4 | 1.6.1 | 3.8.4 | 1.3.2 | 317 non-accelerator |
| 3.11.15 | 2.16.0 | 2.4.6 | 1.17.1 | 1.9.1 | 3.11.2 | 1.6.0 | 317 non-accelerator |
| 3.12.13 | 2.16.0 | 2.6.0 | 1.18.1 | 1.10.0 | 3.11.2 | 1.6.0 | 359 including 42 MPS, 1 CUDA skip |
| 3.13.14 | 2.16.0 | 2.6.0 | 1.18.1 | 1.10.0 | 3.11.2 | 1.6.0 | 317 non-accelerator |
| 3.14.6 | 2.16.0 | 2.6.0 | 1.18.1 | 1.10.0 | 3.11.2 | 1.6.0 | 317 non-accelerator |

The 3.12 suite achieved **94.42% statement coverage**, 2080 of 2203 statements. Core models reached 96%, custom cells 100%, the gradient engine 95%, optimization modules 90–100% as rounded by Coverage.py, and forecasting 93%. The fast CPU selection passed 172 tests. The 42 standalone MPS checks exercised all 14 architectures with forward/backward and all three training families. The non-accelerator selection excludes marked accelerator cases. The quick-start example also exercises automatic device selection where available.

The full matrix tested the 90 estimators across small CPU datasets and exercised HPO, architecture search, features and Pareto workflows for every encoder. All 14 encoders passed raw temporal search, including ConvLSTM with a spatial output head. All five example scripts and Python snippets in the guides ran. Built-in sklearn estimator checks signal SkipTestWarning because the estimators require 3D or 5D data. The dedicated tests cover actual sequence contracts.

Hand-derived cell checks and numerical gradient tests passed. The independent CPU float64 comparison with [NX-AI xlstm 2.0.6](https://github.com/NX-AI/xlstm) found maximum absolute differences of 0 for sLSTM outputs, 2.78e-17 for sLSTM input gradients and 1.11e-16 for mLSTM outputs and 1.39e-16 for mLSTM input gradients. This validates the compared cell variants and fixture. It does not establish equivalence to an entire language-model implementation.

The older PyTorch 2.3.1 MPS runtime aborted during testing. Auto selection excludes 2.3 MPS and explicit requests reject it. Three CPU single-window LSTM checks triggered a torch oneDNN TF32 capability warning during scoped fallback. A deliberately absent class in the multiclass test triggers a PerMetrics zero-support warning. Older Matplotlib also reported upstream Pyparsing deprecations. No CUDA device was present. CUDA mixed precision remains unverified.

## Audit corrections

* Direct weight search fits the training partition even when a validation set is provided. A paired regression test reverses the holdout labels while holding the seed fixed. Both fitted vectors match exactly. Refinement also preserves feasible pretrained incumbents and the exact locally trained winner.
* Nested pipeline scaling uses only the inner training rows. Temporal search purges overlapping targets, checks integer fold indices and evaluates the same origins across candidate windows. A user-defined scorer is mandatory when comparing horizons.
* Numerical tests cover recovering tiny matrix memories, differentiating at the log-scale boundary, weighted classification with accumulation, multilabel ridge, custom gate masks and in-sample seasonal MASE. The adapter exercised all 63 regression, 28 classification and 27 multilabel codes on finite fixtures. This checks dispatch and selected reference values, without certifying every metric definition or possible argument.
* The distribution tests execute the examples and guide snippets, check the typed estimator surface and compare version metadata. The CFF 1.2.0 JSON schema validates the software citation. The [documentation configuration](.readthedocs.yaml) also built under strict MkDocs without installing the neural-network dependencies.

## Measured benchmark evidence

The CPU runs used one torch thread. The [benchmark protocol](docs/benchmarks.md) defines sources, adaptation, work counters, statistics, reference data and reproduction commands. All measurements below are from executed runs across seeds 3, 17 and 41. The 90 task runs and six multi-objective searches are smoke experiments. They are too small to support general performance or statistical superiority claims.

| Experiment | Runs | Observations |
|---|---:|---|
| [Synthetic and spatial tasks](benchmarks/results/smoke.json) | 51 | GRU synthetic accuracy 0.5417. Seasonal naive univariate RMSE 0.0692 and multivariate RMSE 0.0675. Next-frame ConvLSTM pixel RMSE 0.3271. |
| [Scaling](benchmarks/results/scaling.json) | 27 | Length 12 and width 4 had median fit time 3.86 ms. Length 96 and width 32 had 27.54 ms. |
| [UCI HAR subset](benchmarks/results/har.json) | 3 | Mean six-class accuracy 0.15625 after two epochs on 96 windows, with 96 held-out windows. This is below uniform chance of 1/6. |
| [Matched sample counts](benchmarks/results/matched.json) | 9 | Each GRU had 113 trainable parameters and processed 1296 training samples. See below. |
| [Empirical Pareto study](benchmarks/results/pareto.json) | 6 | PSO and DE, 36 requests per run, 10–15 candidate evaluations after caching. Pfevaluator 1.2.0 reported normalized HV 1.1712–1.7015, GD 0–0.2048 and IGD 0–0.1225 using the pooled empirical reference. |

| GRU training | Mean test RMSE ± sample SD | Median fitting ms | Gradient updates | Fitness calls |
|---|---|---:|---:|---:|
| AdamW | 1.2002 ± 0.3524 | 29.68 | 54 | 0 |
| OriginalDE | 1.1539 ± 0.2575 | 9.56 | 0 | 18 |
| OriginalPSO | 1.1413 ± 0.3210 | 9.21 | 0 | 18 |

Equal example counts do not equalize compute. The gradient run includes backward passes. The timed search includes solver setup. Short runs are sensitive to initialization, caching and system load. The JSON records contain individual measurements, summaries and counters. Accuracy on the HAR subset is a pipeline check only. A paper needs full datasets, longer runs, prespecified budgets, independent replication and paired analysis.

## GitHub Actions

All six jobs [passed on dev/0.1.0](https://github.com/thieu1995/MetaRNN/actions/runs/52587261074) at `d00a9e1`. Five Linux CPU jobs covered Python 3.10 through 3.14. The distribution job checked formatting, lint, the documentation build and the packages. The tag pipeline runs the checks again and publishes the same checked artifacts to both destinations. Only the PyPI job requests an OIDC identity.

## Local release checks

The editable development install, dependency check, pytest, Ruff checks, strict documentation build, isolated PEP 517 build and strict Twine metadata checks succeeded locally. Wheel content was compared to the library source. Separate clean Python 3.11 and 3.13 environments loaded the wheel from site-packages in isolated interpreter mode and fitted a GRU. The Linux workflow runs all five Python versions, then a tag workflow reuses the tested distribution files for GitHub Releases and PyPI Trusted Publishing.

```bash
python -m pip install -e ".[dev]"
python -m pip check
pytest -q -m "not slow and not accelerator"
pytest -q --cov=metarnn --cov-report=term-missing --cov-fail-under=90
ruff check .
ruff format --check .
mkdocs build --strict
python -m build
twine check --strict dist/*
```

## Release risks

1. Test the accelerator matrix and AMP on an NVIDIA host. Validate additional MPS versions separately. Cross-platform bitwise determinism is not guaranteed.
2. Audit custom factories and rarely used optimizer/metric combinations. The adapter disallows threaded and process-based shared fitness execution. Functional batching is opt-in and covered for minGRU with OriginalDE.
3. Treat memory estimates as preliminary limits. Population copies, dense eigendecomposition, matrix-state memory and accelerator workspaces can exceed them. Full training partitions must fit on the selected device.
4. Use chronology-aware splitters and fold-local preprocessing. Search assumes dense equal-length windows. A fixed forecast horizon is the default. Any cross-horizon scorer must compare equivalent targets. No calendar-aware raw data alignment or causal guarantees for bidirectional per-step outputs are provided.
5. Keep serialized files trusted and versions compatible. Distinguish the [unrelated project with the same name](DESIGN.md) in research citations. Check release assets against the published package before relying on them.
