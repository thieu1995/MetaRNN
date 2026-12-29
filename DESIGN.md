# MetaRNN design decisions

The predictive API is the product of a task (regression or classification), trainer (gradient, Meta or Hybrid) and named or configured encoder. A registry and one constructor keep the sklearn parameter surface consistent. Native cells, custom recurrences and directional stacking share a sequence representation. Heads produce untransformed scores. The target codec alone translates class labels. Search over weights operates on trainable tensors, search over configurations clones estimators per fold. The latter accepts data transformations inside each fit. Temporal search starts at raw series and scores identical target origins. No outer test targets participate in tuning.

## Ecosystem review

Inspected local Git checkouts including source, READMEs, examples and docs. Hashes identify the reviewed snapshots. Installed distribution source is authoritative for adapters.

| Repository | Snapshot | Decision |
|---|---|---|
| [MEALPY](https://github.com/thieu1995/mealpy) | 800ae1e | Discover classes, use seeded solve and FloatVar. Target reduces vectors to scalar fitness. Keep an external Pareto archive. |
| [PerMetrics](https://github.com/thieu1995/permetrics) | 81f9464 | Use SUPPORT and metric methods, including MultiLabelMetric. Require explicit directions for ambiguous bias metrics. |
| [MetaPerceptron](https://github.com/thieu1995/MetaPerceptron) | 2a6e7ac | Retain concise task wrappers and a separate tuner. Share the training loop. |
| [IntelELM](https://github.com/thieu1995/IntelELM) | 6a18f54 | Separate fixed features from the trainable readout. Use mixin-first MRO. |
| [X-ANFIS](https://github.com/thieu1995/X-ANFIS) | f3ba5e6 | Separate task processing and optimization. Prefer sklearn label handling. |
| [MAFESE](https://github.com/thieu1995/mafese) | 0c0e51c | Use a wrapper mask, tied across observed times. |
| [EvoRBF](https://github.com/thieu1995/EvoRBF) | 0df0ee4 | Keep fold-local fitting and top-level exports. Avoid copying tabular preprocessors. |
| [Pfevaluator](https://github.com/thieu1995/pfevaluator) | cb77f0e | Keep objective direction and reference data explicit. |

The [MEALPY guide](https://mealpy.readthedocs.io/en/latest/pages/general/advance_guide.html) confirms weighting. The [PerMetrics guide](https://permetrics.readthedocs.io/en/latest/pages/quick_start.html) can lag the installed release. The PyPI JSON request for metarnn returned HTTP 404 on 2026-12-29. This does not reserve a name. Distinguish this framework from the [unrelated MetaRNN project](https://github.com/Chang-Li2019/MetaRNN) when citing it.

## Structure and risks

Co-locate small related cells, task wrappers and strategy schedules instead of one module per alias. Keep the torch model independent of sklearn, metrics and MEALPY. Key risks are leakage across overlapping windows, unstable exponential gates, quadratic reservoir and matrix memory, stochastic comparisons, solver-specific budgets and device-dependent operators. Test contracts and limits are tracked in IMPLEMENTATION_STATUS.md.
