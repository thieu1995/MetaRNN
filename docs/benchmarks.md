# Experiments and benchmarks

## Reproduce a run

Use a fixed integer random_state. Each direct fit scopes Python, NumPy and PyTorch randomness and restores the caller's RNG state. MEALPY gets a separate solve seed. The data loader utility seeds worker RNGs. Splitters with shuffling require their own seeds. Deterministic mode requests deterministic torch algorithms and can raise for unsupported operators. Reproducibility across devices, software versions and operating systems is not guaranteed. Avoid concurrent fits in threads because PyTorch RNG and backend contexts are process-wide.

```python
from metarnn import load_model
from metarnn.runtime import environment
from metarnn.visualization import history, save


def archive_run(model):
    print(environment())
    model.export("run.json")
    model.save("weights.joblib")
    save(history(model.history_), "loss.svg")
    return load_model("weights.joblib", device="cpu")
```

JSON exports include the estimator and network options, measured timing, environment and histories. Non-JSON objects are represented descriptively. Persistence stores parameters, fitted task metadata and a CPU state dictionary. It does not resume optimizer momentum. Use importable callbacks, factories and extensions. Load **only trusted files** in compatible environments. [sklearn's persistence guide](https://scikit-learn.org/stable/model_persistence) explains the arbitrary-code execution risk of pickle-based formats.

## Offline benchmark commands

Run from the checkout with the benchmark extra installed.

```bash
python -m pip install -e ".[benchmark]"
python -m benchmarks.run --config benchmarks/smoke.json --output benchmark-runs/smoke.json
python -m benchmarks.run --config benchmarks/scaling.json --output benchmark-runs/scaling.json
python -m benchmarks.run --config benchmarks/matched.json --output benchmark-runs/matched.json
python -m benchmarks.pareto
```

The tracked `benchmarks/results` files contain completed smoke experiments. New output goes into ignored `benchmark-runs`. Three seeds (3, 17, 41) and two gradient epochs exercise the standard workflow. The matched-sample experiment instead gives AdamW 18 epochs to match 18 full-dataset fitness calls. Each method processes 1296 training examples per seed. An example used in backpropagation costs more than a forward-only evaluation. The equal counts do not imply equal wall time. These are feasibility checks. Do not infer a model ranking from them.

* Sequence regression combines the last first-channel sample, the first second-channel sample and the mean third channel. Classification thresholds the response at zero.
* Noisy sine and sine/cosine series have period 12. One-step test windows use the observed past at each origin. Last-value and seasonal lag-12 forecasts provide baselines.
* Spatial samples show one moving pixel on a 6 × 6 periodic grid. ConvLSTM predicts the next dense frame.
* The scaling sweep varies length and width independently. Benchmarks share the native torch RNN, LSTM and GRU implementations and a single training engine. This keeps preprocessing and update accounting consistent.

## Real time-series classification

The [UCI Human Activity Recognition Using Smartphones data](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) by Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013), [DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K), are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution and describe modifications. The loader verifies the archive hash before reading nested ZIP members in memory. It uses the supplied participant-separated train and test files and six body acceleration and gyroscope channels. Each window has 128 observations. The smoke configuration uses the first 16 windows per class in each partition. Remove `har_per_class` for all windows. The archive itself is excluded.

```bash
mkdir -p .cache
curl -fL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o .cache/uci-har.zip
python -m benchmarks.run --config benchmarks/har.json --archive .cache/uci-har.zip --output benchmark-runs/har.json
```

## Accounting and inference

The CPU runner sets one torch thread. It records fitting time including search, optimization time, median latency over seven one-window predictions after warmup, trainable scalars, objective evaluations, optimizer steps, samples processed and training history. Optimization trajectories include incumbent fitness and population means when supplied. Grid and random histories use the sklearn validation score, whereas the tuning wrapper minimizes its negative. `fit_width` records the trained width after tuning. Peak RSS is sampled every two milliseconds during fitting. It includes loaded libraries and allocator reuse. Very short spikes may be missed. Naive latency is amortized array slicing. No memory measurement is made for naive baselines.

The grid, random and PSO tuning baselines get the same ten widths, two folds and ten configuration requests plus a refit. Random search here enumerates all choices in random order. PSO can revisit widths. Grid and random step counts are derived from actual fold sizes and fixed epochs. Forecasting tasks use expanding time-series splits for tuning. Direct PSO and DE receive 18 fitness calls. Hybrid training adds backpropagation. Gradient-only runs have different sample counts. Report all counters and measured time together. Match work or time explicitly before drawing comparative conclusions.

The Pareto experiment compares OriginalPSO and OriginalDE on identical synthetic data and model seeds. Each optimizer seed runs three scalar problems of 12 requests each. Cache reuse can change the number of fitted configurations. Pfevaluator computes hypervolume, GD and IGD against the pooled empirical non-dominated front with shared normalization bounds and a common dominated reference point. This is a relative comparison to observed solutions. The true front is unknown.

`benchmarks.analysis.summary` reports the mean, sample SD, median, IQR and a two-sided Student-t interval for independent run means. For one observation, SD and interval are undefined. `paired` expects matched experimental units in identical order. It uses two-sided Wilcoxon signed ranks and Holm adjustment. Do not use overlapping windows as independent replicates. Three seeds are insufficient for a definitive significance study. Larger multi-dataset experiments, accelerator profiling and equal-wall-time comparisons remain future work.

## Figures

`metarnn.visualization` exposes history, convergence, predictions, residuals, classification, features, pareto and save. Pass `kind="roc"` or `"pr"` with binary positive-class scores. Pass predicted labels for a confusion matrix. Supply named optimization histories for overlaid convergence curves, or select objective columns for accuracy against parameter count or latency. Every plotting function returns axes and leaves display to the caller. Export PNG, PDF or SVG with save.
