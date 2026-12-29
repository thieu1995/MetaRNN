# Reproducing the smoke measurements

Follow the [benchmark protocol](../docs/benchmarks.md) from the repository root. Use a separate virtual environment and the benchmark extra. The four task configurations use the same seeds. Smoke covers five task types, scaling varies length and width, matched holds the number of training examples processed constant and HAR evaluates an official participant split on a small subset. Pareto adds six configuration searches on a common synthetic task.

The results directory contains observed JSON, including environment or reference information. The source archive includes the evidence and runner. Raw UCI data are excluded. Re-run into benchmark-runs to preserve the original measurements. The suite is intended to validate the workflow and accounting. A larger study with independent data and longer budgets is required before making algorithm comparisons.
