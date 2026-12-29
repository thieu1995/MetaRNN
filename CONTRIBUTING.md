# Contributing

Develop in a Python 3.10+ virtual environment. Install with `python -m pip install -e ".[dev,benchmark]"`. Use a short branch, explain the mathematical or API change, and record any new limits. Keep the MIT license and attribution intact. Do not commit data, local environments, credentials or unreviewed pickles.

Run `pytest -m "not slow"` during development. Before submission run the full suite, coverage, formatting, documentation and artifact checks in [the release guide](RELEASE_READINESS.md). The CI matrix also exercises CPU-only environments. No workflow publishes distributions.

For a new recurrence include its paper, the precise equations and initialization, a tiny numerical example, finite gradients, padding tests and a comparison against a trusted implementation when possible. New optimizers should be discovered by the MEALPY adapter. Use a separate method only when there is a documented integration need.

Report bugs with the model parameters, shapes, smallest reproducing example, dependency versions, OS, device, random seed and traceback. Keep private or identifying training data out of issue reports.
