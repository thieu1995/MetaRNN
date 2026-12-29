# Contributing

Develop in a Python 3.10+ virtual environment. Install with `python -m pip install -e ".[dev,benchmark]"`. Use a short branch, explain the mathematical or API change, and record any new limits. Keep the MIT license and attribution intact. Do not commit data, local environments, credentials or unreviewed pickles.

Run `pytest -m "not slow"` during development. For a user-facing change, include a commented, offline example in [examples](examples/). The integration suite executes all example scripts, including those in subdirectories. Describe the user-visible change in the Unreleased section of [CHANGELOG.md](CHANGELOG.md).

## Checks before submission

```bash
pytest --cov=metarnn --cov-report=term-missing --cov-fail-under=90
ruff check .
ruff format --check .
mkdocs build --strict
python -m build
twine check --strict dist/*
```

Branch and pull request CI checks the package on Linux. The separate release workflow publishes only version tags. For a release, put the changes under a heading such as `## 0.1.0 (2026-12-29)`. GitHub release notes come from the matching section, including its subheadings and links.

For a new recurrence include its paper, the precise equations and initialization, a tiny numerical example, finite gradients, padding tests and a comparison against a trusted implementation when possible. New optimizers should be discovered by the MEALPY adapter. Use a separate method only when there is a documented integration need.

Report bugs with the model parameters, shapes, smallest reproducing example, dependency versions, OS, device, random seed and traceback. Keep private or identifying training data out of issue reports.
