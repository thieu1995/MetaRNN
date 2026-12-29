"""Compare empirical validation fronts over the same seeded architecture space."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from pfevaluator import find_reference_front

from metarnn import GruRegressor
from metarnn.optimization import MultiObjectiveSearch
from metarnn.runtime import environment

from .analysis import indicators
from .data import dataset


def experiment():
    """Use RMSE and trainable size, both minimized. No test set is used to build a front."""
    x, y, _, _ = dataset("regression", 12, 0)
    runs = []
    for seed in [3, 17, 41]:
        for name in ("OriginalPSO", "OriginalDE"):
            search = MultiObjectiveSearch(
                GruRegressor(epochs=2, device="cpu", random_state=42),
                {"hidden_size": list(range(2, 10)), "bidirectional": {"type": "binary"}},
                cv=2,
                objectives={"RMSE": "min", "n_parameters": "min"},
                scales=[1, 500],
                random_state=seed,
                optimizer={"name": name, "epoch": 1, "pop_size": 6},
                solver={"max_evaluations": 12},
                cache=True,
            ).fit(x, y)
            runs.append(
                dict(
                    seed=seed,
                    solver=name,
                    front=search.pareto_front_,
                    evaluations=search.n_function_evaluations_,
                    updates=search.n_gradient_updates_,
                    samples=search.n_samples_processed_,
                    candidate_evaluations=search.n_candidate_evaluations_,
                    cache_hits=search.n_cache_hits_,
                    optimization_seconds=search.optimization_time_,
                    history=search.optimization_history_,
                )
            )
    d = ["min", "min"]
    all_values = np.asarray([r["values"] for run in runs for r in run["front"]])
    reference = find_reference_front(all_values, directions=d)
    bounds = [all_values.min(0).tolist(), all_values.max(0).tolist()]
    point = (all_values.max(0) + [0.1, 100]).tolist()
    for run in runs:
        run["metrics"] = indicators(
            [r["values"] for r in run["front"]], reference, d, point, bounds
        )
    return dict(
        runs=runs,
        environment=environment(),
        pfevaluator=version("pfevaluator"),
        threads=torch.get_num_threads(),
        device="cpu",
        empirical_reference=np.asarray(reference).tolist(),
        bounds=bounds,
        hv_point=point,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = Path("benchmark-runs/pareto.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(experiment(), indent=2) + "\n")
