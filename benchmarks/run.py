"""Run from the checkout with python -m benchmarks.run."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import torch
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, TimeSeriesSplit

from metarnn import (
    HybridGruClassifier,
    HybridGruRegressor,
    MetaGruClassifier,
    MetaGruRegressor,
    RecurrentClassifier,
    RecurrentRegressor,
)
from metarnn.metrics import evaluate_metrics
from metarnn.model_selection import MetaheuristicSearchCV
from metarnn.runtime import environment

from .analysis import summary
from .data import HAR_SHA256, dataset, har


class PeakRSS:
    """Sample process RSS during fitting. Includes the interpreter and loaded libraries."""

    def __enter__(self):
        process = psutil.Process()
        self.peak = self.start = process.memory_info().rss
        self.done = Event()

        def poll():
            while not self.done.wait(0.002):
                self.peak = max(self.peak, process.memory_info().rss)

        self.thread = Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.peak = max(self.peak, psutil.Process().memory_info().rss)


def make_model(task, method, seed, width, epochs):
    """Share the gradient engine and last-state readout for native torch baselines."""
    cls = RecurrentClassifier if task in ("classification", "har") else RecurrentRegressor
    common = dict(hidden_size=width, device="cpu", epochs=epochs, random_state=seed, batch_size=32)
    if task == "spatial":
        arch, opt = method.split("/")
        if arch != "convlstm":
            raise ValueError("Spatial benchmark requires a ConvLSTM model")
        return cls(architecture=arch, optimizer=opt, spatial_output=True, **common)
    if method in ("PSO", "DE", "Hybrid"):
        if cls is RecurrentClassifier:
            cls = HybridGruClassifier if method == "Hybrid" else MetaGruClassifier
        else:
            cls = HybridGruRegressor if method == "Hybrid" else MetaGruRegressor
        optimizer = dict(
            name="OriginalDE" if method == "DE" else "OriginalPSO", epoch=2, pop_size=6
        )
        return cls(
            meta_optimizer=optimizer, search_options={"solver": {"max_evaluations": 18}}, **common
        )
    if method in ("grid", "random", "tune"):
        base = cls(architecture="gru", **common)
        space = {"hidden_size": list(range(2, 12))}
        cv = TimeSeriesSplit(2) if task in ("univariate", "multivariate") else KFold(2)
        if method == "grid":
            return GridSearchCV(base, space, cv=cv)
        if method == "random":
            return RandomizedSearchCV(base, space, n_iter=10, cv=cv, random_state=seed)
        return MetaheuristicSearchCV(
            base,
            space,
            cv=cv,
            random_state=seed,
            optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 5},
            solver={"max_evaluations": 10},
        )
    arch, opt = method.split("/")
    return cls(architecture=arch, optimizer=opt, **common)


def measure(data, task, method, seed, width, epochs):
    """Time fitting and median single-window inference, with work counters."""
    x, y, test, truth = data
    classifier = task in ("classification", "har")
    metric = "accuracy" if classifier else "RMSE"
    if method in ("naive", "seasonal"):
        if task not in ("univariate", "multivariate"):
            raise ValueError("Naive baselines require forecasting tasks")
        lag = 1 if method == "naive" else 12
        start = perf_counter()
        pred = test[:, -lag].reshape(truth.shape)
        elapsed = (perf_counter() - start) / len(test)
        details = dict(
            train_seconds=0.0,
            optimization_seconds=0.0,
            latency_seconds=elapsed,
            parameters=0,
            evaluations=0,
            updates=0,
            samples=0,
            peak_rss=None,
            history=[],
            optimization_history=[],
            fit_width=None,
        )
    else:
        est = make_model(task, method, seed, width, epochs)
        with PeakRSS() as rss:
            start = perf_counter()
            est.fit(x, y)
            elapsed = perf_counter() - start
        model = getattr(est, "best_estimator_", est)
        pred = est.predict(test)
        times = []
        for _ in range(7):
            start = perf_counter()
            est.predict(test[:1])
            times.append(perf_counter() - start)
        if method in ("grid", "random"):
            evaluations = len(est.cv_results_["params"])
            optimization = elapsed - est.refit_time_
            sizes = [len(t) for t, _ in est.cv.split(x, y)]
            samples = evaluations * sum(sizes) * epochs + model.n_samples_processed_
            updates = (
                evaluations
                * epochs
                * sum((n + model.batch_size - 1) // model.batch_size for n in sizes)
                + model.n_gradient_updates_
            )
            scores = est.cv_results_["mean_test_score"]
            trace = [
                dict(evaluation=j + 1, fitness=float(value), best=float(max(scores[: j + 1])))
                for j, value in enumerate(scores)
            ]
        else:
            evaluations = est.n_function_evaluations_
            optimization = est.optimization_time_
            samples = est.n_samples_processed_
            updates = est.n_gradient_updates_
            trace = est.optimization_history_
        details = dict(
            train_seconds=elapsed,
            optimization_seconds=optimization,
            latency_seconds=float(np.median(times)),
            parameters=model.n_parameters_,
            evaluations=evaluations,
            updates=updates,
            samples=samples,
            peak_rss=rss.peak,
            history=model.history_,
            optimization_history=trace,
            fit_width=model.hidden_size,
        )
    if task == "spatial":
        truth, pred = truth.ravel(), pred.ravel()
    value = evaluate_metrics(
        truth, pred, [metric], task="classification" if classifier else "regression"
    )[metric]
    return dict(
        task=task,
        method=method,
        seed=seed,
        length=x.shape[1],
        width=width,
        metric=metric,
        value=value,
        **details,
    )


def run(config, archive=None):
    """Run a factorial sweep and aggregate by task, model, width and length."""
    results = []
    groups = defaultdict(list)
    for seed in config["seeds"]:
        for task, methods in config["tasks"].items():
            for length in [128] if task == "har" else config["lengths"]:
                data = (
                    har(archive, config.get("har_per_class"))
                    if task == "har"
                    else dataset(task, length, seed)
                )
                for width in config["widths"]:
                    for method in methods:
                        if method == "seasonal" and length < 12:
                            raise ValueError("Seasonal baseline needs 12 observations")
                        row = measure(data, task, method, seed, width, config["epochs"])
                        results.append(row)
                        groups[f"{task}/{method}/T{length}/H{width}"].append(row["value"])
    return dict(
        config=config,
        environment=environment(),
        device="cpu",
        threads=torch.get_num_threads(),
        archive=HAR_SHA256 if archive else None,
        runs=results,
        summary={k: summary(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("benchmarks/smoke.json"))
    parser.add_argument("--archive")
    parser.add_argument("--output", type=Path, default=Path("benchmark-runs/results.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(json.loads(args.config.read_text()), args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(len(result["runs"]), "completed runs written to", args.output)
