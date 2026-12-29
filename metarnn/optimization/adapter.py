"""MEALPY 3.1 scalar search with externally enforced evaluation limits."""

import warnings
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from types import MethodType

import mealpy
import numpy as np
from mealpy.utils.target import Target


def optimizers() -> dict:
    """Discover optimizer classes in the installed MEALPY release."""
    return mealpy.get_all_optimizers(verbose=False)


def make_optimizer(spec=None):
    """Build a fresh optimizer, never reusing a fitted population or problem."""
    if isinstance(spec, mealpy.Optimizer):
        return type(spec)(**deepcopy(spec.get_parameters()))
    if callable(spec):
        obj = spec()
        if not isinstance(obj, mealpy.Optimizer) or obj.problem is not None:
            raise TypeError("Optimizer factories must return fresh MEALPY instances")
        return obj
    params = dict(spec) if isinstance(spec, dict) else {"name": spec or "OriginalPSO"}
    name = params.pop("name")
    classes = optimizers()
    if name not in classes:
        raise ValueError(f"Unknown MEALPY optimizer {name!r}")
    return classes[name](**{"epoch": 5, "pop_size": 10, **params})


@dataclass
class Result:
    solution: np.ndarray
    fitness: float
    evaluations: int
    history: list
    elapsed: float
    population_bytes: int
    optimizer: str
    stopped: str | None


class _Limit(Exception):
    """Internal short circuit, including mid-generation."""


def solve(
    objective: Callable,
    lower,
    upper,
    *,
    optimizer=None,
    seed=None,
    direction="min",
    mode="single",
    max_evaluations=None,
    time_limit=None,
    max_dimensions=100000,
    memory_limit=None,
    cache=False,
    termination=None,
    incumbent=None,
    batch_objective=None,
    verbose=False,
) -> Result:
    """Optimize bounded scalar fitness, counting completed calls, including initialization.

    Parameters
    ----------
    memory_limit : int, optional
        Maximum bytes for the raw float64 population, a lower bound on total memory.
    time_limit : float, optional
        Seconds. Running objective calls finish before the next check.
    """
    if mode not in ("single", "swarm") or direction not in ("min", "max"):
        raise ValueError(
            "Use single or swarm and a min or max direction. Shared-model parallelism is unsafe."
        )
    algo = make_optimizer(optimizer)
    if type(algo).evolve is mealpy.Optimizer.evolve and type(algo).solve is mealpy.Optimizer.solve:
        raise ValueError("Expected a concrete MEALPY optimizer")
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if (
        lo.ndim != 1
        or not lo.size
        or lo.shape != hi.shape
        or not np.all(np.isfinite([lo, hi]))
        or np.any(lo >= hi)
    ):
        raise ValueError("Require matching, increasing finite bounds")
    if max_dimensions is not None and len(lo) > max_dimensions:
        raise ValueError("Search exceeds max_dimensions")
    size = lo.nbytes * algo.pop_size
    if memory_limit is not None and size > memory_limit:
        raise MemoryError(f"Raw population needs at least {size} bytes")
    if len(lo) > 10000:
        warnings.warn(
            f"Expensive search over {len(lo)} dimensions, population >= {size} bytes",
            RuntimeWarning,
            stacklevel=2,
        )
    for name, budget in (
        ("max_evaluations", max_evaluations),
        ("memory_limit", memory_limit),
        ("max_dimensions", max_dimensions),
    ):
        if budget is not None and (
            not isinstance(budget, Integral) or isinstance(budget, bool) or budget < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit < 0):
        raise ValueError("Time limit must be finite and nonnegative")
    sign = 1 if direction == "min" else -1
    start = perf_counter()
    history = []
    memo = {}
    best = None
    best_value = sign * np.inf
    stopped = None

    def check():
        if max_evaluations is not None and len(history) >= max_evaluations:
            raise _Limit("evaluations")
        if time_limit is not None and perf_counter() - start >= time_limit:
            raise _Limit("time")

    def record(v, score):
        nonlocal best, best_value
        score = float(score)
        if not np.isfinite(score):
            raise ValueError("Objective must return finite scalar fitness")
        if sign * score < sign * best_value:
            best, best_value = v.copy(), score
        history.append(
            dict(
                evaluation=len(history) + 1,
                fitness=score,
                best=best_value,
                elapsed=perf_counter() - start,
            )
        )
        return score

    def call(v):
        check()
        v = np.asarray(v, dtype=float)
        if not cache:
            return record(v, objective(v.copy()))
        k = v.tobytes()
        if k not in memo:
            memo[k] = record(v, objective(v.copy()))
        return memo[k]

    if batch_objective is not None:
        if (
            mode != "swarm"
            or not algo.is_parallelizable
            or cache
            or type(algo).update_target_for_population
            is not mealpy.Optimizer.update_target_for_population
        ):
            raise ValueError("Batched evaluation requires standard swarm updates without caching")

        def population(self, pop):
            check()
            count = (
                len(pop)
                if max_evaluations is None
                else min(len(pop), max_evaluations - len(history))
            )
            values = batch_objective(np.stack([a.solution for a in pop[:count]]))
            for agent, score in zip(pop[:count], values, strict=True):
                agent.target = Target(objectives=record(agent.solution, score))
            self.nfe_counter += count
            if count < len(pop):
                raise _Limit("evaluations")
            return pop

        algo.update_target_for_population = MethodType(population, algo)
    problem = dict(
        obj_func=call,
        bounds=mealpy.FloatVar(lb=lo, ub=hi, name="vector"),
        minmax=direction,
        log_to="console" if verbose else None,
    )
    if not verbose:
        # MEALPY 3.1 enables tqdm for every non-console destination. Initialize
        # its quiet logger first, then switch the per-problem progress flag.
        original_check = algo.check_problem

        def quiet_problem(self, problem, seed):
            original_check(problem, seed)
            self.problem.log_to = "console"

        algo.check_problem = MethodType(quiet_problem, algo)
    # Observe completed populations without retaining network-sized solution copies.
    original_track = algo.track_optimize_step

    def track(self, pop, epoch, runtime):
        original_track(pop, epoch, runtime)
        if history and pop:
            history[-1].update(
                generation=epoch, population_mean=float(np.mean([a.target.fitness for a in pop]))
            )

    algo.track_optimize_step = MethodType(track, algo)
    try:
        if incumbent is not None:
            initial = np.asarray(incumbent, float)
            if initial.shape != lo.shape or not np.all((lo <= initial) & (initial <= hi)):
                raise ValueError("Incumbent must be a feasible vector")
            call(initial)
        algo.solve(problem, seed=seed, mode=mode, termination=deepcopy(termination))
    except _Limit as exc:
        stopped = str(exc)
    if best is None:
        raise TimeoutError("The search budget expired before any evaluation")
    return Result(
        best,
        best_value,
        len(history),
        history,
        perf_counter() - start,
        size,
        type(algo).__name__,
        stopped,
    )
