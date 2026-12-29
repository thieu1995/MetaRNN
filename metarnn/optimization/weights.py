"""Parameter search and explicit hybrid schedules."""

from copy import deepcopy

import numpy as np
import torch

from ..metrics import direction
from ..runtime import seeded
from ..training import evaluate, gradient, valid_pairs
from .adapter import solve
from .parameters import ParameterCodec


def _parameterization(codec, cfg, seed):
    """Return optimizer bounds and a deterministic expansion into parameter space."""
    mode = cfg.get("parameterization", "direct")
    if mode == "direct":
        return codec.lower, codec.upper, lambda v: v
    rng = np.random.default_rng(seed)
    if mode == "normal":
        noise = rng.standard_normal(codec.size)
        return [-1, 0], [1, 1], lambda v: np.clip(v[0] + v[1] * noise, codec.lower, codec.upper)
    if mode == "subspace":
        rank = cfg.get("rank", 8)
        if not 0 < rank <= codec.size:
            raise ValueError("Subspace rank must be between one and the selected dimension")
        indices = rng.integers(rank, size=codec.size)
        indices[:rank] = np.arange(rank)
        signs = rng.choice([-1, 1], codec.size)
        center = codec.flatten()
        return (
            -np.ones(rank),
            np.ones(rank),
            lambda v: np.clip(center + signs * v[indices], codec.lower, codec.upper),
        )
    raise ValueError("Unknown parameterization")


def _search(est, train, val, loss, selector, stage, local_epochs=0):
    cfg = est.search_options or {}
    model = est.model_.eval()
    maximum = (cfg.get("solver") or {}).get("max_dimensions", 100000)
    if (
        selector is None
        and cfg.get("parameterization", "direct") == "direct"
        and maximum is not None
        and est.n_parameters_ > maximum
    ):
        raise ValueError("Search exceeds max_dimensions")
    codec = ParameterCodec(model, selector, est.bounds)
    lo, hi, expand = _parameterization(codec, cfg, est.random_state)
    # Only post-training candidate selection may use validation.
    data = val if local_epochs and val is not None else train
    trial_seed = est.random_state if est.random_state is not None else int(np.random.randint(2**31))
    winner = None
    winning_value = None
    subset = cfg.get("fitness_samples")
    if subset is not None:
        if not isinstance(subset, (int, np.integer)) or not 1 <= subset <= len(data[0]):
            raise ValueError("Invalid fitness_samples")
        ids = np.random.default_rng(est.random_state).choice(len(data[0]), subset, replace=False)
        data = tuple(a[ids] for a in data)
    batch = cfg.get("fitness_batch_size", est.batch_size)
    if not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError("fitness_batch_size must be a positive integer")
    metric = est.objective
    sense = (
        direction(metric, est.task_.kind, est.objective_direction) if metric is not None else "min"
    )
    regularizer = cfg.get("regularizer")

    def score(vector):
        nonlocal winner, winning_value
        v = expand(vector)
        if local_epochs:
            candidate = deepcopy(model)
            candidate.load_state_dict(codec.unpack(v), strict=False)
            with seeded(trial_seed, est.deterministic):
                gradient(est, candidate, train, None, loss, local_epochs, trial=True)
        else:
            state = codec.unpack(v)
            state.update({k: b.clone() for k, b in model.named_buffers()})

            def candidate(x, lens):
                return torch.func.functional_call(model, state, (x, lens))

        values = evaluate(
            candidate,
            data,
            est.task_,
            batch,
            {metric: cfg.get("metric_params", {})} if metric is not None else None,
            None if metric is not None else loss,
        )
        value = next(iter(values.values()))
        if regularizer:
            penalty = float(regularizer(v.copy()))
            if not np.isfinite(penalty) or penalty < 0:
                raise ValueError("Regularizer must be finite and nonnegative")
            value += (1 if sense == "min" else -1) * penalty
        if stage == "local_refinement" and (
            winning_value is None
            or (value < winning_value if sense == "min" else value > winning_value)
        ):
            winner, winning_value = candidate.state_dict(), value
        return value

    if cfg.get("vectorized") and (local_epochs or metric is not None or regularizer):
        raise ValueError(
            "Vectorization requires an unregularized torch loss without local training"
        )

    @torch.no_grad()
    def batch_score(vectors):
        states = [codec.unpack(expand(v)) for v in vectors]
        for state in states:
            state.update({k: b.clone() for k, b in model.named_buffers()})
        stacked = {k: torch.stack([s[k] for s in states]) for k in states[0]}
        x, y, lens = data

        def forward(state):
            out = torch.cat(
                [
                    torch.func.functional_call(model, state, (a, b))
                    for a, b in zip(x.split(batch), lens.split(batch), strict=True)
                ]
            )
            return loss(*valid_pairs(out, y, lens, est.task_))

        return torch.vmap(forward)(stacked).cpu().numpy()

    limits = dict(cfg.get("solver", {}))
    if limits.get("max_evaluations") is not None:
        limits["max_evaluations"] -= est.n_function_evaluations_
    if limits.get("time_limit") is not None:
        limits["time_limit"] -= est.optimization_time_
    limits = {k: v for k, v in limits.items() if v is not None or k == "max_dimensions"}
    if limits.get("max_evaluations", 1) <= 0 or limits.get("time_limit", 1) <= 0:
        if not est.n_function_evaluations_:
            raise ValueError("Search requires positive budgets")
        return False
    if cfg.get("vectorized"):
        limits.update(mode="swarm", batch_objective=batch_score)
    if est.family == "hybrid" and stage not in ("initialization", "local_refinement"):
        mode = cfg.get("parameterization", "direct")
        current = codec.flatten()
        if mode == "direct" and np.all((lo <= current) & (current <= hi)):
            limits["incumbent"] = current
        elif mode == "subspace":
            limits["incumbent"] = np.zeros(len(lo))
    result = solve(
        score,
        lo,
        hi,
        optimizer=est.meta_optimizer or est.optimizer,
        seed=est.random_state,
        direction=sense,
        verbose=est.verbose,
        **limits,
    )
    est.best_solution_ = result.solution
    est.best_fitness_ = result.fitness
    est.population_bytes_ = result.population_bytes
    est.n_function_evaluations_ += result.evaluations
    est.n_samples_processed_ += result.evaluations * len(data[0])
    est.optimization_time_ += result.elapsed
    est.meta_optimizer_ = result.optimizer
    est.optimization_history_.extend(dict(row, stage=stage) for row in result.history)
    est.history_.append(
        dict(
            stage=stage,
            best_fitness=result.fitness,
            evaluations=result.evaluations,
            duration=result.elapsed,
            stopped=result.stopped,
        )
    )
    if winner is not None:
        # Preserve exactly the dropout draws and optimizer trajectory that won.
        model.load_state_dict(winner)
        est.history_.append(dict(stage="local_refinement_winner", best_fitness=result.fitness))
    else:
        codec.assign(expand(result.solution))
    if val is not None:
        est.history_[-1]["val_loss"] = evaluate(model, val, est.task_, batch, loss=loss)["loss"]
    return True


def optimize_weights(est, train, val, loss):
    """Run a pure search, or a sequence of weight and gradient stages."""
    cfg = est.search_options or {}
    extra = set(cfg) - {
        "solver",
        "parameterization",
        "rank",
        "fitness_samples",
        "fitness_batch_size",
        "metric_params",
        "regularizer",
        "vectorized",
        "local_epochs",
        "blocks",
        "cycles",
    }
    if extra:
        raise ValueError(f"Unknown weight search options: {sorted(extra)}")
    hybrid = est.family == "hybrid"
    method = est.optimization_strategy or ("initialization" if hybrid else "full_weights")
    if method == "full_weights" and (
        est.selector is not None or cfg.get("parameterization", "direct") != "direct"
    ):
        raise ValueError("full_weights requires every trainable coordinate and direct encoding")
    if not hybrid:
        if method not in ("full_weights", "partial_weights", "subspace"):
            raise ValueError("Use a Hybrid estimator for gradient-assisted strategies")
        if method == "subspace" and cfg.get("parameterization") != "subspace":
            raise ValueError("Specify subspace parameterization")
        selector = (
            (est.selector if est.selector is not None else "head")
            if method == "partial_weights"
            else None
        )
        _search(est, train, val, loss, selector, method)
        return

    def train_stage(stage, epochs=None):
        gradient(est, est.model_, train, val, loss, epochs or est.epochs, stage=stage)

    if method in ("initialization", "local_refinement"):
        steps = cfg.get("local_epochs", int(method == "local_refinement"))
        if (
            not isinstance(steps, (int, np.integer))
            or steps < 0
            or (method == "local_refinement" and not steps)
        ):
            raise ValueError("Local refinement requires positive local_epochs")
        _search(est, train, val, loss, est.selector, method, steps)
        if method == "initialization":
            train_stage("gradient")
    elif method in ("refinement", "head", "partial_weights", "full_weights"):
        train_stage("pretrain")
        selector = "head" if method == "head" else est.selector
        if method == "partial_weights" and selector is None:
            selector = "head"
        _search(est, train, val, loss, selector, method)
    elif method in ("alternating", "blockwise"):
        selectors = (
            cfg.get(
                "blocks",
                [
                    f"blocks.{j}"
                    for j, block in enumerate(est.model_.blocks)
                    if any(p.requires_grad for p in block.parameters())
                ]
                + ["head"],
            )
            if method == "blockwise"
            else [est.selector] * cfg.get("cycles", 2)
        )
        if not selectors:
            raise ValueError("An alternating schedule must have at least one stage")
        for j, selector in enumerate(selectors):
            limits = cfg.get("solver", {})
            if j and (
                est.n_function_evaluations_ >= (limits.get("max_evaluations") or float("inf"))
                or est.optimization_time_ >= (limits.get("time_limit") or float("inf"))
            ):
                break
            train_stage(f"gradient_{j}")
            if not _search(est, train, val, loss, selector, f"{method}_{j}"):
                break
    else:
        raise ValueError(
            "Unknown hybrid schedule. Use MetaheuristicSearchCV for configuration search."
        )
