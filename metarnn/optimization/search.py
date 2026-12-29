"""Fold-local configuration, feature, temporal and multi-objective searches."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import TimeSeriesSplit, check_cv
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from ..architectures import RecurrentNet
from ..forecasting import offsets, series, windows
from ..preprocessing import fit_partition
from ..runtime import array, environment, json_data, seeded
from .adapter import solve
from .pareto import costs, pareto_front, scalarize, select_solution
from .space import SearchSpace


class _Infeasible(ValueError):
    """Rejected configuration before allocation."""


def _validated_folds(folds, size, gap=None):
    if not folds:
        raise ValueError("Empty cross-validation split")
    result = []
    for train, test in folds:
        train, test = np.asarray(train), np.asarray(test)
        for indices in (train, test):
            if (
                indices.ndim != 1
                or not len(indices)
                or indices.dtype.kind not in "iu"
                or min(indices) < 0
                or max(indices) >= size
                or len(np.unique(indices)) != len(indices)
            ):
                raise ValueError("Expected unique, in-range integer fold indices")
            if gap is not None and np.any(indices[1:] <= indices[:-1]):
                raise ValueError("Temporal indices must be strictly increasing")
        if np.intersect1d(train, test).size or (
            gap is not None and int(train[-1]) + gap >= test[0]
        ):
            raise ValueError("Folds overlap future targets. Increase the gap.")
        result.append((train, test))
    return result


def _base(est):
    return est.steps[-1][1] if isinstance(est, Pipeline) else est


def _max_value(spec):
    if isinstance(spec, dict):
        if "high" in spec:
            return spec["high"]
        spec = spec["choices"]
    return max(spec)


def _limits(est, x, y):
    """Count trainable scalars, serialized tensor bytes and a per-window work proxy."""
    model = _base(est)
    cfg = model._config()
    from ..tasks import Target

    target = Target(
        y,
        model.classifier,
        cfg["pooling"] == "sequence",
        cfg["spatial_output"],
        model.threshold,
        model.loss,
    )
    n = target.width
    hidden = np.atleast_1d(cfg["hidden_size"])
    if (
        not hidden.size
        or hidden.ndim != 1
        or len(hidden) > 128
        or (isinstance(cfg["architecture"], (list, tuple)) and len(cfg["architecture"]) > 128)
        or (isinstance(cfg["options"], dict) and len(cfg["options"].get("blocks", [])) > 128)
        or np.any(hidden <= 0)
        or cfg["num_layers"] < 1
        or max(hidden) > 8192
        or cfg["num_layers"] > 128
    ):
        raise ValueError("Infeasible recurrent dimensions")
    # Validate topology and size on the meta device before allocating actual weights.
    with torch.device("meta"):
        net = RecurrentNet(x.shape[2], n, **cfg)
    if (
        net.washout >= x.shape[1]
        or net.spatial != (x.ndim == 5)
        or (
            net.pooling == "sequence"
            and (model.classifier or y.ndim < 2 or y.shape[1] != x.shape[1])
        )
    ):
        raise ValueError("Architecture is incompatible with input or target rank")
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    size = sum(p.numel() * p.element_size() for p in net.state_dict().values())
    sites = int(np.prod(x.shape[3:]))
    matrices = sum(
        d.layer.size**2
        for b in net.blocks
        for d in b.directions
        if getattr(d.layer, "kind", None) == "m"
    )
    return dict(
        n_parameters=count,
        model_size=size,
        memory=size
        + 4 * min(len(x), model.batch_size) * x.shape[1] * matrices
        + x.nbytes
        + y.nbytes
        + len(x) * x.shape[1] * sites * sum(b.width for b in net.blocks) * 4,
        complexity=(size // 4 + matrices) * x.shape[1] * sites,
        n_features=x.shape[2],
    )


class MetaheuristicSearchCV(BaseEstimator):
    """Optimize cloned estimators and refit the winner on all supplied training data.

    Parameters
    ----------
    estimator : estimator or Pipeline
        A fresh clone is used per fold. Put learned preprocessing inside the pipeline.
    search_space : dict
        Lists of choices or typed SearchSpace specifications.
    cv : int or splitter
        Use TimeSeriesSplit with a suitable gap for windowed series.
    scoring : str or callable
        A sklearn scorer. Higher scores are preferred.
    solver : dict
        Evaluation, time and memory limits forwarded to solve.
    constraints : dict
        Upper limits in parameters, bytes, seconds or work proxy units.
    """

    temporal = False
    select_features = False

    @property
    def multi(self):
        return self.objectives is not None

    def __init__(
        self,
        estimator,
        search_space=None,
        *,
        optimizer=None,
        scoring=None,
        cv=3,
        random_state=None,
        solver=None,
        constraints=None,
        feature_selection=False,
        groups=None,
        min_features=1,
        sparsity_penalty=0.0,
        horizon=1,
        horizon_scorer=None,
        objectives=None,
        method="scalarization",
        weights=None,
        scales=None,
        reference=None,
        epsilon=None,
        selection="compromise",
        trial_epochs=None,
        promote=0,
        cache=False,
    ):
        self.estimator = estimator
        self.search_space = search_space
        self.optimizer = optimizer
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state
        self.solver = solver
        self.constraints = constraints
        self.feature_selection = feature_selection
        self.groups = groups
        self.min_features = min_features
        self.sparsity_penalty = sparsity_penalty
        self.horizon = horizon
        self.horizon_scorer = horizon_scorer
        self.objectives = objectives
        self.method = method
        self.weights = weights
        self.scales = scales
        self.reference = reference
        self.epsilon = epsilon
        self.selection = selection
        self.trial_epochs = trial_epochs
        self.promote = promote
        self.cache = cache

    def __sklearn_tags__(self):
        from sklearn.utils import get_tags

        tags = get_tags(self.estimator)
        if self.temporal:
            tags.input_tags.two_d_array = True
            tags.input_tags.three_d_array = False
        return tags

    def _prepare(self, X, y):
        fields = self.search_space or {}
        if "horizon" in fields and (not self.temporal or not callable(self.horizon_scorer)):
            raise ValueError(
                "Horizon search requires an explicit horizon_scorer for comparable targets"
            )
        if self.horizon_scorer is not None and (
            not self.temporal or self.multi or self.scoring is not None
        ):
            raise ValueError(
                "horizon_scorer requires a single-objective temporal search without scoring"
            )
        if self.multi and (self.scoring is not None or self.sparsity_penalty):
            raise ValueError(
                "Use explicit objectives including n_features for multi-objective search"
            )
        if self.temporal:
            x = series(X)
            y = x if y is None else series(y)
            lookback = _max_value(fields.get("lookback", [1]))
            stride = _max_value(fields.get("stride", [1]))
            start = (lookback - 1) * stride + 1
            if "lags" in fields:
                spec = fields["lags"]
                options = spec["choices"] if isinstance(spec, dict) else spec
                start = max(start, max(max(offsets(1, lags=a)) for a in options))
            largest = max(self.horizon, _max_value(fields.get("horizon", [self.horizon])))
            if not isinstance(largest, (int, np.integer)) or largest < 1:
                raise ValueError("Horizon must be a positive integer")
            self.origins_ = np.arange(start, len(x) - largest + 1)
            if not len(self.origins_) or len(x) != len(y):
                raise ValueError("Not enough common forecast origins or mismatched targets")
            split = (
                TimeSeriesSplit(self.cv, gap=largest - 1) if isinstance(self.cv, int) else self.cv
            )
            folds = list(split.split(self.origins_))
            folds = _validated_folds(folds, len(self.origins_), largest - 1)
            width = x.shape[1]
        else:
            x, y = array(X), array(y)
            if x.ndim not in (3, 5) or len(x) != len(y):
                raise ValueError("Expected paired sequence inputs and targets")
            folds = list(check_cv(self.cv, y, classifier=is_classifier(self.estimator)).split(x, y))
            folds = _validated_folds(folds, len(x))
            width = x.shape[2]
        self.n_features_in_ = width
        if not 1 <= self.min_features <= width or self.sparsity_penalty < 0:
            raise ValueError("Invalid minimum features or sparsity penalty")
        self.groups_ = self.groups if self.groups is not None else [[j] for j in range(width)]
        if sorted(i for g in self.groups_ for i in g) != list(range(width)) or any(
            not len(g) for g in self.groups_
        ):
            raise ValueError("Groups must partition input features")
        return x, y, folds

    def _decode(self, v):
        n = len(self.space_.fields)
        params = self.space_.decode(v[:n])
        mask = np.ones(self.n_features_in_, bool)
        if len(v) > n:
            mask[:] = False
            for j in np.argsort(-v[n:]):
                if v[n + j] < 0.5 and mask.sum() >= self.min_features:
                    break
                mask[self.groups_[j]] = True
        return params, mask

    def _dataset(self, x, y, params, mask, *, final=False):
        config = params.copy()
        if self.temporal:
            win = {k: config.pop(k) for k in ("lookback", "stride", "lags") if k in config}
            win.setdefault("lookback", 1)
            x, y = windows(
                x,
                y=y,
                horizon=config.pop("horizon", self.horizon),
                origins=None if final else self.origins_,
                **win,
            )
        return x[:, :, mask], y, config

    def _clone(self, params, trial=False):
        est = clone(self.estimator).set_params(**params)
        base = _base(est)
        if getattr(base, "random_state", None) is None and self.random_state is not None:
            base.set_params(random_state=self.random_state)
        if trial and self.trial_epochs:
            base.set_params(epochs=self.trial_epochs)
        return est

    def _fit_fold(self, est, x, y, params):
        resources = {}
        limits = self.constraints or {}

        def check(model, inputs, targets):
            try:
                resources.update(_limits(model, inputs, targets))
            except (ValueError, TypeError) as exc:
                raise _Infeasible(str(exc)) from exc
            if set(limits) - set(resources) - {"inference_latency", "training_time"}:
                raise ValueError("Unknown resource constraint")
            if any(resources[k] > v for k, v in limits.items() if k in resources):
                raise _Infeasible("resource budget")

        gap = params.get("horizon", self.horizon) - 1 if self.temporal else 0
        fit_partition(est, x, y, gap=gap, preflight=check)
        base = _base(est)
        self.n_gradient_updates_ += base.n_gradient_updates_
        self.n_samples_processed_ += base.n_samples_processed_
        self.n_inner_evaluations_ += base.n_function_evaluations_
        return resources

    def _assess(self, x, y, folds, params, mask, trial):
        self.n_candidate_evaluations_ += 1
        x, y, model_params = self._dataset(x, y, params, mask)
        prototype = self._clone(model_params, trial)
        limits = self.constraints or {}
        values = []
        for train, test in folds:
            est = clone(prototype)
            _base(est).set_params(checkpoint=None)
            start = perf_counter()
            try:
                resources = self._fit_fold(est, x[train], y[train], params)
            except _Infeasible as exc:
                self.rejected_.append((params, str(exc)))
                return None
            resources["training_time"] = perf_counter() - start
            base = _base(est)
            if "inference_latency" in limits or "inference_latency" in (self.objectives or {}):
                batch = x[test[:1]]
                est.predict(batch)
                start = perf_counter()
                for _ in range(3):
                    est.predict(batch)
                resources["inference_latency"] = (perf_counter() - start) / 3
            if any(resources[k] > v for k, v in limits.items()):
                self.rejected_.append((params, "timing budget"))
                return None
            if self.multi:
                metrics = [k for k in self.objectives if k not in resources]
                if metrics:
                    data = x[test] if est is base or len(est) == 1 else est[:-1].transform(x[test])
                    results = base.evaluate(data, y[test], metrics)
                    if len(results) != len(metrics):
                        raise ValueError("Objective names must be unique")
                    resources.update(zip(metrics, results.values(), strict=True))
                row = [resources[k] for k in self.objectives]
            else:
                row = [self._score(est, x[test], y[test], params)]
            values.append(row)
        mean = np.mean(values, axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("Validation produced nonfinite scores. Check fold sizes and scoring.")
        return dict(
            params=params, mask=mask.tolist(), values=mean.tolist(), fold_scores=values, trial=trial
        )

    def _score(self, est, x, y, params):
        if self.horizon_scorer is not None:
            return self.horizon_scorer(est, x, y, params.get("horizon", self.horizon))
        return check_scoring(est, scoring=self.scoring)(est, x, y)

    def _runs(self):
        if not self.multi:
            return [([1.0], None)]
        if not self.objectives or len(self.objectives) < 2:
            raise ValueError("Supply at least two objectives and directions")
        n = len(self.objectives)
        costs(np.zeros(n), self.objectives.values())
        if self.method == "epsilon" and np.ndim(self.epsilon) == 2:
            return [(np.ones(n), bound) for bound in self.epsilon]
        weights = [np.ones(n), *np.eye(n)] if self.weights is None else np.atleast_2d(self.weights)
        return [(weight, self.epsilon) for weight in weights]

    def _choose(self, records):
        if not records:
            raise ValueError("No feasible configurations evaluated")
        if not self.multi:
            return min(records, key=lambda r: r["fitness"])
        directions = list(self.objectives.values())
        if self.method == "epsilon":
            records = [
                r
                for r in records
                if np.any(
                    np.all(
                        costs(r["values"][1:], directions[1:])
                        <= costs(np.atleast_2d(self.epsilon), directions[1:]),
                        axis=1,
                    )
                )
            ]
            if not records:
                raise ValueError("No configuration satisfies epsilon thresholds")
        self.pareto_front_ = pareto_front(records, directions)
        return select_solution(self.pareto_front_, directions, self.selection)

    def fit(self, X, y=None):
        """Evaluate comparable folds, retain all scores and refit the selected model."""
        for k in list(vars(self)):
            if k.endswith("_"):
                delattr(self, k)
        x, target, folds = self._prepare(X, y)
        self.space_ = SearchSpace(self.search_space or {})
        if (self.cache or (self.solver or {}).get("cache")) and (
            {"training_time", "inference_latency"}
            & (set(self.objectives or {}) | set(self.constraints or {}))
        ):
            raise ValueError("Cannot cache hardware timing measurements")
        dims = len(self.space_.fields) + (
            len(self.groups_) if self.feature_selection or self.select_features else 0
        )
        if not dims:
            raise ValueError("Empty search space")
        self.cv_results_ = []
        self.rejected_ = []
        self.optimization_history_ = []
        self.n_gradient_updates_ = self.n_samples_processed_ = self.n_function_evaluations_ = 0
        self.n_candidate_evaluations_ = self.n_cache_hits_ = self.n_inner_evaluations_ = 0
        memo = {}
        start = perf_counter()
        for j, (weight, threshold) in enumerate(self._runs()):

            def fitness(v, w=weight, bound=threshold):
                params, mask = self._decode(v)
                key = (joblib.hash(params), mask.tobytes()) if self.cache else None
                if self.cache and key in memo:
                    self.n_cache_hits_ += 1
                    record = memo[key]
                else:
                    record = self._assess(x, target, folds, params, mask, bool(self.trial_epochs))
                    if self.cache:
                        memo[key] = record
                    if record is not None:
                        self.cv_results_.append(record)
                if record is None:
                    return 1e30
                if self.multi:
                    return scalarize(
                        record["values"],
                        list(self.objectives.values()),
                        w,
                        self.method,
                        scales=self.scales,
                        reference=self.reference,
                        epsilon=bound,
                    )
                record["fitness"] = -record["values"][0] + self.sparsity_penalty * mask.mean()
                return record["fitness"]

            seed = None if self.random_state is None else self.random_state + j
            with seeded(seed):
                result = solve(
                    fitness,
                    np.zeros(dims),
                    np.ones(dims),
                    optimizer=self.optimizer,
                    seed=seed,
                    **(self.solver or {}),
                )
            self.n_function_evaluations_ += result.evaluations
            self.optimization_history_.extend(dict(row, run=j) for row in result.history)
        records = self.cv_results_
        if self.promote:
            if self.multi or not self.trial_epochs or self.promote < 1:
                raise ValueError(
                    "Promotion requires a positive count and single-objective trial_epochs"
                )
            finalists = sorted(records, key=lambda r: r["fitness"])[: self.promote]
            records = []
            for r in finalists:
                mask = np.asarray(r["mask"])
                full = self._assess(x, target, folds, r["params"], mask, False)
                self.n_function_evaluations_ += 1
                if full is not None:
                    full["fitness"] = -full["values"][0] + self.sparsity_penalty * mask.mean()
                    records.append(full)
            self.cv_results_.extend(records)
        best = self._choose(records)
        self.best_params_ = best["params"]
        self.best_score_ = best["values"] if self.multi else best["values"][0]
        self.feature_mask_ = np.asarray(best["mask"])
        self.selected_features_ = np.flatnonzero(self.feature_mask_)
        self.optimization_time_ = perf_counter() - start
        x, target, config = self._dataset(
            x, target, self.best_params_, self.feature_mask_, final=True
        )
        if self.temporal:
            self.horizon_ = self.best_params_.get("horizon", self.horizon)
        winner = self._clone(config)
        self._fit_fold(winner, x, target, self.best_params_)
        self.best_estimator_ = winner
        base = _base(winner)
        if is_classifier(base):
            self.classes_ = base.classes_
        self.training_time_ = perf_counter() - start
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "best_estimator_")

    def _input(self, X):
        check_is_fitted(self, "best_estimator_")
        if self.temporal:
            x = series(X)
            p = self.best_params_
            lag = offsets(p.get("lookback", 1), p.get("stride", 1), p.get("lags"))
            if len(x) < max(lag):
                raise ValueError("Insufficient history")
            x = x[-lag][None]
        else:
            x = array(X)
        if x.ndim not in (3, 5) or x.shape[2] != self.n_features_in_:
            raise ValueError("Expected sequences with the original number of features")
        return x[:, :, self.feature_mask_]

    def predict(self, X):
        """Predict sequences, or one future vector from the supplied raw history."""
        data = self._input(X)
        return self.best_estimator_.predict(data)

    @available_if(lambda self: is_classifier(self.estimator))
    def predict_proba(self, X):
        data = self._input(X)
        return self.best_estimator_.predict_proba(data)

    @available_if(lambda self: is_classifier(self.estimator))
    def decision_function(self, X):
        data = self._input(X)
        return self.best_estimator_.decision_function(data)

    def score(self, X, y):
        """Score held-out sequences, or disjoint raw data using only its own past."""
        check_is_fitted(self, "best_estimator_")
        if self.temporal:
            x, y, _ = self._dataset(
                series(X), series(y), self.best_params_, self.feature_mask_, final=True
            )
        else:
            x = self._input(X)
        return self._score(self.best_estimator_, x, y, self.best_params_)

    def export(self, path):
        """Export decisions, scores and the non-dominated archive as JSON."""
        check_is_fitted(self, "best_estimator_")
        Path(path).write_text(
            json.dumps(
                json_data(
                    dict(
                        config=self.get_params(deep=False),
                        objectives=self.objectives,
                        environment=environment(),
                        best_params=self.best_params_,
                        best_score=self.best_score_,
                        selected_features=self.selected_features_.tolist(),
                        cache_hits=self.n_cache_hits_,
                        candidate_evaluations=self.n_candidate_evaluations_,
                        inner_evaluations=self.n_inner_evaluations_,
                        evaluations=self.n_function_evaluations_,
                        samples=self.n_samples_processed_,
                        gradient_updates=self.n_gradient_updates_,
                        time=self.training_time_,
                        optimization_time=self.optimization_time_,
                        rejected=self.rejected_,
                        results=self.cv_results_,
                        pareto=getattr(self, "pareto_front_", []),
                        history=self.optimization_history_,
                        seed=self.random_state,
                    )
                ),
                allow_nan=False,
                indent=2,
            ),
            encoding="utf8",
        )


class FeatureSearch(MetaheuristicSearchCV):
    """Joint binary feature-mask and optional hyperparameter optimization."""

    select_features = True


class TemporalSearch(MetaheuristicSearchCV):
    """Optimize lookback, sampling stride or lag sets on a raw series."""

    temporal = True


class MultiObjectiveSearch(MetaheuristicSearchCV):
    """Run repeated scalarized MEALPY searches with an external archive."""

    multi = True
