"""Scikit-learn estimators with a shared signature and fitted-state contract."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted

from .architectures import ALIASES, RecurrentNet, key
from .runtime import array, device_for, environment, json_data, seeded, sequences
from .tasks import Target
from .training import evaluate, gradient, infer, ridge, valid_pairs


class RecurrentBase(BaseEstimator):
    """Common configuration. Architecture aliases supply a default cell at fit time."""

    family = "gradient"
    default_cell = "rnn"
    classifier = False

    def __init__(
        self,
        *,
        architecture: str | list[str] | dict | None = None,
        hidden_size: int | list[int] = 16,
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
        layer_norm: bool = False,
        residual: bool = False,
        pooling: str = "last",
        head_size: int | None = None,
        initial_state: str = "zeros",
        architecture_options: dict | list[dict] | None = None,
        dropout_position: str = "all",
        spatial_output: bool = False,
        optimizer: object | None = None,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
        batch_size: int = 32,
        epochs: int = 10,
        loss: str | Callable | None = None,
        class_weight: dict | list | np.ndarray | None = None,
        threshold: float | np.ndarray = 0.5,
        validation_fraction: float = 0.0,
        patience: int | None = None,
        scheduler: dict | Callable | None = None,
        training_options: dict | None = None,
        callbacks: list[Callable] | None = None,
        checkpoint: str | Path | None = None,
        verbose: int = 0,
        warm_start: bool = False,
        readout: str = "gradient",
        ridge_alpha: float = 0.001,
        device: str = "auto",
        random_state: int | None = None,
        deterministic: bool = False,
        meta_optimizer: object | None = None,
        gradient_optimizer: str | type | None = None,
        optimization_strategy: str | None = None,
        objective: str | Callable | None = None,
        objective_direction: str | None = None,
        bounds: tuple | dict = (-1.0, 1.0),
        selector: str | dict | list | Callable | None = None,
        search_options: dict | None = None,
    ):
        self.architecture = architecture
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout = dropout
        self.bias = bias
        self.layer_norm = layer_norm
        self.residual = residual
        self.pooling = pooling
        self.head_size = head_size
        self.initial_state = initial_state
        self.architecture_options = architecture_options
        self.dropout_position = dropout_position
        self.spatial_output = spatial_output
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.loss = loss
        self.class_weight = class_weight
        self.threshold = threshold
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.scheduler = scheduler
        self.training_options = training_options
        self.callbacks = callbacks
        self.checkpoint = checkpoint
        self.verbose = verbose
        self.warm_start = warm_start
        self.readout = readout
        self.ridge_alpha = ridge_alpha
        self.device = device
        self.random_state = random_state
        self.deterministic = deterministic
        self.meta_optimizer = meta_optimizer
        self.gradient_optimizer = gradient_optimizer
        self.optimization_strategy = optimization_strategy
        self.objective = objective
        self.objective_direction = objective_direction
        self.bounds = bounds
        self.selector = selector
        self.search_options = search_options

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.three_d_array = True
        tags.target_tags.multi_output = True
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "training_time_")

    def _config(self) -> dict:
        params = self.get_params(deep=False)
        config = {
            k: params[k]
            for k in (
                "hidden_size",
                "num_layers",
                "bidirectional",
                "dropout",
                "bias",
                "layer_norm",
                "residual",
                "pooling",
                "head_size",
                "initial_state",
                "dropout_position",
                "spatial_output",
            )
        }
        config["options"] = self.architecture_options
        arch = self.architecture if self.architecture is not None else self.default_cell
        if isinstance(arch, dict):
            info = arch.copy()
            arch = info.pop("name")
            config.update(info)
        return {"architecture": arch, **config}

    def _data(self, X, y, lengths=None):
        x, lens = sequences(X, self.device_, lengths)
        if x.shape[2] != self.n_features_in_:
            raise ValueError("Input feature count differs from training")
        return x, self.task_.encode(y, x, lens), lens

    def _reset(self):
        for attr in list(vars(self)):
            if attr.endswith("_"):
                delattr(self, attr)

    def _fit_configuration(self, X, y):
        from .model_selection import MetaheuristicSearchCV

        cfg = dict(self.search_options or {})
        if not cfg.get("search_space") or self.warm_start:
            raise ValueError("Hyperparameter search requires search_space and a fresh fit")
        if cfg.get("feature_selection"):
            raise ValueError("Use FeatureSearch directly when selecting features")
        self._reset()
        if self.objective is not None:
            from .metrics import direction

            if cfg.get("scoring") is not None:
                raise ValueError("Use either scoring or objective for hyperparameter search")

            def scorer(est, x, target):
                sign = (
                    1
                    if direction(self.objective, est.task_.kind, self.objective_direction) == "max"
                    else -1
                )
                return sign * next(iter(est.evaluate(x, target, [self.objective]).values()))

            cfg["scoring"] = scorer
        params = self.get_params(deep=False)
        params.update(
            gradient_optimizer=None,
            objective=None,
            objective_direction=None,
            architecture=self.architecture or self.default_cell,
            optimizer=self.gradient_optimizer or "Adam",
            meta_optimizer=None,
            optimization_strategy=None,
            search_options=None,
        )
        estimator = (RecurrentClassifier if self.classifier else RecurrentRegressor)(**params)
        search = MetaheuristicSearchCV(
            estimator,
            optimizer=self.meta_optimizer or self.optimizer,
            random_state=self.random_state,
            **cfg,
        ).fit(X, y)
        winner = search.best_estimator_
        vars(self).update({k: v for k, v in vars(winner).items() if k.endswith("_")})
        self.best_params_ = search.best_params_
        self.best_score_ = search.best_score_
        self.training_time_ = search.training_time_
        self.optimization_time_ = search.optimization_time_
        self.n_function_evaluations_ = search.n_function_evaluations_
        self.n_samples_processed_ = search.n_samples_processed_
        self.n_gradient_updates_ = search.n_gradient_updates_
        self.optimization_history_ = search.optimization_history_
        self.history_.insert(0, dict(stage="hyperparameter", score=self.best_score_))
        return self

    def fit(self, X, y, *, lengths=None, validation_data: tuple | None = None) -> RecurrentBase:
        """Fit from scratch unless warm_start is set. Validation tuples include optional lengths."""
        if (
            not isinstance(self.epochs, (int, np.integer))
            or not isinstance(self.batch_size, (int, np.integer))
            or self.epochs < 1
            or self.batch_size < 1
            or not 0 <= self.validation_fraction < 1
            or not np.isfinite([self.ridge_alpha, self.weight_decay, self.learning_rate]).all()
            or min(self.ridge_alpha, self.weight_decay, self.learning_rate) < 0
        ):
            raise ValueError(
                "Invalid epochs, batch size, validation fraction, learning rate or penalty"
            )
        if self.family == "gradient" and self.optimization_strategy is not None:
            raise ValueError("Use a Meta or Hybrid estimator for optimization_strategy")
        if validation_data is not None and self.validation_fraction:
            raise ValueError("Specify either validation_data or validation_fraction")
        if self.family == "hybrid" and self.optimization_strategy == "hyperparameter":
            if lengths is not None or validation_data is not None:
                raise ValueError("Hyperparameter search uses its own CV folds and dense sequences")
            return self._fit_configuration(X, y)
        if self.patience is not None and (
            not isinstance(self.patience, (int, np.integer)) or self.patience < 1
        ):
            raise ValueError("Patience must be positive")
        if self.validation_fraction:
            cut = int(len(X) * (1 - self.validation_fraction))
            validation_data = (X[cut:], y[cut:], None if lengths is None else lengths[cut:])
            X, y, lengths = X[:cut], y[:cut], None if lengths is None else lengths[:cut]
        warm = self.warm_start and self.__sklearn_is_fitted__()
        prior = self.model_ if warm else None
        old_labels = getattr(self, "classes_", None)
        cfg = self._config()
        if warm and joblib.hash(cfg) != joblib.hash(self.model_config_):
            raise ValueError("Cannot change recurrent configuration on warm start")
        old_shape = (self.n_features_in_, self.task_.width, self.task_.kind) if warm else None
        self._reset()
        self._start = perf_counter()
        self.device_ = device_for(self.device)
        self.n_features_in_ = (
            X.shape[2]
            if hasattr(X, "shape") and len(X.shape) > 2
            else array(X).shape[2]
            if array(X).ndim > 2
            else 0
        )
        self.model_config_ = deepcopy(cfg)
        self.task_ = Target(
            y,
            self.classifier,
            cfg["pooling"] == "sequence",
            cfg["spatial_output"],
            self.threshold,
            self.loss,
        )
        self.n_outputs_ = self.task_.width if self.task_.kind != "classification" else 1
        if self.classifier:
            self.classes_ = self.task_.classes
            if warm and not np.array_equal(old_labels, self.classes_):
                raise ValueError("Cannot change class labels on warm start")
        if warm and (self.n_features_in_, self.task_.width, self.task_.kind) != old_shape:
            raise ValueError("Cannot change input or output dimensions on warm start")
        train = self._data(X, y, lengths)
        val = None if validation_data is None else self._data(*validation_data)
        self.history_ = []
        self.optimization_history_ = []
        self.n_gradient_updates_ = self.n_samples_processed_ = self.n_function_evaluations_ = 0
        self.optimization_time_ = 0.0
        with seeded(self.random_state, self.deterministic):
            self.model_ = RecurrentNet(self.n_features_in_, self.task_.width, **cfg).to(
                self.device_
            )
            self.task_.washout = self.model_.washout
            if prior is not None:
                self.model_.load_state_dict(prior.state_dict())
            self.n_parameters_ = sum(p.numel() for p in self.model_.parameters() if p.requires_grad)
            loss = self.task_.loss_function(deepcopy(self.loss), self.class_weight, self.device_)
            if self.family != "gradient":
                if self.readout != "gradient":
                    raise ValueError("Use EsnRegressor or EsnClassifier for ridge training")
                from .optimization.weights import optimize_weights

                optimize_weights(self, train, val, loss)
            elif self.readout == "ridge":
                if key(cfg["architecture"]) != "esn":
                    raise ValueError("Ridge is an ESN readout")
                if self.class_weight is not None or self.loss is not None:
                    raise ValueError("Ridge uses unweighted least squares")
                ridge(self, train)
            elif self.readout == "gradient":
                gradient(self, self.model_, train, val, loss, self.epochs)
            else:
                raise ValueError("Use gradient, ridge or a Meta estimator for the readout")
        self.model_.eval()
        if self.checkpoint and (self.family != "gradient" or self.readout == "ridge"):
            torch.save(self.model_.state_dict(), self.checkpoint)
        self.training_time_ = perf_counter() - self._start
        del self._start
        return self

    def _raw(self, X, lengths=None):
        check_is_fitted(self)
        x, lens = sequences(X, self.device_, lengths)
        return infer(self.model_, x, lens, self.batch_size).cpu().numpy()

    def predict(self, X, *, lengths=None) -> np.ndarray:
        """Return outputs in the original target representation."""
        raw = self._raw(X, lengths)
        return self.task_.decode(raw)

    def evaluate(self, X, y, metrics=None, *, lengths=None) -> dict:
        """Evaluate PerMetrics codes or callable metrics."""
        check_is_fitted(self)
        return evaluate(
            self.model_,
            self._data(X, y, lengths),
            self.task_,
            self.batch_size,
            metrics or (["accuracy"] if self.classifier else ["MAE", "RMSE", "R2"]),
        )

    def save(self, path) -> None:
        """Persist configuration, task metadata and CPU state dict. Load only trusted files."""
        check_is_fitted(self)
        fields = {
            k: v
            for k, v in vars(self).items()
            if k.endswith("_") and k not in {"model_", "optimizer_", "device_"}
        }
        joblib.dump(
            (
                type(self),
                self.get_params(deep=False),
                fields,
                {k: v.cpu() for k, v in self.model_.state_dict().items()},
            ),
            path,
        )

    def export(self, path) -> None:
        """Export a human-readable JSON manifest and histories."""
        check_is_fitted(self)
        data = dict(
            estimator=type(self).__name__,
            environment=environment(),
            config=self.get_params(deep=False),
            model=self.model_config_,
            history=self.history_,
            optimization=self.optimization_history_,
            device=str(self.device_),
            time=self.training_time_,
            optimization_time=self.optimization_time_,
            best_params=getattr(self, "best_params_", None),
            best_fitness=getattr(self, "best_fitness_", None),
            parameters=self.n_parameters_,
            evaluations=self.n_function_evaluations_,
            gradient_updates=self.n_gradient_updates_,
            samples=self.n_samples_processed_,
        )
        Path(path).write_text(
            json.dumps(
                json_data(data),
                allow_nan=False,
                indent=2,
            ),
            encoding="utf8",
        )


def load_model(path: str | Path, device: str = "cpu") -> RecurrentBase:
    """Restore a trusted MetaRNN joblib artifact on a chosen device."""
    cls, params, fields, state = joblib.load(path)
    est = cls(**{**params, "device": device})
    vars(est).update(fields)
    est.device_ = device_for(device)
    with seeded(est.random_state):
        est.model_ = RecurrentNet(est.n_features_in_, est.task_.width, **est.model_config_)
    est.model_.load_state_dict(state)
    est.model_.to(est.device_).eval()
    return est


class RecurrentRegressor(RegressorMixin, RecurrentBase):
    """Regress scalar, vector, spatial or sequence targets."""

    def score(self, X, y, sample_weight=None, *, lengths=None) -> float:
        """Uniform average R² over outputs, omitting padded time steps."""
        check_is_fitted(self)
        x, target, lens = self._data(X, y, lengths)
        z, target = valid_pairs(
            infer(self.model_, x, lens, self.batch_size), target, lens, self.task_
        )
        if self.task_.sequence and sample_weight is not None:
            sample_weight = np.repeat(sample_weight, lens.cpu().numpy() - self.task_.washout)
        return r2_score(
            target.flatten(1).cpu().numpy(), z.flatten(1).cpu().numpy(), sample_weight=sample_weight
        )


class RecurrentClassifier(ClassifierMixin, RecurrentBase):
    """Predict class labels or independent multilabel indicators."""

    classifier = True

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def score(self, X, y, sample_weight=None, *, lengths=None) -> float:
        """Compute label or multilabel subset accuracy."""
        from sklearn.metrics import accuracy_score

        return accuracy_score(
            array(y), self.predict(X, lengths=lengths), sample_weight=sample_weight
        )

    def predict_proba(self, X, *, lengths=None) -> np.ndarray:
        """Return probabilities in classes_ order."""
        z = self._raw(X, lengths)
        return self.task_.probabilities(z)

    def decision_function(self, X, *, lengths=None) -> np.ndarray:
        """Return raw scores or binary log odds."""
        z = self._raw(X, lengths)
        if self.task_.kind == "classification" and len(self.classes_) == 2:
            return z.ravel() if z.shape[1] == 1 else z[:, 1] - z[:, 0]
        return z


def _estimators():
    for prefix, family in (("", "gradient"), ("Meta", "metaheuristic"), ("Hybrid", "hybrid")):
        for task, base in (("Regressor", RecurrentRegressor), ("Classifier", RecurrentClassifier)):
            for cell, label in {"rnn_generic": "Recurrent", **ALIASES}.items():
                name = prefix + label + task
                if label == "Recurrent" and not prefix:
                    yield name, base
                else:
                    yield (
                        name,
                        type(
                            name,
                            (base,),
                            dict(
                                family=family,
                                default_cell="rnn" if label == "Recurrent" else cell,
                                __module__=__name__,
                                __doc__=f"{label} {task.lower()} with {family} training.",
                            ),
                        ),
                    )


ESTIMATORS = dict(_estimators())
globals().update(ESTIMATORS)
