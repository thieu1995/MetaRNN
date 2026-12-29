"""PerMetrics registry and validation for predictions and probabilities."""

import inspect

import numpy as np
from permetrics import ClassificationMetric, ForecastingMetric, MultiLabelMetric, RegressionMetric
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

_REGISTRY = {
    "regression": RegressionMetric,
    "classification": ClassificationMetric,
    "multilabel": MultiLabelMetric,
}
_ALIAS = {
    "accuracy": "AS",
    "balancedaccuracy": "BAS",
    "f1": "F1S",
    "precision": "PS",
    "recall": "RS",
    "specificity": "SS",
    "cohenskappa": "CKS",
    "logloss": "CEL",
    "explainedvariance": "EVS",
    "rocauc": "AUC",
}
_PROBA = {
    "regression": set(),
    "classification": set("TKAS APS ECE MCE ROC-AUC ROC AUC GINI CEL BSL KLDL HGL".split()),
    "multilabel": set("LRAP LRL CE OE P R NDCG APS AUC BCE BSL".split()),
}


def available_metrics(task: str = "regression") -> dict[str, str]:
    """Return installed metric codes and their declared optimization directions."""
    return {k: v["type"] for k, v in _REGISTRY[task].SUPPORT.items() if hasattr(_REGISTRY[task], k)}


def _key(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def resolve(name: str, task: str) -> str:
    """Resolve a short code, descriptive alias or public method name."""
    cls = _REGISTRY[task]
    key = _key(name)
    if task == "multilabel" and key in ("logloss", "cel", "rocauc"):
        return "AUC" if key == "rocauc" else "BCE"
    for code in available_metrics(task):
        if key in (_key(code), _key(getattr(cls, code).__name__)) or _ALIAS.get(key) == code:
            return code
    raise ValueError(f"Unknown {task} metric {name!r}")


def direction(metric, task: str, override: str | None = None) -> str:
    """Require a known objective direction, including for custom callables."""
    result = override or (
        None if callable(metric) else available_metrics(task)[resolve(metric, task)]
    )
    if result not in ("min", "max"):
        raise ValueError("Specify objective_direction='min' or 'max' for this metric")
    return result


def evaluate_metrics(
    y_true, y_pred, metrics, *, task: str = "regression", probabilities=None, scores=None
) -> dict[str, float]:
    """Compute scalar metrics, averaging per-output results uniformly.

    Parameters
    ----------
    metrics : sequence or dict
        Metric names or callables, optionally mapped to keyword arguments.
        A callable may request probabilities with the probability flag.
    task : str
        One of regression, classification and multilabel.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError("Targets and predictions must have matching nonempty shapes")
    if isinstance(metrics, str) or callable(metrics):
        metrics = [metrics]
    items = metrics.items() if isinstance(metrics, dict) else ((m, {}) for m in metrics)
    multiclass = task == "classification" and (
        np.union1d(y_true, y_pred).size > 2
        or (np.ndim(probabilities) == 2 and np.shape(probabilities)[1] > 2)
    )
    result = {}
    for name, opts in items:
        kw = dict(opts or {})
        custom = callable(name)
        code = None if custom else resolve(name, task)
        probability = kw.pop("probability", code in _PROBA[task]) and code != "HGL"
        pred = probabilities if probability else y_pred
        if code == "HGL":
            pred = scores
        if pred is None:
            raise ValueError(f"Missing probabilities or decision scores for {name}")
        if probability:
            prob = np.asarray(pred)
            if (
                prob.ndim not in (1, 2)
                or len(prob) != len(y_true)
                or np.any((prob < 0) | (prob > 1))
            ):
                raise ValueError("Supply probabilities in [0, 1] for every example")
            if (
                task == "classification"
                and prob.ndim == 2
                and prob.shape[1] > 1
                and not np.allclose(prob.sum(1), 1, atol=1e-6)
            ):
                raise ValueError("Class probabilities must sum to one")
        for data in (y_true, pred):
            if np.asarray(data).dtype.kind in "fci" and not np.isfinite(data).all():
                raise ValueError("Metrics require finite data")
        if custom:
            value = name(y_true, pred, **kw)
        elif code == "MASE" and ("y_train" in kw or "m" in kw):
            kw.setdefault("force_finite", False)
            value = ForecastingMetric(y_true, pred).MASE(**kw)
        elif multiclass and code in ("MCC", "CKS") and "average" not in kw:
            # PerMetrics provides one-vs-rest aggregations for these metrics.
            fn = matthews_corrcoef if code == "MCC" else cohen_kappa_score
            value = fn(y_true, y_pred, **kw)
        else:
            method = getattr(_REGISTRY[task](y_true, pred), code)
            params = inspect.signature(method).parameters
            if "force_finite" in params:
                kw.setdefault("force_finite", False)
            if (
                task == "classification"
                and "average" in params
                and params["average"].default == "binary"
                and multiclass
            ):
                kw.setdefault("average", "macro")
            value = method(**kw)
        if isinstance(value, dict):
            value = list(value.values())
        scalar = float(np.mean(value))
        if not np.isfinite(scalar):
            raise ValueError(f"Nonfinite result for {name}")
        result[getattr(name, "__name__", str(name))] = scalar
    return result
