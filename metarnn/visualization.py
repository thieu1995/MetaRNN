"""Non-interactive Matplotlib helpers. All plots return axes."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def _axes(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    return ax


def history(rows, metric: str = "loss", *, ax=None) -> Axes:
    """Plot training and optional validation values for an epoch metric."""
    ax = _axes(ax)
    for key in (metric, "val_" + metric):
        points = [r[key] for r in rows if key in r]
        if points:
            ax.plot(np.arange(1, len(points) + 1), points, label=key)
    if not ax.lines:
        raise ValueError("Metric missing from history")
    ax.set(xlabel="Training epoch", ylabel=metric)
    ax.legend()
    return ax


def convergence(runs, *, ax=None) -> Axes:
    """Compare one history or a mapping of labels to optimization histories."""
    ax = _axes(ax)
    if not isinstance(runs, Mapping):
        runs = {"Best": runs}
    for name, rows in runs.items():
        for key, ls in (("best", "-"), ("population_mean", "--")):
            ids = [i for i, r in enumerate(rows, 1) if key in r]
            points = [r[key] for r in rows if key in r]
            if points:
                ax.plot(
                    ids,
                    points,
                    ls,
                    label=name if ls == "-" else name + " mean",
                )
    ax.set(xlabel="Objective evaluations", ylabel="Fitness")
    ax.legend()
    return ax


def predictions(actual, predicted, *, time=None, ax=None) -> Axes:
    """Show a single series or forecast trajectory."""
    ax = _axes(ax)
    t = np.arange(len(actual)) if time is None else time
    ax.plot(t, actual, label="Observed")
    ax.plot(t, predicted, "--", label="Predicted")
    ax.set(xlabel="Observation" if time is None else "Time", ylabel="Value")
    ax.legend()
    return ax


def residuals(actual, predicted, *, ax=None) -> Axes:
    """Plot the distribution of signed prediction errors."""
    ax = _axes(ax)
    ax.hist((np.asarray(actual) - np.asarray(predicted)).ravel(), bins="auto")
    ax.set(xlabel="Observed − predicted", ylabel="Count")
    return ax


def classification(y, prediction, kind="confusion", *, ax=None, **kwargs) -> Axes:
    """Plot a confusion matrix from labels, or binary ROC/PR from positive scores."""
    cls = {
        "confusion": ConfusionMatrixDisplay,
        "roc": RocCurveDisplay,
        "pr": PrecisionRecallDisplay,
    }[kind]
    return cls.from_predictions(y, prediction, ax=_axes(ax), **kwargs).ax_


def features(mask, *, labels=None, ax=None) -> Axes:
    """Display selected feature indices or labels."""
    ax = _axes(ax)
    ax.bar(np.arange(len(mask)), np.asarray(mask, dtype=int), tick_label=labels)
    ax.set(yticks=[0, 1], xlabel="Feature", ylabel="Selected")
    return ax


def pareto(records, objectives, *, x=0, y=1, ax=None) -> Axes:
    """Display two chosen objectives, including error, latency and complexity."""
    ax = _axes(ax)
    data = np.asarray([r["values"] for r in records])
    names = list(objectives)
    ax.scatter(data[:, x], data[:, y])
    ax.set(xlabel=names[x], ylabel=names[y])
    return ax


def save(ax: Axes, path, dpi: int = 300) -> None:
    """Write a publication figure to PNG, PDF or SVG without showing it."""
    if Path(path).suffix.lower() not in (".png", ".svg", ".pdf"):
        raise ValueError("Use a PNG, PDF or SVG extension")
    ax.figure.savefig(path, dpi=dpi, bbox_inches="tight")
