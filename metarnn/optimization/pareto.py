"""External non-dominated archive and direction-aware scalarization."""

import numpy as np


def costs(values, directions):
    """Map all objectives to minimization space."""
    a = np.asarray(values, float)
    if (
        a.ndim not in (1, 2)
        or a.shape[-1] != len(directions)
        or not np.isfinite(a).all()
        or not set(directions) <= {"min", "max"}
    ):
        raise ValueError("Expected a finite objective per min/max direction")
    return a * np.array([1 if d == "min" else -1 for d in directions])


def dominates(a, b, directions) -> bool:
    """Return true for weak improvement everywhere and strict improvement somewhere."""
    x, y = costs([a, b], directions)
    return bool(np.all(x <= y) and np.any(x < y))


def pareto_front(records, directions):
    """Keep one record per distinct non-dominated objective vector."""
    archive = []
    for r in records:
        v = costs(r["values"], directions)
        if any(np.all(u <= v) for u, _ in archive):
            continue
        archive = [(u, item) for u, item in archive if not np.all(v <= u)]
        archive.append((v, r))
    return [item for _, item in archive]


def scalarize(
    values,
    directions,
    weights,
    method="scalarization",
    *,
    scales=None,
    reference=None,
    epsilon=None,
):
    """Scalar fitness for MEALPY. Reference and thresholds use original units."""
    x = costs(values, directions)
    w = np.asarray(weights, float)
    scale = np.ones_like(x) if scales is None else np.asarray(scales, float)
    if (
        x.ndim != 1
        or not np.isfinite(w).all()
        or not np.isfinite(scale).all()
        or scale.shape != x.shape
        or np.any(scale <= 0)
        or w.shape != x.shape
        or np.any(w < 0)
        or not w.sum() > 0
    ):
        raise ValueError("Invalid objective weights or scales")
    if method == "epsilon":
        if epsilon is None:
            raise ValueError("Supply thresholds for objectives after the first")
        if np.shape(epsilon) != (len(x) - 1,):
            raise ValueError("Expected one threshold per secondary objective")
        violations = (x[1:] - costs(epsilon, directions[1:])) / scale[1:]
        if np.any(violations > 0):
            return float(1 + np.maximum(violations, 0).sum())
        return float(np.arctan(x[0] / scale[0]) / np.pi)
    if reference is not None:
        if np.shape(reference) != x.shape:
            raise ValueError("Invalid ideal point shape")
        x = x - costs(reference, directions)
    z = x / scale * w / w.sum()
    if method == "tchebycheff":
        if reference is None:
            raise ValueError("Tchebycheff requires an ideal reference")
        return float(np.abs(z).max())
    if method not in ("scalarization", "weighted_sum"):
        raise ValueError("Unknown scalarization method")
    return float(z.sum())


def select_solution(archive, directions, selection="compromise"):
    """Select by user function, objective index or normalized distance to the ideal."""
    if callable(selection):
        return selection(archive)
    matrix = costs([a["values"] for a in archive], directions)
    if isinstance(selection, int):
        return archive[matrix[:, selection].argmin()]
    if selection != "compromise":
        raise ValueError("Use compromise, objective index or a selection function")
    span = np.ptp(matrix, axis=0)
    return archive[
        np.linalg.norm((matrix - matrix.min(0)) / np.where(span > 0, span, 1), axis=1).argmin()
    ]
