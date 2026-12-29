"""Seed-level statistics. Each paired row must refer to the same experimental unit."""

import numpy as np
from scipy import stats


def summary(values, confidence=0.95):
    """Sample SD and two-sided Student-t interval for the mean, if estimable."""
    a = np.asarray(values, float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or not 0 < confidence < 1:
        raise ValueError("Supply a finite vector of independent results")
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else None
    ci = None
    if sd is not None:
        delta = float(stats.t.ppf((1 + confidence) / 2, len(a) - 1) * sd / np.sqrt(len(a)))
        ci = [mean - delta, mean + delta]
    return dict(
        n=len(a), mean=mean, sd=sd, median=float(np.median(a)), iqr=float(stats.iqr(a)), mean_ci=ci
    )


def paired(reference, alternatives):
    """Two-sided paired Wilcoxon tests with Holm familywise adjustment."""
    raw = {}
    base = np.asarray(reference, dtype=float)
    if base.ndim != 1 or len(base) < 2 or not np.isfinite(base).all():
        raise ValueError("At least two paired results required")
    for name, values in alternatives.items():
        if np.shape(values) != base.shape or not np.isfinite(values).all():
            raise ValueError("Unmatched runs")
        delta = base - np.asarray(values)
        raw[name] = 1.0 if not np.any(delta) else float(stats.wilcoxon(delta).pvalue)
    previous = 0.0
    results = {}
    for i, (name, p) in enumerate(sorted(raw.items(), key=lambda t: t[1])):
        previous = max(previous, min(1.0, (len(raw) - i) * p))
        results[name] = dict(p=p, holm=previous)
    return results


def indicators(front, reference, directions, hv_point, bounds):
    """Use shared reference information and original objective units."""
    from pfevaluator import ParetoEvaluator

    return ParetoEvaluator(
        front, reference, directions=directions, normalize=True, bounds=bounds, hv_point=hv_point
    ).evaluate(["HV", "GD", "IGD"])
