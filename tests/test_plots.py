import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from metarnn import visualization as viz


def test_export(tmp_path):
    rows = [dict(loss=1.0, val_loss=2.0, best=3.0, population_mean=4.0, values=[1, 2])]
    y, p = [0, 1], [0.1, 0.9]
    axes = [
        viz.history(rows),
        viz.convergence(rows),
        viz.predictions(y, p),
        viz.residuals(y, p),
        viz.features(y),
        viz.pareto(rows, ["accuracy", "latency"]),
        viz.classification(y, y),
        viz.classification(y, p, "roc"),
        viz.classification(y, p, "pr"),
    ]
    assert all(a.has_data() for a in axes)
    for ext in ("pdf", "png", "svg"):
        path = tmp_path / f"test.{ext}"
        viz.save(axes[0], path)
        assert path.stat().st_size > 500
    with pytest.raises(ValueError):
        viz.save(axes[0], tmp_path / "bad.txt")
    with pytest.raises(ValueError):
        viz.history(rows, "missing")
    plt.close("all")
