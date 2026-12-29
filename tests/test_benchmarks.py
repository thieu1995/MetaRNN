import pytest

from benchmarks.analysis import paired, summary
from benchmarks.data import har
from benchmarks.run import run


def test_summary():
    assert summary([1])["mean_ci"] is None
    assert summary([1, 2, 3])["sd"] == 1
    stats = paired([1, 2, 3], {"tie": [1, 2, 3], "other": [4, 5, 6]})
    assert stats["tie"]["p"] == 1 and stats["other"]["holm"] >= stats["other"]["p"]


def test_benchmark(tmp_path):
    out = run(
        dict(
            seeds=[1],
            lengths=[12],
            widths=[3],
            epochs=1,
            tasks={"univariate": ["seasonal", "gru/SGD"]},
        )
    )
    assert len(out["runs"]) == 2
    assert out["runs"][1]["updates"] == 3
    bad = tmp_path / "bad"
    bad.write_bytes(b"test")
    with pytest.raises(ValueError):
        har(bad)


@pytest.mark.slow
def test_benchmark_accounting():
    out = run(
        dict(
            seeds=[2],
            lengths=[4],
            widths=[2],
            epochs=1,
            tasks={"univariate": ["grid", "random", "tune"], "classification": ["PSO"]},
        )
    )
    for row in out["runs"][:3]:
        assert row["samples"] == 10 * (24 + 48) + 72
        assert row["updates"] == 10 * (1 + 2) + 3
        assert row["evaluations"] == len(row["optimization_history"]) == 10
    ps = out["runs"][-1]
    assert ps["evaluations"] == 18 and ps["updates"] == 0 and 0 <= ps["value"] <= 1
    with pytest.raises(ValueError):
        paired([1, 2], {"bad": [2, float("nan")]})
