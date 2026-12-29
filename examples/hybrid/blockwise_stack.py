"""Optimize a mixed stack one block at a time for multilabel classification."""

import numpy as np

from metarnn import HybridRecurrentClassifier


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(5).normal(size=(80, 6, 2))
    # Both labels can be true for the same sample. The network returns two
    # independent probabilities. Each threshold applies to one output column.
    y = np.column_stack((X[:, -1, 0] > 0, X[:, 0, 1] > 0)).astype(int)
    m = HybridRecurrentClassifier(
        architecture=["indrnn", "minlstm"],
        hidden_size=[4, 3],
        threshold=[0.5, 0.45],
        optimization_strategy="blockwise",
        gradient_optimizer="Adam",
        epochs=2,
        meta_optimizer={"name": "OriginalDE", "epoch": 1, "pop_size": 6},
        search_options={
            "blocks": ["blocks.0", "blocks.1", "head"],
            "solver": {"max_evaluations": 39},
        },
        device="cpu",
        random_state=5,
    ).fit(X[:60], y[:60])
    # The gradient stage trains the whole model before each block search.
    # Only the named block can change during the corresponding DE stage.
    print("Search stages", [r["stage"] for r in m.history_ if "evaluations" in r])
    print("Label probabilities", m.predict_proba(X[60:62]))
    print("Exact-match accuracy", m.score(X[60:], y[60:]))


if __name__ == "__main__":
    main()
