"""Maximize macro F1 for three classes with a bidirectional GRU."""

import numpy as np

from metarnn import MetaBiGruClassifier


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # These windows are complete at decision time. Both directions can inspect
    # the same observed data without crossing the prediction origin.
    X = np.random.default_rng(2).normal(size=(120, 6, 2))
    change = X[:, -1, 0] - X[:, 0, 0]
    y = np.array(["fall", "steady", "rise"])[np.digitize(change, [-0.6, 0.6])]
    clf = MetaBiGruClassifier(
        hidden_size=4,
        optimizer={"name": "OriginalDE", "epoch": 5, "pop_size": 8},
        optimization_strategy="partial_weights",
        selector="head",
        objective="F1",
        search_options={"metric_params": {"average": "macro"}, "solver": {"max_evaluations": 48}},
        random_state=2,
        device="cpu",
    ).fit(X[:90], y[:90])
    # A four-unit encoder in each direction produces eight features. The three
    # class logits therefore use 3 * (8 + 1) adjustable readout coordinates.
    assert clf.best_solution_.size == 27
    print("Classes", clf.classes_, "training macro F1", clf.best_fitness_)
    print("Test", clf.evaluate(X[90:], y[90:], {"F1": {"average": "macro"}, "accuracy": {}}))


if __name__ == "__main__":
    main()
