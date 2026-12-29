"""Fit a binary LSTM readout with particle swarm optimization."""

import numpy as np
from mealpy import PSO

from metarnn import MetaLstmClassifier


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # The last three temperatures determine the alarm label. Keep string labels
    # throughout. The classifier handles encoding on its training split.
    X = np.random.default_rng(22).normal(size=(96, 7, 2))
    labels = np.where(X[:, -3:, 0].mean(axis=1) > 0, "warm", "cool")
    clf = MetaLstmClassifier(
        hidden_size=6,
        optimizer=PSO.OriginalPSO(epoch=4, pop_size=8),
        optimization_strategy="partial_weights",
        selector="head",
        objective="log_loss",
        bounds=(-3, 3),
        random_state=9,
        device="cpu",
    )
    # Only six coefficients and one bias can move. The LSTM itself keeps its
    # initial weights. Use HybridLstmClassifier to pretrain those features first.
    clf.fit(X[:72], labels[:72])
    assert clf.best_solution_.size == 7
    print("Probability columns", clf.classes_)
    print("First probabilities", clf.predict_proba(X[72:75]))
    print("First labels", clf.predict(X[72:75]))
    # Log loss rewards well-calibrated probabilities. Accuracy only uses labels.
    print("Test", clf.evaluate(X[72:], labels[72:], ["accuracy", "log_loss", "F1"]))


if __name__ == "__main__":
    main()
