"""Learn bidirectional features with Adam and fit the classification head with DE."""

import numpy as np
from mealpy import DE

from metarnn import HybridBiLstmClassifier


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(13).normal(size=(96, 7, 2))
    labels = np.where(X[:, 0, 0] + X[:, -1, 1] > 0, "pass", "review")
    # Classify a complete observed segment. Adam first trains both directions
    # and the readout using binary cross-entropy with logits.
    clf = HybridBiLstmClassifier(
        hidden_size=4,
        gradient_optimizer="Adam",
        epochs=4,
        batch_size=16,
        learning_rate=0.02,
        optimization_strategy="head",
        meta_optimizer=DE.OriginalDE(epoch=3, pop_size=8),
        objective="log_loss",
        bounds=(-2, 2),
        random_state=13,
        device="cpu",
    )
    clf.fit(X[:72], labels[:72])
    # During DE only the eight readout coefficients and the bias may change.
    # A feasible pretrained readout is included in the evaluation count.
    assert clf.best_solution_.size == 9
    print("Updates", clf.n_gradient_updates_, "fitness calls", clf.n_function_evaluations_)
    print("Test labels", clf.predict(X[72:76]))
    print("Test metrics", clf.evaluate(X[72:], labels[72:], ["accuracy", "log_loss"]))


if __name__ == "__main__":
    main()
