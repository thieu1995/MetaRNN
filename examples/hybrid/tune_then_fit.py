"""Tune classifier hyperparameters with PSO and refit using the best settings."""

import numpy as np

from metarnn import HybridGruClassifier


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(6).normal(size=(96, 5, 2))
    labels = (X[:, -1, 0] + X[:, -2, 0] > 0).astype(int)
    # Each particle describes a model configuration. A fresh model is fit
    # inside each stratified fold. No particle contains neural weights.
    model = HybridGruClassifier(
        optimization_strategy="hyperparameter",
        meta_optimizer={"name": "OriginalPSO", "epoch": 1, "pop_size": 5},
        search_options={
            "search_space": {
                "hidden_size": [3, 6],
                "optimizer": ["Adam", "AdamW"],
                "learning_rate": {"type": "float", "low": 0.001, "high": 0.03, "log": True},
            },
            "scoring": "neg_log_loss",
            "cv": 2,
            "solver": {"max_evaluations": 10},
        },
        epochs=3,
        device="cpu",
        random_state=6,
    ).fit(X[:72], labels[:72])
    # sklearn maximizes negative log loss. Negate it for a positive loss.
    # The estimator already holds the winning configuration refit on all 72 rows.
    print("Selected parameters", model.best_params_, "CV log loss", -model.best_score_)
    print("Test", model.evaluate(X[72:], labels[72:], ["accuracy", "log_loss"]))


if __name__ == "__main__":
    main()
