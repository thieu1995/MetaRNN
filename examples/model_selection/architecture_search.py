"""Search cell types, conditional activations and topology under a size limit."""

import numpy as np

from metarnn import RecurrentRegressor
from metarnn.model_selection import MetaheuristicSearchCV


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(20).normal(size=(72, 8, 2))
    y = X[:, :, 0].mean(axis=1)
    # The activation option belongs only to vanilla RNN. Conditional fields
    # must follow the field they inspect. A list within the choices is a stack.
    space = {
        "architecture": ["rnn", "gru", ["mingru", "lstm"]],
        "architecture_options": {
            "type": "categorical",
            "choices": [{"activation": "relu"}, {"activation": "tanh"}],
            "when": {"architecture": "rnn"},
        },
        "hidden_size": [3, 5, 8],
        "bidirectional": {"type": "binary"},
        "pooling": ["last", "mean", "attention"],
        "residual": {"type": "binary"},
    }
    # Use an upper bound on trainable parameters. Oversized candidates are
    # recorded in rejected_ before the model is allocated on the training device.
    search = MetaheuristicSearchCV(
        RecurrentRegressor(device="cpu", epochs=2, random_state=8),
        space,
        cv=2,
        optimizer={"name": "OriginalPSO", "epoch": 2, "pop_size": 6},
        constraints={"n_parameters": 500},
        scoring="neg_mean_squared_error",
        cache=True,
        random_state=2,
    ).fit(X[:56], y[:56])
    winner = search.best_estimator_
    assert winner.n_parameters_ <= 500
    print(
        "Winner",
        search.best_params_,
        "size",
        winner.n_parameters_,
        "rejected",
        len(search.rejected_),
    )
    print("Test", winner.evaluate(X[56:], y[56:], "RMSE"))


if __name__ == "__main__":
    main()
